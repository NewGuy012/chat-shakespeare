from __future__ import annotations

import argparse
import itertools
import json
import re
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import torch
from accelerate import Accelerator
from accelerate.utils import set_seed

from checkpoint import (
    CheckpointMeta,
    load_checkpoint,
    resolve_checkpoint,
    stage_checkpoint_ready,
)
from hyperparameters import (
    _DEFAULT_ROOT,
    VALID_DEVICES,
    autocast_context,
    eval_mode,
    file_sha256,
    hash_payload,
    read_json,
    resolve_runtime,
    slug_part,
    validate_float,
    validate_int_bounds,
    validate_optim_params,
    validate_seed,
)
from model import GPT
from tokenizer import TextTokenizer, download, load_tokenizer, split_texts
from train import (
    EarlyStopper,
    build_accelerator,
    evaluate_loss,
    get_lr,
    log_message,
    run_optimizer_step,
    save_stage_checkpoint,
    sync_device,
)

SPEAKER_LEAK_RE = re.compile(r"\n[A-Z][A-Za-z0-9 .\-]{0,30}:\n")
_SPEAKER_BLOCK_RE = re.compile(r"^([A-Z][A-Za-z0-9 .\-]{0,30}):\n(.+)$", re.DOTALL)


@dataclass
class SFTConfig:
    """Hyperparameters and paths for Stage 2 dialogue-turn Supervised Fine-Tuning."""

    init_from: str
    data_file: Path | None = None
    data_path: Path = field(default_factory=lambda: _DEFAULT_ROOT / "data")
    max_iters: int = 200
    batch_size: int = 16
    gradient_accumulation_steps: int = 1
    learning_rate: float = 2e-4
    min_lr: float | None = None
    warmup_iters: int | None = None
    lr_decay_iters: int | None = None
    weight_decay: float = 0.01
    grad_clip: float = 1.0
    dropout: float = 0.1
    early_stopping_patience: int = 0
    eval_iters: int = 10
    log_iters: int = 50
    eval_samples: int = 16
    device: str | None = None
    mixed_precision: str | None = None
    seed: int | None = 42

    def __post_init__(self) -> None:
        self.data_path = Path(self.data_path)
        if self.data_file is not None:
            self.data_file = Path(self.data_file)
            if not self.data_file.is_file():
                raise FileNotFoundError(f"SFT data file not found: {self.data_file}")

        self.device, self.mixed_precision = resolve_runtime(
            self.device, self.mixed_precision
        )
        validate_int_bounds(
            self,
            (
                (
                    1,
                    (
                        "max_iters",
                        "batch_size",
                        "gradient_accumulation_steps",
                        "eval_iters",
                        "log_iters",
                    ),
                ),
                (0, ("eval_samples", "early_stopping_patience")),
            ),
        )
        lr = validate_float(
            "learning_rate", self.learning_rate, min_val=0.0, min_inclusive=False
        )
        if self.min_lr is None:
            self.min_lr = lr * 0.1
        if self.warmup_iters is None:
            self.warmup_iters = min(20, max(1, self.max_iters // 10))
        if self.lr_decay_iters is None:
            self.lr_decay_iters = self.max_iters

        validate_int_bounds(self, ((0, ("warmup_iters", "lr_decay_iters")),))
        validate_seed(self.seed)
        validate_optim_params(
            learning_rate=self.learning_rate,
            min_lr=self.min_lr,
            weight_decay=self.weight_decay,
            grad_clip=self.grad_clip,
            dropout=self.dropout,
        )

    def fingerprint(self) -> str:
        parent_cfg = read_json(Path(self.init_from) / "config.json") or {}
        payload: dict[str, Any] = {
            "stage": "sft",
            "parent": parent_cfg.get("fingerprint") or Path(self.init_from).name,
            "data": (
                file_sha256(self.data_file)
                if self.data_file is not None
                else "tiny-shakespeare-dialogue"
            ),
            "max_iters": int(self.max_iters),
            "batch_size": int(self.batch_size),
            "gradient_accumulation_steps": int(self.gradient_accumulation_steps),
            "learning_rate": float(self.learning_rate),
            "min_lr": float(self.min_lr or 0.0),
            "warmup_iters": int(self.warmup_iters or 0),
            "lr_decay_iters": int(self.lr_decay_iters or 0),
            "weight_decay": float(self.weight_decay),
            "grad_clip": float(self.grad_clip),
            "dropout": float(self.dropout),
            "mixed_precision": self.mixed_precision,
            "seed": None if self.seed is None else int(self.seed),
        }
        if self.early_stopping_patience > 0:
            payload["early_stopping_patience"] = int(self.early_stopping_patience)
        return hash_payload(payload)

    @property
    def checkpoint_dir(self) -> Path:
        parent_slug = slug_part(Path(self.init_from).name, 32)
        return (
            self.data_path
            / "checkpoints"
            / f"sft-{parent_slug}-{self.fingerprint()[:12]}"
        )

    def to_dict(self) -> dict[str, Any]:
        out = {
            k: v for k, v in asdict(self).items() if k not in {"data_path", "data_file"}
        }
        out["init_from"] = Path(self.init_from).name
        if self.data_file is not None:
            out["data_file"] = self.data_file.name
        return out


def extract_dialogue_pairs(
    ds: dict[str, Any],
) -> dict[str, list[tuple[str, str]]]:
    """Parse consecutive (Speaker A cue, Speaker B reply) pairs from Tiny Shakespeare."""
    train_items, val_items = split_texts(ds)
    out: dict[str, list[tuple[str, str]]] = {}
    for split, items in (("train", train_items), ("val", val_items)):
        blocks = [b.strip() for b in "\n\n".join(items).split("\n\n") if b.strip()]
        turns: list[tuple[str, str]] = []
        for block in blocks:
            match = _SPEAKER_BLOCK_RE.match(block)
            if match:
                turns.append((match.group(1).strip(), match.group(2).strip()))
        pairs = [
            (f"{s1}:\n{t1}\n\n{s2}:\n", t2)
            for (s1, t1), (s2, t2) in itertools.pairwise(turns)
            if s1 != s2 and t1 and t2
        ]
        if not pairs:
            raise ValueError(f"No dialogue turn pairs extracted from {split} split")
        out[split] = pairs
    return out


def load_jsonl_pairs(
    path: Path, val_fraction: float = 0.1
) -> dict[str, list[tuple[str, str]]]:
    """Load prompt/response pairs from a UTF-8 JSONL file and split train/val."""
    validate_float(
        "val_fraction",
        val_fraction,
        min_val=0.0,
        max_val=1.0,
        min_inclusive=False,
        max_inclusive=False,
    )
    pairs: list[tuple[str, str]] = []
    with Path(path).open(encoding="utf-8") as f:
        for line_no, raw in enumerate(f, start=1):
            stripped = raw.strip()
            if not stripped:
                continue
            obj = json.loads(stripped)
            if not isinstance(obj, dict):
                raise TypeError(f"Expected JSON object on line {line_no} of {path}")
            prompt = obj.get("prompt", obj.get("user"))
            response = obj.get("response", obj.get("assistant"))
            if (
                not isinstance(prompt, str)
                or not isinstance(response, str)
                or not prompt
                or not response
            ):
                raise ValueError(
                    f"Expected non-empty 'prompt'/'response' strings on line {line_no} of {path}"
                )
            pairs.append((prompt, response))

    if len(pairs) < 2:
        raise ValueError(f"Expected at least 2 JSONL pairs in {path}, got {len(pairs)}")
    n_val = max(1, min(len(pairs) - 1, round(len(pairs) * val_fraction)))
    return {"train": pairs[:-n_val], "val": pairs[-n_val:]}


def encode_sft_pairs(
    pairs: list[tuple[str, str]],
    encode: Callable[[str], list[int]],
    eot_id: int,
    block_size: int,
) -> list[tuple[list[int], list[int]]]:
    """Encode (prompt, response) pairs into (x, y) sequences with prompt targets masked to -1."""
    examples: list[tuple[list[int], list[int]]] = []
    for prompt, response in pairs:
        p_ids = encode(prompt)
        r_ids = encode(response)
        if not p_ids or not r_ids:
            continue

        resp_with_eot = (r_ids + [eot_id])[:block_size]
        max_prompt = block_size + 1 - len(resp_with_eot)
        full = p_ids[-max_prompt:] + resp_with_eot
        x_ids = full[:-1]
        y_ids = full[1:]
        mask_len = min(len(p_ids[-max_prompt:]) - 1, len(y_ids) - 1)
        if mask_len > 0:
            y_ids[:mask_len] = [-1] * mask_len
        if x_ids and any(target != -1 for target in y_ids):
            examples.append((x_ids, y_ids))

    if not examples:
        raise ValueError("No valid SFT training examples produced after encoding")
    return examples


def sample_sft_batch(
    examples: list[tuple[list[int], list[int]]],
    batch_size: int,
    pad_id: int,
    device: torch.device,
    generator: torch.Generator | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Sample a right-padded SFT batch where padding targets are masked to -1."""
    indices = torch.randint(
        0, len(examples), (batch_size,), generator=generator
    ).tolist()
    chosen = [examples[i] for i in indices]
    max_len = max(len(x) for x, _ in chosen)

    x_batch = torch.full((batch_size, max_len), pad_id, dtype=torch.long)
    y_batch = torch.full((batch_size, max_len), -1, dtype=torch.long)
    for row_idx, (x_ids, y_ids) in enumerate(chosen):
        seq_len = len(x_ids)
        x_batch[row_idx, :seq_len] = torch.tensor(x_ids, dtype=torch.long)
        y_batch[row_idx, :seq_len] = torch.tensor(y_ids, dtype=torch.long)
    return x_batch.to(device), y_batch.to(device)


def load_eot_stage(
    init_from: str,
    data_path: Path,
    dropout: float,
    stage_name: str,
) -> tuple[CheckpointMeta, GPT, TextTokenizer, int]:
    """Load checkpoint, resolve tokenizer, and require <|endoftext|> support."""
    ckpt_dir = Path(init_from)
    ckpt_meta, model = load_checkpoint(ckpt_dir, dropout=dropout)
    tok = load_tokenizer(ckpt_meta.meta_path(data_path, checkpoint_dir=ckpt_dir))
    if tok.eot_token_id is None:
        raise ValueError(
            f"{stage_name} requires a tokenizer with <|endoftext|> ('bpe' or 'gpt2'); "
            f"checkpoint {ckpt_dir} uses {ckpt_meta.tokenizer!r}"
        )
    return ckpt_meta, model, tok, tok.eot_token_id


@torch.no_grad()
def generate_eval_completions(
    model: GPT,
    prompts: list[str],
    tok: TextTokenizer,
    eot_id: int,
    device: torch.device,
    mixed_precision: str,
    *,
    max_new_tokens: int,
    temperature: float,
    top_k: int | None,
    seed: int,
) -> list[tuple[str, bool]]:
    """Generate evaluation completions and return (decoded_text, stopped_cleanly) pairs."""
    if not prompts:
        return []
    prompt_limit = max(1, model.config.block_size - max_new_tokens)
    results: list[tuple[str, bool]] = []
    with eval_mode(model), autocast_context(device, mixed_precision):
        for offset, prompt in enumerate(prompts):
            p_ids = tok.encode(prompt)[-prompt_limit:]
            if not p_ids:
                continue
            x = torch.tensor(p_ids, dtype=torch.long, device=device).unsqueeze(0)
            out = model.generate(
                x,
                max_new_tokens,
                temperature=temperature,
                top_k=top_k,
                valid_vocab_size=tok.vocab_size,
                stop_token_id=eot_id,
                seed=seed + offset,
            )
            gen_ids = out[0, x.size(1) :].tolist()
            results.append((tok.decode(gen_ids), 0 < len(gen_ids) < max_new_tokens))
    return results


@torch.no_grad()
def evaluate_turn_metrics(
    model: GPT,
    prompts: list[str],
    tok: TextTokenizer,
    eot_id: int,
    device: torch.device,
    mixed_precision: str,
    max_new_tokens: int = 64,
    seed: int = 42,
) -> dict[str, float]:
    """Measure clean EOT turn-stopping rate and single-speaker discipline on val cues."""
    completions = generate_eval_completions(
        model,
        prompts,
        tok,
        eot_id,
        device,
        mixed_precision,
        max_new_tokens=max_new_tokens,
        temperature=0.8,
        top_k=50,
        seed=seed,
    )
    if not completions:
        return {}
    clean_stops = sum(1 for _, stopped in completions if stopped)
    no_leaks = sum(
        1 for text, _ in completions if not SPEAKER_LEAK_RE.search("\n" + text)
    )
    n = len(completions)
    return {"clean_stop_rate": clean_stops / n, "no_leak_rate": no_leaks / n}


def train_sft(
    sft_cfg: SFTConfig,
    accelerator: Accelerator | None = None,
) -> tuple[
    Accelerator,
    torch.nn.Module,
    CheckpointMeta,
    dict[str, float],
    dict[str, float],
    list[dict[str, float | int]],
]:
    """Run Stage 2 SFT on a pretrained checkpoint and return trained artifacts."""
    if (
        sft_cfg.device is None
        or sft_cfg.mixed_precision is None
        or sft_cfg.min_lr is None
        or sft_cfg.warmup_iters is None
        or sft_cfg.lr_decay_iters is None
    ):
        raise ValueError("SFTConfig fields must be initialized")

    ckpt_meta, model, tok, eot_id = load_eot_stage(
        sft_cfg.init_from, sft_cfg.data_path, sft_cfg.dropout, "Stage 2 SFT"
    )
    acc = accelerator or build_accelerator(
        device=sft_cfg.device,
        mixed_precision=sft_cfg.mixed_precision,
        gradient_accumulation_steps=sft_cfg.gradient_accumulation_steps,
    )
    if sft_cfg.seed is not None:
        set_seed(sft_cfg.seed)

    if sft_cfg.data_file is not None:
        raw_splits = load_jsonl_pairs(sft_cfg.data_file)
    else:
        raw_ds = download(sft_cfg.data_path / "download", accelerator=acc)
        raw_splits = extract_dialogue_pairs(raw_ds)

    encoded_splits = {
        split: encode_sft_pairs(pairs, tok.encode, eot_id, model.config.block_size)
        for split, pairs in raw_splits.items()
    }
    eval_prompts = [p for p, _ in raw_splits["val"][: sft_cfg.eval_samples]]

    optimizer = model.configure_optimizers(
        sft_cfg.weight_decay, sft_cfg.learning_rate, (0.9, 0.99)
    )
    acc.print(
        f"\nSFT on {acc.device} from {Path(sft_cfg.init_from).name} "
        f"(train_pairs={len(encoded_splits['train']):,}, val_pairs={len(encoded_splits['val']):,}, "
        f"mixed_precision={acc.mixed_precision})"
    )
    model, optimizer = acc.prepare(model, optimizer)
    unwrapped_base = acc.unwrap_model(model, keep_torch_compile=False)
    if not isinstance(unwrapped_base, GPT):
        raise TypeError(f"Expected GPT model, got {type(unwrapped_base).__name__}")

    train_gen = (
        torch.Generator().manual_seed(sft_cfg.seed + acc.process_index * 1000)
        if sft_cfg.seed is not None
        else None
    )

    def _next_train_batch() -> tuple[torch.Tensor, torch.Tensor]:
        return sample_sft_batch(
            encoded_splits["train"],
            sft_cfg.batch_size,
            eot_id,
            acc.device,
            generator=train_gen,
        )

    def _eval_split(examples: list[tuple[list[int], list[int]]]) -> float:
        eval_gen = (
            torch.Generator().manual_seed(sft_cfg.seed + acc.process_index * 1000)
            if sft_cfg.seed is not None
            else None
        )
        batches = (
            sample_sft_batch(
                examples,
                sft_cfg.batch_size,
                eot_id,
                acc.device,
                generator=eval_gen,
            )
            for _ in range(sft_cfg.eval_iters)
        )
        return evaluate_loss(acc, model, batches)

    losses: dict[str, float] = {}
    metrics: dict[str, float] = {}
    history: list[dict[str, float | int]] = []
    stopper = EarlyStopper(sft_cfg.early_stopping_patience)
    model.train()
    sync_device(acc.device)
    t_log = time.perf_counter()

    for iter_num in range(sft_cfg.max_iters):
        lr = get_lr(
            iter_num,
            learning_rate=sft_cfg.learning_rate,
            min_lr=sft_cfg.min_lr,
            warmup_iters=sft_cfg.warmup_iters,
            lr_decay_iters=sft_cfg.lr_decay_iters,
        )
        norm = run_optimizer_step(
            acc,
            model,
            optimizer,
            _next_train_batch,
            grad_accum=sft_cfg.gradient_accumulation_steps,
            grad_clip=sft_cfg.grad_clip,
            lr=lr,
        )

        if iter_num % sft_cfg.log_iters == 0 or iter_num == sft_cfg.max_iters - 1:
            sync_device(acc.device)
            losses = {
                split_name: _eval_split(examples)
                for split_name, examples in encoded_splits.items()
            }
            turn_metrics: dict[str, float] = {}
            turn_msg = ""
            if (
                acc.is_main_process
                and eval_prompts
                and (iter_num == 0 or iter_num == sft_cfg.max_iters - 1)
            ):
                turn_metrics = evaluate_turn_metrics(
                    unwrapped_base,
                    eval_prompts,
                    tok,
                    eot_id,
                    acc.device,
                    sft_cfg.mixed_precision,
                    seed=sft_cfg.seed if sft_cfg.seed is not None else 42,
                )
                if turn_metrics:
                    metrics = turn_metrics
                    turn_msg = (
                        f", clean_stop {turn_metrics['clean_stop_rate']:.0%}, "
                        f"no_leak {turn_metrics['no_leak_rate']:.0%}"
                    )
            dt = max(time.perf_counter() - t_log, 1e-9)
            acc.print(
                f"\tSFT Step {iter_num}: train loss {losses['train']:.4f}, "
                f"val loss {losses['val']:.4f}{turn_msg}, norm {norm:.4f} ({dt:.1f}s)"
            )
            if acc.is_main_process:
                history.append(
                    {
                        "step": iter_num,
                        "train_loss": losses["train"],
                        "val_loss": losses["val"],
                        "lr": lr,
                        "grad_norm": norm,
                        **turn_metrics,
                    }
                )

            if stopper.update(losses["val"], losses, acc, model):
                acc.print(
                    f"\tSFT early stopping at step {iter_num} "
                    f"(best val loss {stopper.best_val:.4f})."
                )
                break

            sync_device(acc.device)
            t_log = time.perf_counter()

    losses = stopper.restore(acc, model, losses)
    if (
        stopper.best_state is not None
        and not stopper.improved_last
        and acc.is_main_process
        and eval_prompts
    ):
        metrics = evaluate_turn_metrics(
            unwrapped_base,
            eval_prompts,
            tok,
            eot_id,
            acc.device,
            sft_cfg.mixed_precision,
            seed=sft_cfg.seed if sft_cfg.seed is not None else 42,
        )
    return acc, model, ckpt_meta, losses, metrics, history


def sft_checkpoint_ready(sft_cfg: SFTConfig) -> bool:
    return stage_checkpoint_ready(sft_cfg.checkpoint_dir, "sft", sft_cfg.fingerprint())


def ensure_sft_checkpoint(
    sft_cfg: SFTConfig,
    accelerator: Accelerator | None = None,
    overwrite: bool = False,
) -> Path:
    """Train and save a Stage 2 SFT checkpoint unless already cached."""
    if not overwrite and sft_checkpoint_ready(sft_cfg):
        log_message(
            f"Using cached SFT checkpoint: {sft_cfg.checkpoint_dir}", accelerator
        )
        return sft_cfg.checkpoint_dir

    acc, model, parent_meta, losses, metrics, history = train_sft(
        sft_cfg, accelerator=accelerator
    )
    unwrapped = acc.unwrap_model(model, keep_torch_compile=False)
    if not isinstance(unwrapped, GPT):
        raise TypeError(f"Expected GPT model, got {type(unwrapped).__name__}")
    meta = CheckpointMeta(
        stage="sft",
        fingerprint=sft_cfg.fingerprint(),
        init_from=sft_cfg.init_from,
        tokenizer=parent_meta.tokenizer,
        token_vocab_size=parent_meta.token_vocab_size,
        corpus_id=parent_meta.corpus_id,
        model=unwrapped.config,
        num_params=unwrapped.get_num_params(),
        config=sft_cfg.to_dict(),
        losses=losses,
        metrics=metrics,
        history=history,
    )
    return save_stage_checkpoint(acc, model, sft_cfg.checkpoint_dir, meta)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Stage 2: Dialogue-Turn Supervised Fine-Tuning (SFT)"
    )
    parser.add_argument("--init-from", type=Path, default=None)
    parser.add_argument("--data", type=Path, default=None)
    parser.add_argument("--max-iters", type=int, default=200)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--grad-accum", type=int, default=1)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument(
        "--early-stopping", dest="early_stopping_patience", type=int, default=0
    )
    parser.add_argument("--log-iters", type=int, default=50)
    parser.add_argument("--eval-iters", type=int, default=10)
    parser.add_argument("--eval-samples", type=int, default=16)
    parser.add_argument("--device", choices=VALID_DEVICES, default=None)
    parser.add_argument("--data-path", type=Path, default=_DEFAULT_ROOT / "data")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    try:
        base_dir = resolve_checkpoint(
            args.init_from, args.data_path, preferred_stages=("pretrain",)
        )
        sft_cfg = SFTConfig(
            init_from=str(base_dir),
            data_file=args.data,
            data_path=args.data_path,
            max_iters=args.max_iters,
            batch_size=args.batch_size,
            gradient_accumulation_steps=args.grad_accum,
            learning_rate=args.lr,
            early_stopping_patience=args.early_stopping_patience,
            log_iters=args.log_iters,
            eval_iters=args.eval_iters,
            eval_samples=args.eval_samples,
            device=args.device,
        )
        ensure_sft_checkpoint(sft_cfg, overwrite=args.overwrite)
    except (FileNotFoundError, TypeError, ValueError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
