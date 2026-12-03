from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import re
import time
from collections.abc import Callable
from contextlib import nullcontext
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from typing import Any

import torch
from accelerate import Accelerator
from accelerate.utils import set_seed
from datasets import DatasetDict

from hyperparameters import (
    _DEFAULT_ROOT,
    VALID_DEVICES,
    VALID_PRECISIONS,
    TrainConfig,
    file_sha256,
    is_int,
    read_json,
    read_safetensors_keys,
)
from model import GPT
from tokenizer import _split_texts, download, get_eot_token_id, load_tokenizer
from train import (
    build_accelerator,
    get_lr,
    list_checkpoints,
    load_checkpoint,
    save_checkpoint,
)

_AMP_DTYPES = {"bf16": torch.bfloat16, "fp16": torch.float16}
_SPEAKER_BLOCK_RE = re.compile(r"^([A-Z][A-Za-z0-9 .\-]{0,30}):\n(.+)$", re.DOTALL)
_SPEAKER_LEAK_RE = re.compile(r"\n[A-Z][A-Za-z0-9 .\-]{0,30}:\n")


def _slug_part(value: str) -> str:
    return re.sub(r"[^a-zA-Z0-9._-]+", "-", value).strip("-") or "ckpt"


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
    min_lr: float = 2e-5
    warmup_iters: int = 20
    lr_decay_iters: int | None = None
    weight_decay: float = 0.01
    grad_clip: float = 1.0
    dropout: float = 0.1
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

        preset = TrainConfig.auto(device=self.device, data_path=self.data_path)
        if self.device is None:
            self.device = preset.device
        if self.mixed_precision is None:
            self.mixed_precision = preset.mixed_precision
        if self.lr_decay_iters is None:
            self.lr_decay_iters = self.max_iters

        if self.device not in VALID_DEVICES:
            raise ValueError(
                f"Unsupported device {self.device!r}; expected one of {sorted(VALID_DEVICES)}"
            )
        if self.mixed_precision not in VALID_PRECISIONS:
            raise ValueError(
                f"Unsupported mixed_precision {self.mixed_precision!r}; expected one of {sorted(VALID_PRECISIONS)}"
            )
        if self.device == "mps" and self.mixed_precision == "fp16":
            raise ValueError("MPS does not support fp16 autocast; use 'bf16' or 'no'")

        for min_val, names in (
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
            (0, ("warmup_iters", "lr_decay_iters", "eval_samples")),
        ):
            for name in names:
                val = getattr(self, name)
                if not is_int(val) or val < min_val:
                    raise ValueError(
                        f"{name} must be an integer >= {min_val}, got {val!r}"
                    )

        if self.seed is not None and not is_int(self.seed):
            raise ValueError(f"seed must be an integer or None, got {self.seed!r}")
        if not 0.0 <= self.dropout < 1.0:
            raise ValueError(f"dropout must be in [0, 1), got {self.dropout}")
        if self.weight_decay < 0 or self.grad_clip < 0:
            raise ValueError("weight_decay and grad_clip must be >= 0")
        if self.learning_rate <= 0 or not 0.0 <= self.min_lr <= self.learning_rate:
            raise ValueError(
                f"Expected 0 <= min_lr <= learning_rate and learning_rate > 0, "
                f"got min_lr={self.min_lr}, learning_rate={self.learning_rate}"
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
            "min_lr": float(self.min_lr),
            "warmup_iters": int(self.warmup_iters),
            "lr_decay_iters": int(self.lr_decay_iters or 0),
            "weight_decay": float(self.weight_decay),
            "grad_clip": float(self.grad_clip),
            "dropout": float(self.dropout),
            "mixed_precision": self.mixed_precision,
            "seed": None if self.seed is None else int(self.seed),
        }
        encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode(
            "utf-8"
        )
        return hashlib.sha256(encoded).hexdigest()

    @property
    def checkpoint_dir(self) -> Path:
        parent_slug = _slug_part(Path(self.init_from).name)[:32]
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
    ds: DatasetDict | dict[str, Any],
) -> dict[str, list[tuple[str, str]]]:
    """Parse consecutive (Speaker A cue, Speaker B reply) pairs from Tiny Shakespeare."""
    train_items, val_items = _split_texts(ds)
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
    pairs: list[tuple[str, str]] = []
    for line_no, raw in enumerate(
        Path(path).read_text(encoding="utf-8").splitlines(), start=1
    ):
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
        if max_prompt < 1:
            resp_with_eot = resp_with_eot[:block_size]
            p_ids = p_ids[-1:]
        else:
            p_ids = p_ids[-max_prompt:]

        full = p_ids + resp_with_eot
        x_ids = full[:-1]
        y_ids = full[1:]
        mask_len = min(len(p_ids) - 1, len(y_ids) - 1)
        for i in range(mask_len):
            y_ids[i] = -1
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


@torch.no_grad()
def _estimate_sft_loss(
    sft_cfg: SFTConfig,
    accelerator: Accelerator,
    model: torch.nn.Module,
    splits: dict[str, list[tuple[list[int], list[int]]]],
    pad_id: int,
) -> dict[str, float]:
    out: dict[str, float] = {}
    was_training = model.training
    model.eval()
    try:
        for split_name, examples in splits.items():
            eval_gen = (
                torch.Generator().manual_seed(sft_cfg.seed)
                if sft_cfg.seed is not None
                else None
            )
            losses: list[torch.Tensor] = []
            for _ in range(sft_cfg.eval_iters):
                x, y = sample_sft_batch(
                    examples,
                    sft_cfg.batch_size,
                    pad_id,
                    accelerator.device,
                    generator=eval_gen,
                )
                with accelerator.autocast():
                    _, loss = model(x, y, return_logits=False)
                losses.append(loss.detach())
            mean_loss = torch.stack(losses).mean()
            out[split_name] = float(
                accelerator.reduce(mean_loss, reduction="mean").item()
            )
    finally:
        if was_training:
            model.train()
    return out


@torch.no_grad()
def evaluate_turn_metrics(
    model: GPT,
    prompts: list[str],
    encode: Callable[[str], list[int]],
    decode: Callable[[list[int]], str],
    eot_id: int,
    tok_vocab_size: int,
    device: torch.device,
    mixed_precision: str,
    max_new_tokens: int = 64,
    seed: int = 42,
) -> dict[str, float]:
    """Measure clean EOT turn-stopping rate and single-speaker discipline on val cues."""
    if not prompts:
        return {}
    amp_dtype = _AMP_DTYPES.get(mixed_precision)
    amp_ctx = (
        torch.autocast(device_type=device.type, dtype=amp_dtype)
        if amp_dtype is not None and device.type in {"cuda", "mps"}
        else nullcontext()
    )
    was_training = model.training
    model.eval()
    clean_stops = 0
    no_leaks = 0
    evaluated = 0
    try:
        prompt_limit = (
            model.config.block_size - max_new_tokens
            if model.config.block_size > max_new_tokens
            else model.config.block_size
        )
        with amp_ctx:
            for offset, prompt in enumerate(prompts):
                p_ids = encode(prompt)[-prompt_limit:]
                if not p_ids:
                    continue
                x = torch.tensor(p_ids, dtype=torch.long, device=device).unsqueeze(0)
                out = model.generate(
                    x,
                    max_new_tokens,
                    temperature=0.8,
                    top_k=50,
                    valid_vocab_size=tok_vocab_size,
                    stop_token_id=eot_id,
                    seed=seed + offset,
                )
                gen_ids = out[0, x.size(1) :].tolist()
                stopped_cleanly = len(gen_ids) < max_new_tokens and len(gen_ids) > 0
                gen_text = decode(gen_ids)
                leaked = bool(_SPEAKER_LEAK_RE.search("\n" + gen_text))
                if stopped_cleanly:
                    clean_stops += 1
                if not leaked:
                    no_leaks += 1
                evaluated += 1
    finally:
        if was_training:
            model.train()

    if evaluated == 0:
        return {}
    return {
        "clean_stop_rate": clean_stops / evaluated,
        "no_leak_rate": no_leaks / evaluated,
    }


def _resolve_meta_path(ckpt_cfg: TrainConfig, data_path: Path) -> Path | None:
    if ckpt_cfg.tokenizer == "gpt2":
        return None
    if ckpt_cfg.meta_path.is_file():
        return ckpt_cfg.meta_path
    fallback = data_path / ckpt_cfg.meta_path.relative_to(ckpt_cfg.data_path)
    return fallback if fallback.is_file() else None


def _build_train_view(ckpt_cfg: TrainConfig, sft_cfg: SFTConfig) -> TrainConfig:
    assert sft_cfg.device is not None and sft_cfg.mixed_precision is not None
    assert sft_cfg.lr_decay_iters is not None
    return replace(
        ckpt_cfg,
        data_path=sft_cfg.data_path,
        init_from=Path(sft_cfg.init_from).name,
        batch_size=sft_cfg.batch_size,
        gradient_accumulation_steps=sft_cfg.gradient_accumulation_steps,
        learning_rate=sft_cfg.learning_rate,
        min_lr=sft_cfg.min_lr,
        warmup_iters=sft_cfg.warmup_iters,
        lr_decay_iters=sft_cfg.lr_decay_iters,
        max_iters=sft_cfg.max_iters,
        weight_decay=sft_cfg.weight_decay,
        grad_clip=sft_cfg.grad_clip,
        dropout=sft_cfg.dropout,
        eval_iters=sft_cfg.eval_iters,
        log_iters=sft_cfg.log_iters,
        device=sft_cfg.device,
        mixed_precision=sft_cfg.mixed_precision,
        compile=False,
        seed=sft_cfg.seed,
    )


def train_sft(
    sft_cfg: SFTConfig,
    accelerator: Accelerator | None = None,
) -> tuple[
    Accelerator,
    torch.nn.Module,
    TrainConfig,
    dict[str, float],
    dict[str, float],
    list[dict[str, float | int]],
]:
    """Run Stage 2 SFT on a pretrained checkpoint and return trained artifacts."""
    ckpt_dir = Path(sft_cfg.init_from)
    ckpt_cfg, model = load_checkpoint(ckpt_dir, dropout=sft_cfg.dropout)
    meta_path = _resolve_meta_path(ckpt_cfg, sft_cfg.data_path)
    eot_id = get_eot_token_id(meta_path)
    if eot_id is None:
        raise ValueError(
            "Stage 2 SFT requires a tokenizer with <|endoftext|> ('bpe' or 'gpt2'); "
            f"checkpoint {ckpt_dir} uses {ckpt_cfg.tokenizer!r}"
        )
    tok_vocab_size, encode, decode = load_tokenizer(meta_path)

    train_view = _build_train_view(ckpt_cfg, sft_cfg)
    accelerator = accelerator or build_accelerator(train_view)
    if sft_cfg.seed is not None:
        set_seed(sft_cfg.seed)

    if sft_cfg.data_file is not None:
        raw_splits = load_jsonl_pairs(sft_cfg.data_file)
    else:
        ds = download(train_view)
        raw_splits = extract_dialogue_pairs(ds)

    encoded_splits = {
        split: encode_sft_pairs(pairs, encode, eot_id, model.config.block_size)
        for split, pairs in raw_splits.items()
    }
    eval_prompts = [p for p, _ in raw_splits["val"][: sft_cfg.eval_samples]]

    optimizer = model.configure_optimizers(
        sft_cfg.weight_decay, sft_cfg.learning_rate, (0.9, 0.99)
    )
    accelerator.print(
        f"\nSFT on {accelerator.device} from {ckpt_dir.name} "
        f"(train_pairs={len(encoded_splits['train']):,}, val_pairs={len(encoded_splits['val']):,}, "
        f"mixed_precision={accelerator.mixed_precision})"
    )
    model, optimizer = accelerator.prepare(model, optimizer)
    unwrapped_base = accelerator.unwrap_model(model, keep_torch_compile=False)
    assert isinstance(unwrapped_base, GPT)

    train_gen = (
        torch.Generator().manual_seed(sft_cfg.seed + accelerator.process_index * 1000)
        if sft_cfg.seed is not None
        else None
    )

    losses: dict[str, float] = {}
    metrics: dict[str, float] = {}
    history: list[dict[str, float | int]] = []
    norm_tensor: torch.Tensor | None = None
    model.train()
    t_log = time.perf_counter()

    for iter_num in range(sft_cfg.max_iters):
        x, y = sample_sft_batch(
            encoded_splits["train"],
            sft_cfg.batch_size,
            eot_id,
            accelerator.device,
            generator=train_gen,
        )
        with accelerator.accumulate(model):
            with accelerator.autocast():
                _, loss = model(x, y, return_logits=False)
            accelerator.backward(loss)

            if accelerator.sync_gradients:
                if sft_cfg.grad_clip > 0:
                    norm_tensor = accelerator.clip_grad_norm_(
                        model.parameters(), sft_cfg.grad_clip
                    )
                lr = get_lr(train_view, iter_num)
                for group in optimizer.param_groups:
                    group["lr"] = lr
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)

        if iter_num % sft_cfg.log_iters == 0 or iter_num == sft_cfg.max_iters - 1:
            losses = _estimate_sft_loss(
                sft_cfg, accelerator, model, encoded_splits, eot_id
            )
            norm = float(norm_tensor.item()) if norm_tensor is not None else 0.0
            turn_msg = ""
            if (
                accelerator.is_main_process
                and eval_prompts
                and (iter_num == 0 or iter_num == sft_cfg.max_iters - 1)
            ):
                metrics = evaluate_turn_metrics(
                    unwrapped_base,
                    eval_prompts,
                    encode,
                    decode,
                    eot_id,
                    tok_vocab_size,
                    accelerator.device,
                    train_view.mixed_precision,
                    seed=sft_cfg.seed if sft_cfg.seed is not None else 42,
                )
                if metrics:
                    turn_msg = (
                        f", clean_stop {metrics['clean_stop_rate']:.0%}, "
                        f"no_leak {metrics['no_leak_rate']:.0%}"
                    )
            dt = max(time.perf_counter() - t_log, 1e-9)
            accelerator.print(
                f"\tSFT Step {iter_num}: train loss {losses['train']:.4f}, "
                f"val loss {losses['val']:.4f}{turn_msg}, norm {norm:.4f} ({dt:.1f}s)"
            )
            if accelerator.is_main_process:
                entry: dict[str, float | int] = {
                    "step": iter_num,
                    "train_loss": losses["train"],
                    "val_loss": losses["val"],
                    "lr": get_lr(train_view, iter_num),
                    "grad_norm": norm,
                }
                entry.update(metrics)
                history.append(entry)
            t_log = time.perf_counter()

    return accelerator, model, train_view, losses, metrics, history


def sft_checkpoint_ready(sft_cfg: SFTConfig) -> bool:
    keys = read_safetensors_keys(sft_cfg.checkpoint_dir / "model.safetensors")
    saved = read_json(sft_cfg.checkpoint_dir / "config.json")
    return bool(
        keys
        and saved is not None
        and saved.get("stage") == "sft"
        and saved.get("fingerprint") == sft_cfg.fingerprint()
    )


def ensure_sft_checkpoint(
    sft_cfg: SFTConfig,
    accelerator: Accelerator | None = None,
    overwrite: bool = False,
) -> Path:
    """Train and save a Stage 2 SFT checkpoint unless already cached."""
    if not overwrite and sft_checkpoint_ready(sft_cfg):
        print(f"Using cached SFT checkpoint: {sft_cfg.checkpoint_dir}")
        return sft_cfg.checkpoint_dir

    acc, model, train_view, losses, metrics, history = train_sft(
        sft_cfg, accelerator=accelerator
    )
    return save_checkpoint(
        train_view,
        acc,
        model,
        losses=losses,
        checkpoint_dir=sft_cfg.checkpoint_dir,
        history=history,
        extra_meta={
            "stage": "sft",
            "fingerprint": sft_cfg.fingerprint(),
            "metrics": metrics,
            "sft_config": sft_cfg.to_dict(),
        },
    )


def _resolve_base_checkpoint(init_from: Path | None, data_path: Path) -> Path:
    if init_from is not None:
        if init_from.is_dir():
            return init_from
        named = data_path / "checkpoints" / init_from
        if named.is_dir():
            return named
        raise FileNotFoundError(f"Base checkpoint not found: {init_from}")

    runs = [r for r in list_checkpoints(data_path) if r["stage"] == "pretrain"]
    if not runs:
        runs = list_checkpoints(data_path)
    if runs:
        chosen = runs[0]["path"]
        print(f"Using base checkpoint: {chosen}")
        return chosen
    raise FileNotFoundError(
        f"No checkpoints found in {data_path / 'checkpoints'}; run `uv run python src/train.py` first."
    )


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
    parser.add_argument("--log-iters", type=int, default=50)
    parser.add_argument("--eval-iters", type=int, default=10)
    parser.add_argument("--eval-samples", type=int, default=16)
    parser.add_argument("--device", choices=VALID_DEVICES, default=None)
    parser.add_argument("--data-path", type=Path, default=_DEFAULT_ROOT / "data")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    try:
        base_dir = _resolve_base_checkpoint(args.init_from, args.data_path)
        sft_cfg = SFTConfig(
            init_from=str(base_dir),
            data_file=args.data,
            data_path=args.data_path,
            max_iters=args.max_iters,
            batch_size=args.batch_size,
            gradient_accumulation_steps=args.grad_accum,
            learning_rate=args.lr,
            min_lr=args.lr * 0.1,
            warmup_iters=min(20, max(1, args.max_iters // 10)),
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
