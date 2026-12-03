from __future__ import annotations

import argparse
import copy
import re
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from typing import Any

import torch
from accelerate import Accelerator
from accelerate.utils import set_seed
from torch.nn import functional as F

from hyperparameters import (
    _DEFAULT_ROOT,
    SPEAKER_LEAK_RE,
    VALID_DEVICES,
    TrainConfig,
    hash_payload,
    is_int,
    read_json,
    slug_part,
    validate_int_bounds,
    validate_runtime,
    validate_seed,
)
from model import GPT
from sft import extract_dialogue_pairs, generate_eval_completions, load_eot_stage
from tokenizer import download
from train import (
    build_accelerator,
    log_message,
    resolve_checkpoint,
    save_checkpoint,
    stage_checkpoint_ready,
    sync_device,
)

_RHYME_RE = re.compile(r"[aeiouy]+[^aeiouy]*e?$")
_WORD_RE = re.compile(r"[a-zA-Z]+")


@dataclass
class RLConfig:
    """Hyperparameters and paths for Stage 3 verifiable-reward RL (mini-GRPO)."""

    init_from: str
    data_path: Path = field(default_factory=lambda: _DEFAULT_ROOT / "data")
    max_iters: int = 100
    group_size: int = 8
    max_new_tokens: int = 48
    temperature: float = 0.9
    top_k: int | None = 50
    learning_rate: float = 3e-5
    kl_coef: float = 0.05
    grad_clip: float = 1.0
    log_iters: int = 20
    eval_prompts: int = 16
    device: str | None = None
    mixed_precision: str | None = None
    seed: int | None = 42

    def __post_init__(self) -> None:
        self.data_path = Path(self.data_path)
        preset = TrainConfig.auto(device=self.device, data_path=self.data_path)
        if self.device is None:
            self.device = preset.device
        if self.mixed_precision is None:
            self.mixed_precision = preset.mixed_precision

        validate_runtime(self.device, self.mixed_precision)
        validate_int_bounds(
            self,
            (
                (1, ("max_iters", "log_iters")),
                (2, ("group_size", "max_new_tokens")),
                (0, ("eval_prompts",)),
            ),
        )
        if self.top_k is not None and (not is_int(self.top_k) or self.top_k < 1):
            raise ValueError(f"top_k must be None or >= 1, got {self.top_k!r}")
        validate_seed(self.seed)
        if isinstance(self.temperature, bool) or self.temperature <= 0:
            raise ValueError(f"temperature must be > 0, got {self.temperature}")
        if self.learning_rate <= 0:
            raise ValueError(f"learning_rate must be > 0, got {self.learning_rate}")
        if self.kl_coef < 0 or self.grad_clip < 0:
            raise ValueError("kl_coef and grad_clip must be >= 0")

    def fingerprint(self) -> str:
        parent_cfg = read_json(Path(self.init_from) / "config.json") or {}
        return hash_payload(
            {
                "stage": "rl",
                "parent": parent_cfg.get("fingerprint") or Path(self.init_from).name,
                "max_iters": int(self.max_iters),
                "group_size": int(self.group_size),
                "max_new_tokens": int(self.max_new_tokens),
                "temperature": float(self.temperature),
                "top_k": None if self.top_k is None else int(self.top_k),
                "learning_rate": float(self.learning_rate),
                "kl_coef": float(self.kl_coef),
                "grad_clip": float(self.grad_clip),
                "mixed_precision": self.mixed_precision,
                "seed": None if self.seed is None else int(self.seed),
            }
        )

    @property
    def checkpoint_dir(self) -> Path:
        parent_slug = slug_part(Path(self.init_from).name)[:32]
        return (
            self.data_path
            / "checkpoints"
            / f"rl-{parent_slug}-{self.fingerprint()[:12]}"
        )

    def to_dict(self) -> dict[str, Any]:
        out = {k: v for k, v in asdict(self).items() if k != "data_path"}
        out["init_from"] = Path(self.init_from).name
        return out


def rhyme_key(word: str) -> str:
    """Extract a lightweight phonetic suffix for end-of-line rhyme detection."""
    cleaned = re.sub(r"[^a-z]", "", word.lower())
    if len(cleaned) < 2:
        return ""
    match = _RHYME_RE.search(cleaned)
    if not match:
        return ""
    suffix = match.group(0)
    return suffix if len(suffix) >= 2 else ""


def score_couplet(text: str, stopped_cleanly: bool) -> dict[str, float]:
    """Score a Shakespeare completion in [0, 1] for 2-line rhyming couplet quality."""
    cleaned = text.strip()
    lines = [ln.strip() for ln in cleaned.splitlines() if ln.strip()]
    leaked = bool(SPEAKER_LEAK_RE.search("\n" + text))

    stop_score = 0.15 if (stopped_cleanly and bool(cleaned)) else 0.0
    leak_score = 0.15 if (bool(cleaned) and not leaked) else 0.0

    n_lines = len(lines)
    two_line = n_lines == 2
    line_score = (0.20 / (1.0 + abs(n_lines - 2))) if n_lines > 0 else 0.0
    if two_line and all(20 <= len(ln) <= 65 for ln in lines):
        len_score = 0.10
    elif n_lines >= 2 and all(15 <= len(ln) <= 75 for ln in lines[:2]):
        len_score = 0.05
    else:
        len_score = 0.0

    words = [w.lower() for w in _WORD_RE.findall(cleaned)]
    if len(words) >= 6:
        trigrams = list(zip(words, words[1:], words[2:], strict=False))
        dup_ratio = 1.0 - (len(set(trigrams)) / len(trigrams))
    else:
        dup_ratio = 0.0
    rep_penalty = 0.25 * dup_ratio
    fluency_score = 0.10 if (len(words) >= 6 and dup_ratio == 0.0) else 0.0

    rhyme_match = False
    if n_lines >= 2:
        w1_list = _WORD_RE.findall(lines[-2])
        w2_list = _WORD_RE.findall(lines[-1])
        if w1_list and w2_list:
            w1, w2 = w1_list[-1].lower(), w2_list[-1].lower()
            k1, k2 = rhyme_key(w1), rhyme_key(w2)
            rhyme_match = bool(w1 != w2 and k1 and k1 == k2)

    rhyme_score = (0.30 if two_line else 0.15) if rhyme_match else 0.0
    total = max(
        0.0,
        min(
            1.0,
            stop_score
            + leak_score
            + line_score
            + len_score
            + fluency_score
            + rhyme_score
            - rep_penalty,
        ),
    )
    return {
        "reward": total,
        "clean_stop": 1.0 if (stopped_cleanly and bool(cleaned)) else 0.0,
        "two_line": 1.0 if two_line else 0.0,
        "rhyme": 1.0 if rhyme_match else 0.0,
    }


def token_logprobs(
    model: torch.nn.Module,
    x: torch.Tensor,
    y: torch.Tensor,
    valid_vocab_size: int | None = None,
) -> torch.Tensor:
    """Compute per-token float32 log-probabilities log P(y_t | x_<=t) of shape (B, T)."""
    x = x.contiguous()
    y = y.contiguous()
    logits, _ = model(x, full_logits=True)
    if logits is None:
        raise RuntimeError("Expected logits from model forward")
    scores = logits.float()
    if valid_vocab_size is not None and valid_vocab_size < scores.size(-1):
        if y.numel() == 0 or int(y.max().item()) < valid_vocab_size:
            scores = scores[:, :, :valid_vocab_size]
        else:
            scores = scores.clone()
            scores[:, :, valid_vocab_size:] = -float("inf")
    return -F.cross_entropy(
        scores.reshape(-1, scores.size(-1)), y.reshape(-1), reduction="none"
    ).view_as(y)


def grpo_loss(
    policy_logp: torch.Tensor,
    ref_logp: torch.Tensor,
    mask: torch.Tensor,
    rewards: torch.Tensor,
    kl_coef: float = 0.05,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Compute group-relative policy gradient loss with non-negative Schulman k3 KL penalty."""
    mask_f = mask.to(dtype=policy_logp.dtype)
    counts = mask_f.sum(dim=-1).clamp_min(1.0)

    delta = (ref_logp.detach() - policy_logp).clamp(-20.0, 20.0)
    kl_per_tok = torch.exp(delta) - delta - 1.0
    mean_kl = ((kl_per_tok * mask_f).sum(dim=-1) / counts).mean()

    reward_std = rewards.std(unbiased=False)
    if float(reward_std.item()) < 1e-6:
        loss = kl_coef * mean_kl
        return loss, {"kl": float(mean_kl.detach().item()), "adv_std": 0.0}

    advantages = (rewards - rewards.mean()) / (reward_std + 1e-8)
    seq_logp = (policy_logp * mask_f).sum(dim=-1) / counts
    pg_loss = -(advantages.detach() * seq_logp).mean()
    loss = pg_loss + kl_coef * mean_kl
    return loss, {
        "kl": float(mean_kl.detach().item()),
        "adv_std": float(advantages.std(unbiased=False).detach().item()),
    }


def _decode_and_mask_rollouts(
    gen: torch.Tensor,
    prompt_len: int,
    seq_len: int,
    eot_id: int,
    decode: Callable[[list[int]], str],
) -> tuple[torch.Tensor, list[dict[str, float]]]:
    bsz, gen_len = gen.size()
    mask = torch.zeros((bsz, seq_len), dtype=torch.bool, device=gen.device)
    scores: list[dict[str, float]] = []
    start_pos = prompt_len - 1

    for row_idx, row in enumerate(gen.tolist()):
        if eot_id in row:
            first_eot = row.index(eot_id)
            stopped_cleanly = True
            valid_len = first_eot + 1
            text = decode(row[:first_eot])
        else:
            stopped_cleanly = False
            valid_len = gen_len
            text = decode(row)
        mask[row_idx, start_pos : start_pos + valid_len] = True
        scores.append(score_couplet(text, stopped_cleanly))
    return mask, scores


@torch.no_grad()
def evaluate_couplet_metrics(
    model: GPT,
    prompts: list[str],
    encode: Callable[[str], list[int]],
    decode: Callable[[list[int]], str],
    eot_id: int,
    tok_vocab_size: int,
    rl_cfg: RLConfig,
    device: torch.device,
) -> dict[str, float]:
    """Evaluate mean couplet rubric score, clean stop rate, 2-line rate, and rhyme rate."""
    if rl_cfg.mixed_precision is None:
        raise ValueError("RLConfig mixed_precision must be initialized")
    completions = generate_eval_completions(
        model,
        prompts,
        encode,
        decode,
        eot_id,
        tok_vocab_size,
        device,
        rl_cfg.mixed_precision,
        max_new_tokens=rl_cfg.max_new_tokens,
        temperature=rl_cfg.temperature,
        top_k=rl_cfg.top_k,
        seed=rl_cfg.seed if rl_cfg.seed is not None else 42,
    )
    if not completions:
        return {}
    totals = {"reward": 0.0, "clean_stop": 0.0, "two_line": 0.0, "rhyme": 0.0}
    for text, stopped_cleanly in completions:
        res = score_couplet(text, stopped_cleanly)
        for k in totals:
            totals[k] += res[k]
    n = len(completions)
    return {
        "reward": totals["reward"] / n,
        "clean_stop_rate": totals["clean_stop"] / n,
        "two_line_rate": totals["two_line"] / n,
        "rhyme_rate": totals["rhyme"] / n,
    }


def _build_rl_train_view(ckpt_cfg: TrainConfig, rl_cfg: RLConfig) -> TrainConfig:
    if rl_cfg.device is None or rl_cfg.mixed_precision is None:
        raise ValueError("RLConfig runtime fields must be initialized")
    return replace(
        ckpt_cfg,
        data_path=rl_cfg.data_path,
        init_from=Path(rl_cfg.init_from).name,
        batch_size=rl_cfg.group_size,
        gradient_accumulation_steps=1,
        learning_rate=rl_cfg.learning_rate,
        min_lr=rl_cfg.learning_rate,
        warmup_iters=0,
        lr_decay_iters=0,
        max_iters=rl_cfg.max_iters,
        weight_decay=0.0,
        grad_clip=rl_cfg.grad_clip,
        dropout=0.0,
        log_iters=rl_cfg.log_iters,
        device=rl_cfg.device,
        mixed_precision=rl_cfg.mixed_precision,
        compile=False,
        seed=rl_cfg.seed,
    )


def train_rl(
    rl_cfg: RLConfig,
    accelerator: Accelerator | None = None,
) -> tuple[
    Accelerator,
    torch.nn.Module,
    TrainConfig,
    dict[str, float],
    list[dict[str, float | int]],
]:
    """Run Stage 3 verifiable-reward mini-GRPO and return trained artifacts."""
    ckpt_cfg, model, eot_id, tok_vocab_size, encode, decode = load_eot_stage(
        rl_cfg.init_from, rl_cfg.data_path, 0.0, "Stage 3 RL"
    )
    if rl_cfg.max_new_tokens >= model.config.block_size:
        raise ValueError(
            f"max_new_tokens ({rl_cfg.max_new_tokens}) must be < model block_size ({model.config.block_size})"
        )

    train_view = _build_rl_train_view(ckpt_cfg, rl_cfg)
    accelerator = accelerator or build_accelerator(train_view)
    if rl_cfg.seed is not None:
        set_seed(rl_cfg.seed)

    dialogue = extract_dialogue_pairs(download(train_view))
    prompt_limit = max(1, model.config.block_size - rl_cfg.max_new_tokens)
    train_prompts = [
        ids
        for p, _ in dialogue["train"]
        if (ids := encode(p)[-prompt_limit:]) and len(ids) > 0
    ]
    eval_cues = [p for p, _ in dialogue["val"][: rl_cfg.eval_prompts]]
    if not train_prompts:
        raise ValueError("No valid training cues for RL")

    ref_model = copy.deepcopy(model)
    ref_model.eval()
    for param in ref_model.parameters():
        param.requires_grad_(False)
    ref_model.to(accelerator.device)

    optimizer = model.configure_optimizers(0.0, rl_cfg.learning_rate, (0.9, 0.99))
    accelerator.print(
        f"\nRL (mini-GRPO) on {accelerator.device} from {Path(rl_cfg.init_from).name} "
        f"(cues={len(train_prompts):,}, G={rl_cfg.group_size}, "
        f"kl_coef={rl_cfg.kl_coef}, mixed_precision={accelerator.mixed_precision})"
    )
    model, optimizer = accelerator.prepare(model, optimizer)
    unwrapped = accelerator.unwrap_model(model, keep_torch_compile=False)
    if not isinstance(unwrapped, GPT):
        raise TypeError(f"Expected GPT model, got {type(unwrapped).__name__}")
    model.eval()

    prompt_gen = (
        torch.Generator().manual_seed(rl_cfg.seed + accelerator.process_index * 1000)
        if rl_cfg.seed is not None
        else None
    )

    metrics: dict[str, float] = {}
    history: list[dict[str, float | int]] = []
    sync_device(accelerator.device)
    t_log = time.perf_counter()

    for iter_num in range(rl_cfg.max_iters):
        p_idx = int(
            torch.randint(0, len(train_prompts), (1,), generator=prompt_gen).item()
        )
        p_ids = train_prompts[p_idx]
        prompt_t = torch.tensor(
            p_ids, dtype=torch.long, device=accelerator.device
        ).unsqueeze(0)
        prompt_batch = prompt_t.expand(rl_cfg.group_size, -1)
        prompt_len = prompt_t.size(1)

        rollout_seed = (
            rl_cfg.seed + iter_num * 100 + accelerator.process_index
            if rl_cfg.seed is not None
            else None
        )
        with torch.no_grad(), accelerator.autocast():
            rollouts = unwrapped.generate(
                prompt_batch,
                rl_cfg.max_new_tokens,
                temperature=rl_cfg.temperature,
                top_k=rl_cfg.top_k,
                valid_vocab_size=tok_vocab_size,
                stop_token_id=eot_id,
                seed=rollout_seed,
            )

        gen = rollouts[:, prompt_len:]
        if gen.size(1) < rl_cfg.max_new_tokens:
            eot_col = torch.full(
                (rl_cfg.group_size, 1),
                eot_id,
                dtype=torch.long,
                device=accelerator.device,
            )
            rollouts = torch.cat([rollouts, eot_col], dim=1)
            gen = rollouts[:, prompt_len:]

        x_seq = rollouts[:, :-1].contiguous()
        y_seq = rollouts[:, 1:].contiguous()
        mask, scored = _decode_and_mask_rollouts(
            gen, prompt_len, y_seq.size(1), eot_id, decode
        )
        rewards_t = torch.tensor(
            [s["reward"] for s in scored],
            dtype=torch.float32,
            device=accelerator.device,
        )

        with torch.no_grad(), accelerator.autocast():
            ref_logp = token_logprobs(ref_model, x_seq, y_seq, tok_vocab_size)

        with accelerator.autocast():
            policy_logp = token_logprobs(model, x_seq, y_seq, tok_vocab_size)
            loss, stats = grpo_loss(
                policy_logp, ref_logp, mask, rewards_t, kl_coef=rl_cfg.kl_coef
            )

        accelerator.backward(loss)
        norm = 0.0
        if rl_cfg.grad_clip > 0:
            norm_t = accelerator.clip_grad_norm_(model.parameters(), rl_cfg.grad_clip)
            norm = float(norm_t.item())
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)

        if iter_num % rl_cfg.log_iters == 0 or iter_num == rl_cfg.max_iters - 1:
            sync_device(accelerator.device)
            if accelerator.is_main_process and eval_cues:
                metrics = evaluate_couplet_metrics(
                    unwrapped,
                    eval_cues,
                    encode,
                    decode,
                    eot_id,
                    tok_vocab_size,
                    rl_cfg,
                    accelerator.device,
                )
            else:
                metrics = {
                    "reward": float(rewards_t.mean().item()),
                    "clean_stop_rate": sum(s["clean_stop"] for s in scored)
                    / len(scored),
                    "two_line_rate": sum(s["two_line"] for s in scored) / len(scored),
                    "rhyme_rate": sum(s["rhyme"] for s in scored) / len(scored),
                }
            metrics["kl"] = stats["kl"]
            dt = max(time.perf_counter() - t_log, 1e-9)
            accelerator.print(
                f"\tRL Step {iter_num}: reward {metrics['reward']:.3f}, "
                f"stop {metrics['clean_stop_rate']:.0%}, 2-line {metrics['two_line_rate']:.0%}, "
                f"rhyme {metrics['rhyme_rate']:.0%}, kl {stats['kl']:.4f}, norm {norm:.3f} ({dt:.1f}s)"
            )
            if accelerator.is_main_process:
                history.append(
                    {
                        "step": iter_num,
                        **metrics,
                        "lr": rl_cfg.learning_rate,
                        "grad_norm": norm,
                    }
                )
            sync_device(accelerator.device)
            t_log = time.perf_counter()

    return accelerator, model, train_view, metrics, history


def rl_checkpoint_ready(rl_cfg: RLConfig) -> bool:
    return stage_checkpoint_ready(rl_cfg.checkpoint_dir, "rl", rl_cfg.fingerprint())


def ensure_rl_checkpoint(
    rl_cfg: RLConfig,
    accelerator: Accelerator | None = None,
    overwrite: bool = False,
) -> Path:
    """Train and save a Stage 3 RL checkpoint unless already cached."""
    if not overwrite and rl_checkpoint_ready(rl_cfg):
        log_message(f"Using cached RL checkpoint: {rl_cfg.checkpoint_dir}", accelerator)
        return rl_cfg.checkpoint_dir

    acc, model, train_view, metrics, history = train_rl(rl_cfg, accelerator=accelerator)
    return save_checkpoint(
        train_view,
        acc,
        model,
        losses={},
        checkpoint_dir=rl_cfg.checkpoint_dir,
        history=history,
        extra_meta={
            "stage": "rl",
            "fingerprint": rl_cfg.fingerprint(),
            "metrics": metrics,
            "rl_config": rl_cfg.to_dict(),
        },
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Stage 3: Verifiable-Reward RL (mini-GRPO) for Rhyming Couplets"
    )
    parser.add_argument("--init-from", type=Path, default=None)
    parser.add_argument("--max-iters", type=int, default=100)
    parser.add_argument("--group-size", type=int, default=8)
    parser.add_argument("--max-new-tokens", type=int, default=48)
    parser.add_argument("--temperature", type=float, default=0.9)
    parser.add_argument("--top-k", type=int, default=50)
    parser.add_argument("--lr", type=float, default=3e-5)
    parser.add_argument("--kl-coef", type=float, default=0.05)
    parser.add_argument("--log-iters", type=int, default=20)
    parser.add_argument("--eval-prompts", type=int, default=16)
    parser.add_argument("--device", choices=VALID_DEVICES, default=None)
    parser.add_argument("--data-path", type=Path, default=_DEFAULT_ROOT / "data")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    try:
        start_dir = resolve_checkpoint(
            args.init_from, args.data_path, preferred_stages=("sft", "pretrain")
        )
        rl_cfg = RLConfig(
            init_from=str(start_dir),
            data_path=args.data_path,
            max_iters=args.max_iters,
            group_size=args.group_size,
            max_new_tokens=args.max_new_tokens,
            temperature=args.temperature,
            top_k=None if args.top_k == 0 else args.top_k,
            learning_rate=args.lr,
            kl_coef=args.kl_coef,
            log_iters=args.log_iters,
            eval_prompts=args.eval_prompts,
            device=args.device,
        )
        ensure_rl_checkpoint(rl_cfg, overwrite=args.overwrite)
    except (FileNotFoundError, TypeError, ValueError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
