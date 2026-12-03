from __future__ import annotations

import argparse
import math
import os
import time
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import torch
from accelerate import Accelerator
from accelerate.utils import (
    DataLoaderConfiguration,
    DDPCommunicationHookType,
    DistributedDataParallelKwargs,
    DynamoBackend,
    TorchDynamoPlugin,
    set_seed,
)
from safetensors import safe_open
from safetensors.torch import load_model, save_model

from hyperparameters import (
    GPT2_VOCAB_SIZE,
    PRETRAINED_CONFIGS,
    VALID_ARCHS,
    VALID_COMPILE_MODES,
    VALID_DEVICES,
    VALID_TOKENIZERS,
    VOCAB_ALIGN,
    TrainConfig,
    as_float,
    atomic_path,
    eval_mode,
    infer_arch_from_weights,
    is_int,
    pad_vocab_size,
    read_json,
    read_json_dict,
    read_safetensors_keys,
    write_json_atomic,
)
from model import GPT, GPTConfig
from tokenizer import compute_bpb, prepare_tokens

_MAX_DEVICE_TOKENS_BYTES = 256 * 1024 * 1024


def sync_device(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize()
    elif device.type == "mps" and hasattr(torch, "mps"):
        torch.mps.synchronize()


def log_message(msg: str, accelerator: Accelerator | None = None) -> None:
    if accelerator is not None:
        accelerator.print(msg)
    else:
        print(msg)


def build_accelerator(config: TrainConfig) -> Accelerator:
    """Create Accelerator, honoring accelerate-launch environment overrides."""
    mixed_precision = (
        None if "ACCELERATE_MIXED_PRECISION" in os.environ else config.mixed_precision
    )
    effective_mp = os.environ.get("ACCELERATE_MIXED_PRECISION", mixed_precision)
    dynamo_plugin = None
    if "ACCELERATE_DYNAMO_BACKEND" not in os.environ and config.compile:
        dynamo_plugin = TorchDynamoPlugin(
            backend=DynamoBackend.INDUCTOR,
            mode=config.compile_mode if config.device == "cuda" else "default",
        )
    kwargs_handlers = None
    if config.device == "cuda":
        comm_wrapper = (
            DDPCommunicationHookType.BF16
            if effective_mp == "bf16"
            else DDPCommunicationHookType.NO
        )
        kwargs_handlers = [
            DistributedDataParallelKwargs(
                gradient_as_bucket_view=True,
                comm_wrapper=comm_wrapper,
            )
        ]
    return Accelerator(
        cpu=(config.device == "cpu"),
        mixed_precision=mixed_precision,
        gradient_accumulation_steps=config.gradient_accumulation_steps,
        dataloader_config=DataLoaderConfiguration(non_blocking=True),
        dynamo_plugin=dynamo_plugin,
        kwargs_handlers=kwargs_handlers,
    )


class TokenBatcher:
    """Vectorized batch sampler keeping small splits on-device and large splits on CPU."""

    def __init__(
        self,
        tokens: torch.Tensor,
        batch_size: int,
        block_size: int,
        target_device: torch.device,
        num_processes: int = 1,
        seed: int | None = None,
    ) -> None:
        if len(tokens) <= block_size:
            raise ValueError(
                f"Split length ({len(tokens)}) is too short for block_size={block_size}"
            )
        self.on_device = tokens.nbytes <= _MAX_DEVICE_TOKENS_BYTES
        self.tokens = (
            tokens.to(device=target_device, dtype=torch.long)
            if self.on_device
            else tokens
        )
        self.target_device = target_device
        self.batch_size = batch_size
        self.block_size = block_size
        self.max_start = len(tokens) - block_size
        self.offsets = torch.arange(
            block_size, dtype=torch.long, device=self.tokens.device
        )
        n_blocks = (len(tokens) - 1) // block_size
        self.epoch_batches = max(1, n_blocks // max(1, batch_size * num_processes))
        self.seed = seed
        self._train_gen = (
            torch.Generator(device=self.tokens.device).manual_seed(seed)
            if seed is not None
            else None
        )

    def _sample_batch(
        self, generator: torch.Generator | None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        starts = torch.randint(
            0,
            self.max_start,
            (self.batch_size,),
            device=self.tokens.device,
            generator=generator,
        )
        idx = starts[:, None] + self.offsets[None, :]
        x = self.tokens[idx]
        y = self.tokens[idx + 1]
        if not self.on_device:
            non_blocking = self.target_device.type == "cuda"
            x = x.to(
                device=self.target_device, dtype=torch.long, non_blocking=non_blocking
            )
            y = y.to(
                device=self.target_device, dtype=torch.long, non_blocking=non_blocking
            )
        return x, y

    def next_batch(self) -> tuple[torch.Tensor, torch.Tensor]:
        return self._sample_batch(self._train_gen)

    def iter_eval(
        self, num_batches: int
    ) -> Iterator[tuple[torch.Tensor, torch.Tensor]]:
        eval_gen = (
            torch.Generator(device=self.tokens.device).manual_seed(self.seed)
            if self.seed is not None
            else None
        )
        for _ in range(num_batches):
            yield self._sample_batch(eval_gen)


def _build_batcher(
    config: TrainConfig, accelerator: Accelerator, split: str
) -> TokenBatcher:
    file_path = config.train_path if split == "train" else config.val_path
    with safe_open(file_path, framework="pt", device="cpu") as f:
        data = f.get_tensor(split)
    if data.ndim != 1:
        raise ValueError(
            f"Expected 1D token tensor in {file_path}, got shape {tuple(data.shape)}"
        )
    seed = (
        None
        if config.seed is None
        else config.seed
        + accelerator.process_index * 1000
        + (0 if split == "train" else 1)
    )
    return TokenBatcher(
        data,
        batch_size=config.batch_size,
        block_size=config.block_size,
        target_device=accelerator.device,
        num_processes=accelerator.num_processes,
        seed=seed,
    )


def get_lr(config: TrainConfig, step: int) -> float:
    """Cosine learning rate decay with linear warmup."""
    if config.warmup_iters > 0 and step < config.warmup_iters:
        return config.learning_rate * (step + 1) / (config.warmup_iters + 1)
    if config.lr_decay_iters == 0:
        return config.learning_rate
    if step >= config.lr_decay_iters or config.lr_decay_iters <= config.warmup_iters:
        return config.min_lr

    decay_ratio = (step - config.warmup_iters) / (
        config.lr_decay_iters - config.warmup_iters
    )
    coeff = 0.5 * (1.0 + math.cos(math.pi * decay_ratio))
    return config.min_lr + coeff * (config.learning_rate - config.min_lr)


def load_checkpoint(
    checkpoint_dir: Path,
    device: str | torch.device = "cpu",
    dropout: float | None = None,
) -> tuple[TrainConfig, GPT]:
    """Load TrainConfig and GPT weights from a safetensors checkpoint directory."""
    checkpoint_dir = Path(checkpoint_dir)
    config_file = checkpoint_dir / "config.json"
    weights_file = checkpoint_dir / "model.safetensors"
    if not config_file.is_file() or not weights_file.is_file():
        raise FileNotFoundError(f"Incomplete checkpoint in {checkpoint_dir}")

    saved = read_json_dict(config_file)
    arch = infer_arch_from_weights(weights_file)
    if arch is None:
        raise ValueError(f"Invalid safetensors weights in {checkpoint_dir}")
    saved["arch"] = arch
    trusted_data_path = (
        checkpoint_dir.parent.parent
        if checkpoint_dir.parent.name == "checkpoints"
        else None
    )

    cfg = TrainConfig.from_dict(saved, data_path=trusted_data_path)
    if dropout is not None:
        cfg.dropout = dropout
    model = GPT(GPTConfig(**cfg.model_kwargs()))
    missing, unexpected = load_model(model, str(weights_file), device="cpu")
    if missing or unexpected:
        raise ValueError(
            f"Checkpoint mismatch in {checkpoint_dir}: missing={missing}, unexpected={unexpected}"
        )
    model.to(device)
    return cfg, model


def _sync_config_from_model(config: TrainConfig, model: GPT) -> None:
    for field_name in (
        "block_size",
        "vocab_size",
        "n_layer",
        "n_head",
        "n_embd",
        "bias",
        "arch",
    ):
        setattr(config, field_name, getattr(model.config, field_name))


def initialize_model(config: TrainConfig) -> tuple[GPT, torch.optim.Optimizer]:
    """Initialize GPT (from scratch, HF GPT-2, or local checkpoint) and AdamW optimizer."""
    if config.init_from == "scratch":
        if config.tokenizer in {"bpe", "char"} and config.meta_path.exists():
            meta = read_json_dict(config.meta_path)
            tok_vocab = meta.get("vocab_size")
            if not is_int(tok_vocab) or tok_vocab < 1:
                raise ValueError(
                    f"Invalid vocab_size in {config.meta_path}: {tok_vocab!r}"
                )
            config.vocab_size = pad_vocab_size(tok_vocab, VOCAB_ALIGN)
        elif config.tokenizer == "gpt2":
            config.vocab_size = pad_vocab_size(
                max(config.vocab_size, GPT2_VOCAB_SIZE), VOCAB_ALIGN
            )
        else:
            config.vocab_size = pad_vocab_size(config.vocab_size, VOCAB_ALIGN)
        model = GPT(GPTConfig(**config.model_kwargs()))
    else:
        if config.init_from in PRETRAINED_CONFIGS:
            model = GPT.from_pretrained(config.init_from, dropout=config.dropout)
        else:
            ckpt_dir = Path(config.init_from)
            if not ckpt_dir.is_dir():
                raise ValueError(f"Unknown init_from value {config.init_from!r}")
            _, model = load_checkpoint(ckpt_dir, dropout=config.dropout)
        if config.block_size < model.config.block_size:
            model.crop_block_size(config.block_size)
        _sync_config_from_model(config, model)

    optimizer = model.configure_optimizers(
        config.weight_decay, config.learning_rate, (config.beta1, config.beta2)
    )
    return model, optimizer


@torch.no_grad()
def estimate_loss(
    config: TrainConfig,
    accelerator: Accelerator,
    model: torch.nn.Module,
    loaders: dict[str, TokenBatcher],
) -> dict[str, float]:
    """Evaluate mean cross-entropy loss across train and val batchers."""
    out: dict[str, float] = {}
    with eval_mode(model):
        for split, loader in loaders.items():
            batch_losses: list[torch.Tensor] = []
            for x, y in loader.iter_eval(config.eval_iters):
                with accelerator.autocast():
                    _, loss = model(x, y, return_logits=False)
                batch_losses.append(loss.detach())
            local_mean = torch.stack(batch_losses).mean()
            out[split] = float(accelerator.reduce(local_mean, reduction="mean").item())
    return out


def train(
    config: TrainConfig,
    accelerator: Accelerator | None = None,
    history: list[dict[str, float | int]] | None = None,
) -> tuple[Accelerator, torch.nn.Module, dict[str, float]]:
    """Train GPT with Hugging Face Accelerate across CPU, MPS, or single/multi-GPU."""
    accelerator = accelerator or build_accelerator(config)
    if accelerator.device.type == "cuda":
        torch.set_float32_matmul_precision("high")
    if config.seed is not None:
        set_seed(config.seed)

    train_source = _build_batcher(config, accelerator, "train")
    val_source = _build_batcher(config, accelerator, "val")

    model, optimizer = initialize_model(config)
    accelerator.print(
        f"\nTraining on {accelerator.device} "
        f"(arch={model.config.arch}, mixed_precision={accelerator.mixed_precision}, "
        f"params={model.get_num_params() / 1e6:.2f}M)"
    )
    model, optimizer = accelerator.prepare(model, optimizer)
    accelerator.print(
        f"\t1 epoch = {train_source.epoch_batches} batches; running {config.max_iters} iterations."
    )

    losses: dict[str, float] = {}
    norm_tensor: torch.Tensor | None = None
    best_val = float("inf")
    no_improve = 0
    best_state: dict[str, torch.Tensor] | None = None
    best_losses: dict[str, float] | None = None
    improved_last = False

    model.train()
    sync_device(accelerator.device)
    t_log = time.perf_counter()
    last_log_iter = 0

    for iter_num in range(config.max_iters):
        x, y = train_source.next_batch()
        with accelerator.accumulate(model):
            with accelerator.autocast():
                _, loss = model(x, y, return_logits=False)
            accelerator.backward(loss)

            if accelerator.sync_gradients:
                if config.grad_clip > 0:
                    norm_tensor = accelerator.clip_grad_norm_(
                        model.parameters(), config.grad_clip
                    )
                lr = get_lr(config, iter_num)
                for param_group in optimizer.param_groups:
                    param_group["lr"] = lr

            optimizer.step()
            optimizer.zero_grad(set_to_none=True)

        if iter_num % config.log_iters == 0 or iter_num == config.max_iters - 1:
            sync_device(accelerator.device)
            dt = max(time.perf_counter() - t_log, 1e-9)
            norm = float(norm_tensor.item()) if norm_tensor is not None else 0.0
            losses = estimate_loss(
                config,
                accelerator,
                model,
                {"train": train_source, "val": val_source},
            )
            val_bpb = compute_bpb(losses["val"], config.meta_path)
            if val_bpb is not None:
                losses["val_bpb"] = val_bpb
            bpb_msg = f", val bpb {val_bpb:.3f}" if val_bpb is not None else ""
            timing = ""
            tok_per_s: float | None = None
            if iter_num > 0:
                steps = iter_num - last_log_iter
                ms_per_iter = dt / steps * 1000.0
                tok_per_s = (
                    steps
                    * config.batch_size
                    * config.block_size
                    * accelerator.num_processes
                    / dt
                )
                timing = f", {ms_per_iter:.1f} ms/iter, {tok_per_s:,.0f} tok/s"
            accelerator.print(
                f"\tStep {iter_num}: train loss {losses['train']:.4f}, "
                f"val loss {losses['val']:.4f}{bpb_msg}, norm {norm:.4f}{timing}"
            )
            if history is not None and accelerator.is_main_process:
                entry: dict[str, float | int] = {
                    "step": iter_num,
                    "train_loss": losses["train"],
                    "val_loss": losses["val"],
                    "lr": get_lr(config, iter_num),
                    "grad_norm": norm,
                }
                if val_bpb is not None:
                    entry["val_bpb"] = val_bpb
                if tok_per_s is not None:
                    entry["tok_per_s"] = round(tok_per_s, 1)
                history.append(entry)

            if config.early_stopping_patience > 0:
                val_loss = losses["val"]
                if val_loss < best_val:
                    best_val = val_loss
                    no_improve = 0
                    improved_last = True
                    best_losses = dict(losses)
                    unwrapped = accelerator.unwrap_model(
                        model, keep_torch_compile=False
                    )
                    best_state = {
                        k: v.detach().cpu().clone()
                        for k, v in unwrapped.state_dict().items()
                    }
                else:
                    improved_last = False
                    no_improve += 1
                    if no_improve >= config.early_stopping_patience:
                        accelerator.print(
                            f"\tEarly stopping at step {iter_num} "
                            f"(best val loss {best_val:.4f})."
                        )
                        break

            sync_device(accelerator.device)
            t_log = time.perf_counter()
            last_log_iter = iter_num

    if best_state is not None and best_losses is not None and not improved_last:
        accelerator.unwrap_model(model, keep_torch_compile=False).load_state_dict(
            best_state, strict=True
        )
        losses = best_losses

    return accelerator, model, losses


def save_checkpoint(
    config: TrainConfig,
    accelerator: Accelerator,
    model: torch.nn.Module,
    losses: dict[str, float] | None = None,
    checkpoint_dir: Path | None = None,
    history: list[dict[str, float | int]] | None = None,
    extra_meta: dict[str, Any] | None = None,
) -> Path:
    """Save unwrapped safetensors weights and JSON config atomically on rank 0."""
    target_dir = (
        Path(checkpoint_dir) if checkpoint_dir is not None else config.checkpoint_dir
    )
    unwrapped = accelerator.unwrap_model(model, keep_torch_compile=False)
    accelerator.wait_for_everyone()
    if accelerator.is_main_process:
        with atomic_path(target_dir / "model.safetensors") as tmp:
            save_model(unwrapped, str(tmp))
        num_params = (
            unwrapped.get_num_params()
            if isinstance(unwrapped, GPT)
            else sum(p.numel() for p in unwrapped.parameters())
        )
        meta: dict[str, Any] = {
            **config.to_dict(),
            "fingerprint": config.fingerprint(),
            "num_params": num_params,
            "losses": losses or {},
        }
        if history:
            meta["history"] = history
        if extra_meta:
            meta.update(extra_meta)
        write_json_atomic(target_dir / "config.json", meta)
    accelerator.wait_for_everyone()
    return target_dir


def stage_checkpoint_ready(checkpoint_dir: Path, stage: str, fingerprint: str) -> bool:
    """Return True when valid weights, stage, and matching fingerprint exist."""
    keys = read_safetensors_keys(checkpoint_dir / "model.safetensors")
    saved = read_json(checkpoint_dir / "config.json")
    return bool(
        keys
        and saved is not None
        and saved.get("stage", "pretrain") == stage
        and saved.get("fingerprint") == fingerprint
    )


def checkpoint_ready(
    config: TrainConfig,
    checkpoint_dir: Path | None = None,
) -> bool:
    """Return True when valid weights and matching config.json exist."""
    target_dir = (
        Path(checkpoint_dir) if checkpoint_dir is not None else config.checkpoint_dir
    )
    return stage_checkpoint_ready(target_dir, "pretrain", config.fingerprint())


def ensure_checkpoint(
    config: TrainConfig,
    accelerator: Accelerator | None = None,
    overwrite: bool = False,
) -> Path:
    """Train and save a checkpoint unless a matching cached checkpoint already exists."""
    if not overwrite and checkpoint_ready(config):
        log_message(f"Using cached checkpoint: {config.checkpoint_dir}", accelerator)
        return config.checkpoint_dir

    history: list[dict[str, float | int]] = []
    acc, model, losses = train(config, accelerator=accelerator, history=history)
    return save_checkpoint(config, acc, model, losses, history=history)


def _leaderboard_sort_key(row: dict[str, Any]) -> tuple[Any, ...]:
    stage = row.get("stage", "pretrain")
    if stage == "rl":
        reward = row.get("reward")
        return (
            2,
            0 if reward is not None else 1,
            -(reward if reward is not None else -float("inf")),
            row["name"],
        )
    if stage == "sft":
        val_loss = row.get("val_loss")
        return (
            1,
            0 if val_loss is not None else 1,
            val_loss if val_loss is not None else float("inf"),
            row["name"],
        )
    val_bpb = row.get("val_bpb")
    val_loss = row.get("val_loss")
    return (
        0,
        0 if val_bpb is not None else 1,
        val_bpb if val_bpb is not None else float("inf"),
        0 if val_loss is not None else 1,
        val_loss if val_loss is not None else float("inf"),
        row["name"],
    )


def list_checkpoints(data_path: Path) -> list[dict[str, Any]]:
    """Scan data_path/checkpoints for valid runs and return sorted leaderboard entries."""
    checkpoints_dir = Path(data_path) / "checkpoints"
    if not checkpoints_dir.is_dir():
        return []

    entries: list[dict[str, Any]] = []
    for ckpt_dir in sorted(checkpoints_dir.iterdir()):
        if not ckpt_dir.is_dir():
            continue
        weights_file = ckpt_dir / "model.safetensors"
        saved = read_json(ckpt_dir / "config.json")
        arch = infer_arch_from_weights(weights_file)
        if saved is None or arch is None:
            continue
        try:
            cfg = TrainConfig.from_dict(
                {**saved, "arch": arch}, data_path=Path(data_path)
            )
        except TypeError, ValueError:
            continue

        raw_stage = saved.get("stage", "pretrain")
        stage = raw_stage if isinstance(raw_stage, str) and raw_stage else "pretrain"
        losses = saved.get("losses")
        loss_map = losses if isinstance(losses, dict) else {}
        train_loss = as_float(loss_map.get("train"))
        val_loss = as_float(loss_map.get("val"))
        val_bpb = as_float(loss_map.get("val_bpb"))
        if stage == "pretrain" and val_bpb is None and val_loss is not None:
            val_bpb = compute_bpb(val_loss, cfg.meta_path)

        metrics = saved.get("metrics")
        metric_map = metrics if isinstance(metrics, dict) else {}

        num_params = saved.get("num_params")
        resolved_params = num_params if is_int(num_params) else None
        history = saved.get("history")

        entries.append(
            {
                "name": ckpt_dir.name,
                "path": ckpt_dir,
                "stage": stage,
                "corpus": cfg.corpus_id or "tiny-shakespeare",
                "arch": cfg.arch,
                "init_from": str(saved.get("init_from", cfg.init_from)),
                "tokenizer": (
                    f"bpe-{cfg.bpe_vocab_size}"
                    if cfg.tokenizer == "bpe"
                    else cfg.tokenizer
                ),
                "params": resolved_params,
                "params_m": (resolved_params / 1e6)
                if resolved_params is not None
                else None,
                "block_size": cfg.block_size,
                "max_iters": cfg.max_iters,
                "train_loss": train_loss,
                "val_loss": val_loss,
                "val_bpb": val_bpb,
                "reward": as_float(metric_map.get("reward")),
                "clean_stop_rate": as_float(metric_map.get("clean_stop_rate")),
                "no_leak_rate": as_float(metric_map.get("no_leak_rate")),
                "two_line_rate": as_float(metric_map.get("two_line_rate")),
                "rhyme_rate": as_float(metric_map.get("rhyme_rate")),
                "has_history": isinstance(history, list) and len(history) > 0,
            }
        )

    entries.sort(key=_leaderboard_sort_key)
    return entries


def resolve_checkpoint(
    ckpt_arg: Path | None,
    data_path: Path,
    *,
    preferred_stages: tuple[str, ...] = (),
) -> Path:
    """Resolve an explicit checkpoint path/name or pick the top local checkpoint."""
    if ckpt_arg is not None:
        if ckpt_arg.is_dir():
            return ckpt_arg
        checkpoints_dir = (data_path / "checkpoints").resolve()
        if (
            not ckpt_arg.is_absolute()
            and len(ckpt_arg.parts) == 1
            and ckpt_arg.name not in {".", ".."}
        ):
            named = (checkpoints_dir / ckpt_arg).resolve()
            if named.is_relative_to(checkpoints_dir) and named.is_dir():
                return named
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_arg}")

    runs = list_checkpoints(data_path)
    for stage in preferred_stages:
        matching = [r for r in runs if r["stage"] == stage]
        if matching:
            chosen = matching[0]["path"]
            print(f"Using {stage} checkpoint: {chosen}")
            return chosen
    if runs:
        chosen = runs[0]["path"]
        print(f"Using checkpoint: {chosen}")
        return chosen
    raise FileNotFoundError(
        f"No checkpoints found in {data_path / 'checkpoints'}; run `uv run python src/train.py` first."
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Train Chat Shakespeare with Accelerate"
    )
    parser.add_argument("--device", choices=VALID_DEVICES, default=None)
    parser.add_argument("--arch", choices=VALID_ARCHS, default=None)
    parser.add_argument("--init-from", default="scratch")
    parser.add_argument("--tokenizer", choices=VALID_TOKENIZERS, default=None)
    parser.add_argument("--vocab-size", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--grad-accum", type=int, default=None)
    parser.add_argument("--block-size", type=int, default=None)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--max-iters", type=int, default=None)
    parser.add_argument("--log-iters", type=int, default=None)
    parser.add_argument("--eval-iters", type=int, default=None)
    parser.add_argument("--compile-mode", choices=VALID_COMPILE_MODES, default=None)
    parser.add_argument("--no-compile", action="store_true")
    parser.add_argument("--early-stopping", type=int, default=None)
    parser.add_argument("--text-file", type=Path, default=None)
    parser.add_argument("--data-path", type=Path, default=None)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    if args.text_file is not None and not args.text_file.is_file():
        parser.error(f"Text file not found: {args.text_file}")
    if (
        args.init_from != "scratch"
        and args.init_from not in PRETRAINED_CONFIGS
        and not Path(args.init_from).is_dir()
    ):
        parser.error(f"Unknown --init-from checkpoint path: {args.init_from!r}")

    arg_map = {
        "arch": "arch",
        "tokenizer": "tokenizer",
        "vocab_size": "vocab_size",
        "batch_size": "batch_size",
        "grad_accum": "gradient_accumulation_steps",
        "block_size": "block_size",
        "lr": "learning_rate",
        "max_iters": "max_iters",
        "log_iters": "log_iters",
        "eval_iters": "eval_iters",
        "compile_mode": "compile_mode",
        "early_stopping": "early_stopping_patience",
        "text_file": "text_file",
        "data_path": "data_path",
    }
    overrides: dict[str, object] = {"init_from": args.init_from}
    for arg_name, field_name in arg_map.items():
        val = getattr(args, arg_name)
        if val is not None:
            overrides[field_name] = val
    if args.no_compile:
        overrides["compile"] = False

    try:
        config = TrainConfig.auto(device=args.device, **overrides)
        accelerator = build_accelerator(config)

        if accelerator.is_main_process:
            prepare_tokens(config, overwrite=args.overwrite)
        accelerator.wait_for_everyone()

        ensure_checkpoint(config, accelerator=accelerator, overwrite=args.overwrite)
    except (FileNotFoundError, TypeError, ValueError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
