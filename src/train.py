from __future__ import annotations

import argparse
import math
import os
import time
from collections.abc import Callable, Iterable, Iterator
from pathlib import Path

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

from checkpoint import (
    CheckpointMeta,
    load_checkpoint,
    save_checkpoint,
    stage_checkpoint_ready,
)
from hyperparameters import (
    GPT2_VOCAB_SIZE,
    PRETRAINED_CONFIGS,
    VALID_ARCHS,
    VALID_COMPILE_MODES,
    VALID_DEVICES,
    VALID_TOKENIZERS,
    VOCAB_ALIGN,
    TrainConfig,
    eval_mode,
    is_int,
    pad_vocab_size,
    read_json_dict,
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


def build_accelerator(
    *,
    device: str,
    mixed_precision: str,
    gradient_accumulation_steps: int = 1,
    compile_model: bool = False,
    compile_mode: str = "default",
) -> Accelerator:
    """Create Accelerator from explicit runtime settings, honoring env overrides."""
    resolved_mp = (
        None if "ACCELERATE_MIXED_PRECISION" in os.environ else mixed_precision
    )
    effective_mp = os.environ.get("ACCELERATE_MIXED_PRECISION", resolved_mp)
    dynamo_plugin = None
    if "ACCELERATE_DYNAMO_BACKEND" not in os.environ and compile_model:
        dynamo_plugin = TorchDynamoPlugin(
            backend=DynamoBackend.INDUCTOR,
            mode=compile_mode if device == "cuda" else "default",
        )
    kwargs_handlers = None
    if device == "cuda":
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
        cpu=(device == "cpu"),
        mixed_precision=resolved_mp,
        gradient_accumulation_steps=gradient_accumulation_steps,
        dataloader_config=DataLoaderConfiguration(non_blocking=True),
        dynamo_plugin=dynamo_plugin,
        kwargs_handlers=kwargs_handlers,
    )


def get_lr(
    step: int,
    *,
    learning_rate: float,
    min_lr: float,
    warmup_iters: int,
    lr_decay_iters: int,
) -> float:
    """Cosine learning rate decay with linear warmup over optimizer steps."""
    if warmup_iters > 0 and step < warmup_iters:
        return learning_rate * (step + 1) / warmup_iters
    if lr_decay_iters == 0:
        return learning_rate
    if step >= lr_decay_iters or lr_decay_iters <= warmup_iters:
        return min_lr

    decay_ratio = (step - warmup_iters) / (lr_decay_iters - warmup_iters)
    coeff = 0.5 * (1.0 + math.cos(math.pi * decay_ratio))
    return min_lr + coeff * (learning_rate - min_lr)


def run_optimizer_step(
    accelerator: Accelerator,
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    next_batch: Callable[[], tuple[torch.Tensor, torch.Tensor]],
    *,
    grad_accum: int,
    grad_clip: float,
    lr: float,
) -> float:
    """Run one full optimizer step across grad_accum micro-batches and return grad norm."""
    norm_tensor: torch.Tensor | None = None
    for _ in range(grad_accum):
        x, y = next_batch()
        with accelerator.accumulate(model):
            with accelerator.autocast():
                _, loss = model(x, y, return_logits=False)
            accelerator.backward(loss)

            if accelerator.sync_gradients:
                if grad_clip > 0:
                    norm_tensor = accelerator.clip_grad_norm_(
                        model.parameters(), grad_clip
                    )
                for group in optimizer.param_groups:
                    group["lr"] = lr

            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
    return float(norm_tensor.item()) if norm_tensor is not None else 0.0


@torch.no_grad()
def evaluate_loss(
    accelerator: Accelerator,
    model: torch.nn.Module,
    batches: Iterable[tuple[torch.Tensor, torch.Tensor]],
) -> float:
    """Evaluate reduced mean cross-entropy loss across a sequence of (x, y) batches."""
    batch_losses: list[torch.Tensor] = []
    with eval_mode(model):
        for x, y in batches:
            with accelerator.autocast():
                _, loss = model(x, y, return_logits=False)
            batch_losses.append(loss.detach())
    local_mean = torch.stack(batch_losses).mean()
    return float(accelerator.reduce(local_mean, reduction="mean").item())


class EarlyStopper:
    """Track best validation loss, snapshot best CPU weights, and restore on exit."""

    def __init__(self, patience: int) -> None:
        self.patience = patience
        self.best_val = float("inf")
        self.no_improve = 0
        self.improved_last = False
        self.best_state: dict[str, torch.Tensor] | None = None
        self.best_losses: dict[str, float] | None = None

    def update(
        self,
        val_loss: float,
        losses: dict[str, float],
        accelerator: Accelerator,
        model: torch.nn.Module,
    ) -> bool:
        """Record val_loss; return True if patience is exhausted."""
        if self.patience <= 0:
            return False
        if val_loss < self.best_val:
            self.best_val = val_loss
            self.no_improve = 0
            self.improved_last = True
            self.best_losses = dict(losses)
            unwrapped = accelerator.unwrap_model(model, keep_torch_compile=False)
            self.best_state = {
                k: v.detach().cpu().clone() for k, v in unwrapped.state_dict().items()
            }
            return False
        self.improved_last = False
        self.no_improve += 1
        return self.no_improve >= self.patience

    def restore(
        self,
        accelerator: Accelerator,
        model: torch.nn.Module,
        current_losses: dict[str, float],
    ) -> dict[str, float]:
        """Restore best weights if the final step was not the best validation step."""
        if (
            self.best_state is not None
            and self.best_losses is not None
            and not self.improved_last
        ):
            accelerator.unwrap_model(model, keep_torch_compile=False).load_state_dict(
                self.best_state, strict=True
            )
            return self.best_losses
        return current_losses


def save_stage_checkpoint(
    accelerator: Accelerator,
    model: torch.nn.Module,
    checkpoint_dir: Path,
    meta: CheckpointMeta,
) -> Path:
    """Synchronize ranks and atomically save unwrapped checkpoint on rank 0."""
    unwrapped = accelerator.unwrap_model(model, keep_torch_compile=False)
    if not isinstance(unwrapped, GPT):
        raise TypeError(f"Expected GPT model, got {type(unwrapped).__name__}")
    accelerator.wait_for_everyone()
    if accelerator.is_main_process:
        save_checkpoint(checkpoint_dir, unwrapped, meta)
    accelerator.wait_for_everyone()
    return Path(checkpoint_dir)


class TokenBatcher:
    """Vectorized batch sampler keeping small splits on-device and large splits on CPU."""

    def __init__(
        self,
        tokens: torch.Tensor,
        batch_size: int,
        block_size: int,
        target_device: torch.device,
        grad_accum: int = 1,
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
        self.epoch_steps = max(
            1, n_blocks // max(1, batch_size * grad_accum * num_processes)
        )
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
    config: TrainConfig,
    accelerator: Accelerator,
    split: str,
    *,
    block_size: int,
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
        block_size=block_size,
        target_device=accelerator.device,
        grad_accum=config.gradient_accumulation_steps,
        num_processes=accelerator.num_processes,
        seed=seed,
    )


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
            model_vocab = pad_vocab_size(tok_vocab, VOCAB_ALIGN)
        elif config.tokenizer == "gpt2":
            model_vocab = pad_vocab_size(
                max(config.vocab_size, GPT2_VOCAB_SIZE), VOCAB_ALIGN
            )
        else:
            model_vocab = pad_vocab_size(config.vocab_size, VOCAB_ALIGN)
        model = GPT(GPTConfig(**config.model_kwargs(vocab_size=model_vocab)))
    else:
        if config.init_from in PRETRAINED_CONFIGS:
            model = GPT.from_pretrained(config.init_from, dropout=config.dropout)
        else:
            ckpt_dir = Path(config.init_from)
            if not ckpt_dir.is_dir():
                raise ValueError(f"Unknown init_from value {config.init_from!r}")
            ckpt_meta, model = load_checkpoint(ckpt_dir, dropout=config.dropout)
            if ckpt_meta.token_dir_name != config.token_dir.name:
                raise ValueError(
                    f"Tokenizer mismatch: checkpoint {ckpt_dir.name} uses "
                    f"{ckpt_meta.token_dir_name!r}, but config specifies {config.token_dir.name!r}"
                )
        if config.block_size < model.config.block_size:
            model.crop_block_size(config.block_size)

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
    return {
        split: evaluate_loss(accelerator, model, loader.iter_eval(config.eval_iters))
        for split, loader in loaders.items()
    }


def train(
    config: TrainConfig,
    accelerator: Accelerator | None = None,
    history: list[dict[str, float | int]] | None = None,
) -> tuple[Accelerator, torch.nn.Module, dict[str, float]]:
    """Train GPT with Hugging Face Accelerate across CPU, MPS, or single/multi-GPU."""
    accelerator = accelerator or build_accelerator(
        device=config.device,
        mixed_precision=config.mixed_precision,
        gradient_accumulation_steps=config.gradient_accumulation_steps,
        compile_model=config.compile,
        compile_mode=config.compile_mode,
    )
    if accelerator.device.type == "cuda":
        torch.set_float32_matmul_precision("high")
    if config.seed is not None:
        set_seed(config.seed)

    model, optimizer = initialize_model(config)
    effective_block = model.config.block_size
    train_source = _build_batcher(
        config, accelerator, "train", block_size=effective_block
    )
    val_source = _build_batcher(config, accelerator, "val", block_size=effective_block)
    accelerator.print(
        f"\nTraining on {accelerator.device} "
        f"(arch={model.config.arch}, mixed_precision={accelerator.mixed_precision}, "
        f"params={model.get_num_params() / 1e6:.2f}M)"
    )
    model, optimizer = accelerator.prepare(model, optimizer)
    accelerator.print(
        f"\t1 epoch = {train_source.epoch_steps} optimizer steps; running {config.max_iters} steps."
    )

    losses: dict[str, float] = {}
    stopper = EarlyStopper(config.early_stopping_patience)

    model.train()
    sync_device(accelerator.device)
    t_log = time.perf_counter()
    last_log_iter = 0

    for iter_num in range(config.max_iters):
        lr = get_lr(
            iter_num,
            learning_rate=config.learning_rate,
            min_lr=config.min_lr,
            warmup_iters=config.warmup_iters,
            lr_decay_iters=config.lr_decay_iters,
        )
        norm = run_optimizer_step(
            accelerator,
            model,
            optimizer,
            train_source.next_batch,
            grad_accum=config.gradient_accumulation_steps,
            grad_clip=config.grad_clip,
            lr=lr,
        )

        if iter_num % config.log_iters == 0 or iter_num == config.max_iters - 1:
            sync_device(accelerator.device)
            dt = max(time.perf_counter() - t_log, 1e-9)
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
                    * config.gradient_accumulation_steps
                    * effective_block
                    * accelerator.num_processes
                    / dt
                )
                timing = f", {ms_per_iter:.1f} ms/step, {tok_per_s:,.0f} tok/s"
            accelerator.print(
                f"\tStep {iter_num}: train loss {losses['train']:.4f}, "
                f"val loss {losses['val']:.4f}{bpb_msg}, norm {norm:.4f}{timing}"
            )
            if history is not None and accelerator.is_main_process:
                entry: dict[str, float | int] = {
                    "step": iter_num,
                    "train_loss": losses["train"],
                    "val_loss": losses["val"],
                    "lr": lr,
                    "grad_norm": norm,
                }
                if val_bpb is not None:
                    entry["val_bpb"] = val_bpb
                if tok_per_s is not None:
                    entry["tok_per_s"] = round(tok_per_s, 1)
                history.append(entry)

            if stopper.update(losses["val"], losses, accelerator, model):
                accelerator.print(
                    f"\tEarly stopping at step {iter_num} "
                    f"(best val loss {stopper.best_val:.4f})."
                )
                break

            sync_device(accelerator.device)
            t_log = time.perf_counter()
            last_log_iter = iter_num

    losses = stopper.restore(accelerator, model, losses)
    return accelerator, model, losses


def checkpoint_ready(
    config: TrainConfig,
    checkpoint_dir: Path | None = None,
) -> bool:
    """Return True when valid weights and matching pretrain config.json exist."""
    target_dir = (
        Path(checkpoint_dir) if checkpoint_dir is not None else config.checkpoint_dir
    )
    return stage_checkpoint_ready(target_dir, "pretrain", config.fingerprint())


def build_pretrain_meta(
    config: TrainConfig,
    model: GPT,
    losses: dict[str, float] | None = None,
    history: list[dict[str, float | int]] | None = None,
) -> CheckpointMeta:
    """Construct canonical CheckpointMeta for a Stage 1 pretrain run."""
    return CheckpointMeta(
        stage="pretrain",
        fingerprint=config.fingerprint(),
        init_from=config.init_from,
        tokenizer=config.tokenizer,
        token_vocab_size=config.vocab_size if config.tokenizer == "bpe" else None,
        corpus_id=config.corpus_id,
        model=model.config,
        num_params=model.get_num_params(),
        config=config.to_dict(),
        losses=losses or {},
        history=history or [],
    )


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
    unwrapped = acc.unwrap_model(model, keep_torch_compile=False)
    if not isinstance(unwrapped, GPT):
        raise TypeError(f"Expected GPT model, got {type(unwrapped).__name__}")
    meta = build_pretrain_meta(config, unwrapped, losses=losses, history=history)
    return save_stage_checkpoint(acc, model, config.checkpoint_dir, meta)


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
    parser.add_argument(
        "--grad-accum", dest="gradient_accumulation_steps", type=int, default=None
    )
    parser.add_argument("--block-size", type=int, default=None)
    parser.add_argument("--lr", dest="learning_rate", type=float, default=None)
    parser.add_argument("--max-iters", type=int, default=None)
    parser.add_argument("--log-iters", type=int, default=None)
    parser.add_argument("--eval-iters", type=int, default=None)
    parser.add_argument("--compile-mode", choices=VALID_COMPILE_MODES, default=None)
    parser.add_argument("--no-compile", action="store_true")
    parser.add_argument(
        "--early-stopping", dest="early_stopping_patience", type=int, default=None
    )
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

    overrides = {
        k: v
        for k, v in vars(args).items()
        if v is not None and k not in {"device", "no_compile", "overwrite"}
    }
    if args.no_compile:
        overrides["compile"] = False

    try:
        config = TrainConfig.auto(device=args.device, **overrides)
        accelerator = build_accelerator(
            device=config.device,
            mixed_precision=config.mixed_precision,
            gradient_accumulation_steps=config.gradient_accumulation_steps,
            compile_model=config.compile,
            compile_mode=config.compile_mode,
        )

        if accelerator.is_main_process:
            prepare_tokens(config, overwrite=args.overwrite)
        accelerator.wait_for_everyone()

        ensure_checkpoint(config, accelerator=accelerator, overwrite=args.overwrite)
    except (FileNotFoundError, TypeError, ValueError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
