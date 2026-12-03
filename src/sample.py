from __future__ import annotations

import argparse
from collections.abc import Callable, Iterator
from contextlib import nullcontext
from dataclasses import dataclass, replace
from pathlib import Path

import torch

from hyperparameters import (
    _DEFAULT_ROOT,
    GPT2_VOCAB_SIZE,
    VALID_DEVICES,
    TrainConfig,
    is_int,
)
from model import GPT
from tokenizer import get_eot_token_id, load_tokenizer
from train import list_checkpoints, load_checkpoint

_AMP_DTYPES = {"bf16": torch.bfloat16, "fp16": torch.float16}


@dataclass
class SampleConfig:
    start: str = "\n"
    num_samples: int = 1
    max_new_tokens: int = 500
    temperature: float = 0.95
    top_k: int | None = 200
    top_p: float | None = None
    seed: int | None = None
    stop_on_eot: bool = False
    stream: bool = False

    def __post_init__(self) -> None:
        if not is_int(self.num_samples) or self.num_samples < 0:
            raise ValueError(f"num_samples must be >= 0, got {self.num_samples!r}")
        if not is_int(self.max_new_tokens) or self.max_new_tokens < 0:
            raise ValueError(
                f"max_new_tokens must be >= 0, got {self.max_new_tokens!r}"
            )
        if isinstance(self.temperature, bool) or self.temperature < 0:
            raise ValueError(f"temperature must be >= 0, got {self.temperature}")
        if self.top_k is not None and (not is_int(self.top_k) or self.top_k < 1):
            raise ValueError(f"top_k must be None or >= 1, got {self.top_k!r}")
        if self.top_p is not None and (
            isinstance(self.top_p, bool) or not 0.0 < float(self.top_p) <= 1.0
        ):
            raise ValueError(f"top_p must be None or in (0, 1], got {self.top_p!r}")
        if self.seed is not None and not is_int(self.seed):
            raise ValueError(f"seed must be None or an integer, got {self.seed!r}")


def _resolve_sampling_context(
    config: TrainConfig,
    model: GPT | None,
    checkpoint_dir: Path | None,
) -> tuple[
    torch.device,
    GPT,
    int,
    Callable[[str], list[int]],
    Callable[[list[int]], str],
    int | None,
]:
    device = torch.device(config.device)
    model_passed = model is not None
    if model is None:
        target_ckpt = (
            Path(checkpoint_dir)
            if checkpoint_dir is not None
            else config.checkpoint_dir
        )
        ckpt_cfg, loaded = load_checkpoint(target_ckpt, device=device)
    else:
        ckpt_cfg = config
        loaded = model.to(device)

    if ckpt_cfg.tokenizer == "gpt2" or (
        model_passed and loaded.config.vocab_size >= GPT2_VOCAB_SIZE
    ):
        meta_path = None
    elif ckpt_cfg.meta_path.is_file():
        meta_path = ckpt_cfg.meta_path
    else:
        rel = ckpt_cfg.meta_path.relative_to(ckpt_cfg.data_path)
        fallback = config.data_path / rel
        meta_path = fallback if fallback.is_file() else config.meta_path

    tok_vocab_size, encode, decode = load_tokenizer(meta_path)
    eot_id = get_eot_token_id(meta_path)
    return device, loaded, tok_vocab_size, encode, decode, eot_id


def _autocast_ctx(config: TrainConfig, device: torch.device):
    amp_dtype = _AMP_DTYPES.get(config.mixed_precision)
    return (
        torch.autocast(device_type=device.type, dtype=amp_dtype)
        if amp_dtype is not None and device.type in {"cuda", "mps"}
        else nullcontext()
    )


def sample_stream(
    config: TrainConfig,
    sample_config: SampleConfig,
    model: GPT | None = None,
    checkpoint_dir: Path | None = None,
) -> Iterator[str]:
    """Stream newly generated UTF-8 text chunks for a single sequence."""
    if sample_config.num_samples != 1:
        raise ValueError(
            f"sample_stream requires num_samples=1, got {sample_config.num_samples}"
        )

    device, loaded, tok_vocab_size, encode, decode, eot_id = _resolve_sampling_context(
        config, model, checkpoint_dir
    )
    start_ids = encode(sample_config.start)
    if not start_ids:
        raise ValueError("Prompt encoded to zero tokens")
    if sample_config.max_new_tokens == 0:
        return

    x = torch.tensor(start_ids, dtype=torch.long, device=device).unsqueeze(0)
    stop_token_id = eot_id if sample_config.stop_on_eot else None

    was_training = loaded.training
    loaded.eval()
    pending_ids: list[int] = []
    try:
        with torch.no_grad(), _autocast_ctx(config, device):
            for tok in loaded.generate_stream(
                x,
                sample_config.max_new_tokens,
                temperature=sample_config.temperature,
                top_k=sample_config.top_k,
                top_p=sample_config.top_p,
                valid_vocab_size=tok_vocab_size,
                stop_token_id=stop_token_id,
                seed=sample_config.seed,
            ):
                pending_ids.append(int(tok.item()))
                piece = decode(pending_ids)
                if piece.endswith("\ufffd") and len(pending_ids) < 4:
                    continue
                pending_ids.clear()
                if piece:
                    yield piece
        if pending_ids:
            tail = decode(pending_ids)
            if tail:
                yield tail
    finally:
        if was_training:
            loaded.train()


def sample(
    config: TrainConfig,
    sample_config: SampleConfig,
    model: GPT | None = None,
    checkpoint_dir: Path | None = None,
) -> list[str]:
    """Generate text samples from a saved checkpoint or pre-loaded GPT model."""
    if sample_config.num_samples == 0:
        return []

    if sample_config.stream and sample_config.num_samples == 1:
        print(sample_config.start, end="", flush=True)
        chunks: list[str] = []
        for chunk in sample_stream(
            config, sample_config, model=model, checkpoint_dir=checkpoint_dir
        ):
            print(chunk, end="", flush=True)
            chunks.append(chunk)
        print("\n---------------")
        return [sample_config.start + "".join(chunks)]

    device, loaded, tok_vocab_size, encode, decode, eot_id = _resolve_sampling_context(
        config, model, checkpoint_dir
    )
    start_ids = encode(sample_config.start)
    if not start_ids:
        raise ValueError("Prompt encoded to zero tokens")
    x = torch.tensor(start_ids, dtype=torch.long, device=device).unsqueeze(0)
    if sample_config.num_samples > 1:
        x = x.expand(sample_config.num_samples, -1)

    stop_token_id = eot_id if sample_config.stop_on_eot else None
    prompt_len = len(start_ids)
    outputs: list[str] = []
    was_training = loaded.training
    loaded.eval()
    try:
        with torch.no_grad(), _autocast_ctx(config, device):
            y = loaded.generate(
                x,
                sample_config.max_new_tokens,
                temperature=sample_config.temperature,
                top_k=sample_config.top_k,
                top_p=sample_config.top_p,
                valid_vocab_size=tok_vocab_size,
                stop_token_id=stop_token_id,
                seed=sample_config.seed,
            )
            for row in y.tolist():
                if stop_token_id is not None:
                    gen_ids = row[prompt_len:]
                    if stop_token_id in gen_ids:
                        gen_ids = gen_ids[: gen_ids.index(stop_token_id)]
                    row = row[:prompt_len] + gen_ids
                text = decode(row)
                outputs.append(text)
                print(text)
                print("---------------")
    finally:
        if was_training:
            loaded.train()
    return outputs


def _resolve_cli_checkpoint(
    checkpoint_arg: Path | None,
    device: str | None,
    data_path: Path,
) -> Path:
    if checkpoint_arg is not None:
        if checkpoint_arg.is_dir():
            return checkpoint_arg
        named = data_path / "checkpoints" / checkpoint_arg
        if named.is_dir():
            return named
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_arg}")

    default_cfg = TrainConfig.auto(device=device, data_path=data_path)
    if (default_cfg.checkpoint_dir / "model.safetensors").is_file():
        return default_cfg.checkpoint_dir

    runs = list_checkpoints(data_path)
    if runs:
        chosen = runs[0]["path"]
        print(f"Using top checkpoint: {chosen}")
        return chosen
    raise FileNotFoundError(
        f"No checkpoints found in {data_path / 'checkpoints'}; run `uv run python src/train.py` first."
    )


def _print_leaderboard(data_path: Path) -> None:
    runs = list_checkpoints(data_path)
    if not runs:
        print(f"No checkpoints found in {data_path / 'checkpoints'}")
        return
    header = (
        f"{'#':>2}  {'Checkpoint':<40} {'Stage':<8} {'Corpus':<16} {'Arch':<6} "
        f"{'Tok':<8} {'Params':>7} {'ValLoss':>8} {'ValBPB':>7} {'Reward':>7} {'Iters':>6}"
    )
    print(header)
    print("-" * len(header))
    for idx, run in enumerate(runs, start=1):
        params_s = f"{run['params_m']:.2f}M" if run["params_m"] is not None else "-"
        val_s = f"{run['val_loss']:.4f}" if run["val_loss"] is not None else "-"
        bpb_s = f"{run['val_bpb']:.3f}" if run["val_bpb"] is not None else "-"
        rew_s = f"{run['reward']:.3f}" if run.get("reward") is not None else "-"
        name = run["name"]
        if len(name) > 40:
            name = name[:37] + "..."
        corpus = run["corpus"]
        if len(corpus) > 16:
            corpus = corpus[:13] + "..."
        stage = str(run.get("stage", "pretrain"))[:8]
        print(
            f"{idx:>2}  {name:<40} {stage:<8} {corpus:<16} {run['arch']:<6} "
            f"{run['tokenizer']:<8} {params_s:>7} {val_s:>8} {bpb_s:>7} {rew_s:>7} {run['max_iters']:>6}"
        )


def _run_interactive(
    run_cfg: TrainConfig,
    sample_cfg: SampleConfig,
    model: GPT,
    ckpt_cfg: TrainConfig,
) -> None:
    print(
        "Interactive mode (commands: /temp, /topk, /topp, /tokens, /seed, /eot, /help, /quit)"
    )
    active_cfg = replace(
        ckpt_cfg,
        device=run_cfg.device,
        mixed_precision=run_cfg.mixed_precision,
    )
    while True:
        try:
            line = input("\nprompt> ")
        except EOFError, KeyboardInterrupt:
            print()
            break
        cmd = line.strip()
        if not cmd:
            continue
        if cmd in {"/quit", "/exit"}:
            break
        if cmd == "/help":
            print(
                "Commands: /temp <val>, /topk <int|0>, /topp <val|0>, "
                "/tokens <int>, /seed <int|none>, /eot <on|off>, /quit\n"
                f"Current: temp={sample_cfg.temperature}, top_k={sample_cfg.top_k}, "
                f"top_p={sample_cfg.top_p}, max_new_tokens={sample_cfg.max_new_tokens}, "
                f"seed={sample_cfg.seed}, stop_on_eot={sample_cfg.stop_on_eot}"
            )
            continue
        if cmd.startswith("/"):
            parts = cmd.split(maxsplit=1)
            arg = parts[1].strip() if len(parts) > 1 else ""
            try:
                if parts[0] == "/temp":
                    sample_cfg = replace(sample_cfg, temperature=float(arg))
                elif parts[0] == "/topk":
                    val = int(arg)
                    sample_cfg = replace(sample_cfg, top_k=None if val == 0 else val)
                elif parts[0] == "/topp":
                    val_f = float(arg)
                    sample_cfg = replace(
                        sample_cfg, top_p=None if val_f == 0.0 else val_f
                    )
                elif parts[0] == "/tokens":
                    sample_cfg = replace(sample_cfg, max_new_tokens=int(arg))
                elif parts[0] == "/seed":
                    sample_cfg = replace(
                        sample_cfg,
                        seed=None if arg.lower() in {"none", "off", ""} else int(arg),
                    )
                elif parts[0] == "/eot":
                    sample_cfg = replace(
                        sample_cfg,
                        stop_on_eot=arg.lower() in {"1", "true", "on", "yes"},
                    )
                else:
                    print(f"Unknown command: {parts[0]} (try /help)")
                    continue
                print(
                    f"Updated: temp={sample_cfg.temperature}, top_k={sample_cfg.top_k}, "
                    f"top_p={sample_cfg.top_p}, max_new_tokens={sample_cfg.max_new_tokens}, "
                    f"seed={sample_cfg.seed}, stop_on_eot={sample_cfg.stop_on_eot}"
                )
            except ValueError as exc:
                print(f"Invalid value: {exc}")
            continue

        prompt = line.replace("\\n", "\n")
        turn_cfg = replace(sample_cfg, start=prompt, num_samples=1, stream=True)
        sample(active_cfg, turn_cfg, model=model)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Sample text from a trained Chat Shakespeare checkpoint"
    )
    parser.add_argument("--checkpoint", type=Path, default=None)
    parser.add_argument("--prompt", default="\n")
    parser.add_argument("--num-samples", type=int, default=1)
    parser.add_argument("--max-new-tokens", type=int, default=500)
    parser.add_argument("--temperature", type=float, default=0.95)
    parser.add_argument("--top-k", type=int, default=200)
    parser.add_argument("--top-p", type=float, default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--stop-on-eot", action="store_true")
    parser.add_argument("--no-stream", action="store_true")
    parser.add_argument("--interactive", "-i", action="store_true")
    parser.add_argument("--list", action="store_true")
    parser.add_argument("--device", choices=VALID_DEVICES, default=None)
    parser.add_argument("--data-path", type=Path, default=_DEFAULT_ROOT / "data")
    args = parser.parse_args()

    if args.list:
        _print_leaderboard(args.data_path)
        return

    try:
        ckpt_dir = _resolve_cli_checkpoint(args.checkpoint, args.device, args.data_path)
    except FileNotFoundError as exc:
        parser.error(str(exc))

    run_cfg = TrainConfig.auto(device=args.device, data_path=args.data_path)
    top_k = None if args.top_k == 0 else args.top_k
    try:
        sample_cfg = SampleConfig(
            start=args.prompt,
            num_samples=args.num_samples,
            max_new_tokens=args.max_new_tokens,
            temperature=args.temperature,
            top_k=top_k,
            top_p=args.top_p,
            seed=args.seed,
            stop_on_eot=args.stop_on_eot,
            stream=not args.no_stream and args.num_samples == 1,
        )
    except ValueError as exc:
        parser.error(str(exc))

    if args.interactive:
        ckpt_cfg, model = load_checkpoint(ckpt_dir, device=run_cfg.device)
        _run_interactive(run_cfg, sample_cfg, model, ckpt_cfg)
        return

    sample(run_cfg, sample_cfg, checkpoint_dir=ckpt_dir)


if __name__ == "__main__":
    main()
