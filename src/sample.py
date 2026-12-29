from __future__ import annotations

import argparse
from collections.abc import Iterator
from dataclasses import dataclass, replace
from pathlib import Path

import torch

from checkpoint import (
    CheckpointMeta,
    list_checkpoints,
    load_checkpoint,
    resolve_checkpoint,
    stage_checkpoint_ready,
)
from hyperparameters import (
    _DEFAULT_ROOT,
    VALID_DEVICES,
    TrainConfig,
    autocast_context,
    eval_mode,
    validate_int_bounds,
    validate_sampling_params,
    validate_seed,
)
from model import GPT
from tokenizer import TextTokenizer, load_tokenizer, resolve_meta_path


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
        validate_int_bounds(self, ((0, ("num_samples", "max_new_tokens")),))
        validate_sampling_params(
            temperature=self.temperature, top_k=self.top_k, top_p=self.top_p
        )
        validate_seed(self.seed)


def _prepare_generation(
    config: TrainConfig,
    sample_config: SampleConfig,
    model: GPT | None,
    checkpoint_dir: Path | None,
    tokenizer: TextTokenizer | None = None,
) -> tuple[
    torch.device,
    GPT,
    torch.Tensor,
    TextTokenizer,
    int | None,
]:
    device = torch.device(config.device)
    if model is None:
        target_ckpt = (
            Path(checkpoint_dir)
            if checkpoint_dir is not None
            else config.checkpoint_dir
        )
        ckpt_meta, loaded = load_checkpoint(target_ckpt, device=device)
        tok = tokenizer or load_tokenizer(
            ckpt_meta.meta_path(config.data_path, checkpoint_dir=target_ckpt)
        )
    else:
        loaded = model.to(device)
        tok = tokenizer or load_tokenizer(
            resolve_meta_path(config, data_path=config.data_path)
        )

    eot_id = tok.eot_token_id if sample_config.stop_on_eot else None
    start_ids = tok.encode(sample_config.start)
    if not start_ids:
        raise ValueError("Prompt encoded to zero tokens")
    x = torch.tensor(start_ids, dtype=torch.long, device=device).unsqueeze(0)
    return device, loaded, x, tok, eot_id


def sample_stream(
    config: TrainConfig,
    sample_config: SampleConfig,
    model: GPT | None = None,
    checkpoint_dir: Path | None = None,
    *,
    tokenizer: TextTokenizer | None = None,
) -> Iterator[str]:
    """Stream newly generated UTF-8 text chunks for a single sequence."""
    if sample_config.num_samples != 1:
        raise ValueError(
            f"sample_stream requires num_samples=1, got {sample_config.num_samples}"
        )

    device, loaded, x, tok, stop_token_id = _prepare_generation(
        config, sample_config, model, checkpoint_dir, tokenizer=tokenizer
    )
    if sample_config.max_new_tokens == 0:
        return

    pending_ids: list[int] = []
    with (
        eval_mode(loaded),
        torch.no_grad(),
        autocast_context(device, config.mixed_precision),
    ):
        for tok_id in loaded.generate_stream(
            x,
            sample_config.max_new_tokens,
            temperature=sample_config.temperature,
            top_k=sample_config.top_k,
            top_p=sample_config.top_p,
            valid_vocab_size=tok.vocab_size,
            stop_token_id=stop_token_id,
            seed=sample_config.seed,
        ):
            pending_ids.append(int(tok_id.item()))
            piece = tok.decode(pending_ids)
            if piece.endswith("\ufffd") and len(pending_ids) < 4:
                continue
            pending_ids.clear()
            if piece:
                yield piece
    if pending_ids:
        tail = tok.decode(pending_ids)
        if tail:
            yield tail


def sample(
    config: TrainConfig,
    sample_config: SampleConfig,
    model: GPT | None = None,
    checkpoint_dir: Path | None = None,
    *,
    tokenizer: TextTokenizer | None = None,
    quiet: bool = False,
) -> list[str]:
    """Generate text samples from a saved checkpoint or pre-loaded GPT model."""
    if sample_config.num_samples == 0:
        return []

    if sample_config.stream and sample_config.num_samples == 1:
        if not quiet:
            print(sample_config.start, end="", flush=True)
        chunks: list[str] = []
        for chunk in sample_stream(
            config,
            sample_config,
            model=model,
            checkpoint_dir=checkpoint_dir,
            tokenizer=tokenizer,
        ):
            if not quiet:
                print(chunk, end="", flush=True)
            chunks.append(chunk)
        if not quiet:
            print("\n---------------")
        return [sample_config.start + "".join(chunks)]

    device, loaded, x, tok, stop_token_id = _prepare_generation(
        config, sample_config, model, checkpoint_dir, tokenizer=tokenizer
    )
    prompt_len = x.size(1)
    if sample_config.num_samples > 1:
        x = x.expand(sample_config.num_samples, -1)

    outputs: list[str] = []
    with (
        eval_mode(loaded),
        torch.no_grad(),
        autocast_context(device, config.mixed_precision),
    ):
        y = loaded.generate(
            x,
            sample_config.max_new_tokens,
            temperature=sample_config.temperature,
            top_k=sample_config.top_k,
            top_p=sample_config.top_p,
            valid_vocab_size=tok.vocab_size,
            stop_token_id=stop_token_id,
            seed=sample_config.seed,
        )
        for row in y.tolist():
            if stop_token_id is not None:
                gen_ids = row[prompt_len:]
                if stop_token_id in gen_ids:
                    gen_ids = gen_ids[: gen_ids.index(stop_token_id)]
                row = row[:prompt_len] + gen_ids
            text = tok.decode(row)
            outputs.append(text)
            if not quiet:
                print(text)
                print("---------------")
    return outputs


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


def _fmt_sample_cfg(cfg: SampleConfig) -> str:
    return (
        f"temp={cfg.temperature}, top_k={cfg.top_k}, top_p={cfg.top_p}, "
        f"max_new_tokens={cfg.max_new_tokens}, seed={cfg.seed}, "
        f"stop_on_eot={cfg.stop_on_eot}"
    )


def _run_interactive(
    run_cfg: TrainConfig,
    sample_cfg: SampleConfig,
    model: GPT,
    ckpt_meta: CheckpointMeta,
    checkpoint_dir: Path,
) -> None:
    print(
        "Interactive mode (commands: /temp, /topk, /topp, /tokens, /seed, /eot, /help, /quit)"
    )
    tok = load_tokenizer(
        ckpt_meta.meta_path(run_cfg.data_path, checkpoint_dir=checkpoint_dir)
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
                f"Current: {_fmt_sample_cfg(sample_cfg)}"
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
                    lowered = arg.lower()
                    if lowered in {"1", "true", "on", "yes"}:
                        eot_flag = True
                    elif lowered in {"0", "false", "off", "no"}:
                        eot_flag = False
                    else:
                        raise ValueError("expected on/off")
                    sample_cfg = replace(sample_cfg, stop_on_eot=eot_flag)
                else:
                    print(f"Unknown command: {parts[0]} (try /help)")
                    continue
                print(f"Updated: {_fmt_sample_cfg(sample_cfg)}")
            except ValueError as exc:
                print(f"Invalid value: {exc}")
            continue

        prompt = line.replace("\\n", "\n")
        turn_cfg = replace(sample_cfg, start=prompt, num_samples=1, stream=True)
        try:
            sample(run_cfg, turn_cfg, model=model, tokenizer=tok)
        except ValueError as exc:
            print(f"Generation error: {exc}")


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

    run_cfg = TrainConfig.auto(device=args.device, data_path=args.data_path)
    try:
        if args.checkpoint is None and stage_checkpoint_ready(
            run_cfg.checkpoint_dir, "pretrain", run_cfg.fingerprint()
        ):
            ckpt_dir = run_cfg.checkpoint_dir
        else:
            ckpt_dir = resolve_checkpoint(args.checkpoint, args.data_path)
    except FileNotFoundError as exc:
        parser.error(str(exc))

    top_k = None if args.top_k == 0 else args.top_k
    top_p = None if args.top_p == 0.0 else args.top_p
    try:
        sample_cfg = SampleConfig(
            start=args.prompt,
            num_samples=args.num_samples,
            max_new_tokens=args.max_new_tokens,
            temperature=args.temperature,
            top_k=top_k,
            top_p=top_p,
            seed=args.seed,
            stop_on_eot=args.stop_on_eot,
            stream=not args.no_stream and args.num_samples == 1,
        )
    except ValueError as exc:
        parser.error(str(exc))

    try:
        if args.interactive:
            ckpt_meta, model = load_checkpoint(ckpt_dir, device=run_cfg.device)
            _run_interactive(run_cfg, sample_cfg, model, ckpt_meta, ckpt_dir)
            return

        sample(run_cfg, sample_cfg, checkpoint_dir=ckpt_dir)
    except (OSError, TypeError, ValueError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
