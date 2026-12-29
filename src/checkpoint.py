from __future__ import annotations

from dataclasses import asdict, dataclass, field, fields, replace
from pathlib import Path
from typing import Any

import torch
from safetensors.torch import load_model, save_model

from hyperparameters import (
    BPE_MIN_VOCAB_SIZE,
    PRETRAINED_CONFIGS,
    UNTRUSTED_PATH_FIELDS,
    VALID_STAGES,
    VALID_TOKENIZERS,
    as_float,
    atomic_path,
    infer_arch_from_weights,
    is_int,
    read_json,
    read_json_dict,
    read_safetensors_keys,
    token_dir_name,
    token_dir_path,
    validate_choice,
    validate_corpus_id,
    write_json_atomic,
)
from model import GPT, GPTConfig

_GPT_CONFIG_FIELDS = frozenset(f.name for f in fields(GPTConfig))


@dataclass
class CheckpointMeta:
    """Canonical portable metadata persisted in a checkpoint's config.json."""

    stage: str
    fingerprint: str
    init_from: str
    tokenizer: str
    model: GPTConfig
    num_params: int
    config: dict[str, Any]
    token_vocab_size: int | None = None
    corpus_id: str | None = None
    losses: dict[str, float] = field(default_factory=dict)
    metrics: dict[str, float] = field(default_factory=dict)
    history: list[dict[str, float | int]] = field(default_factory=list)

    def __post_init__(self) -> None:
        validate_choice("stage", self.stage, VALID_STAGES)
        validate_choice("tokenizer", self.tokenizer, VALID_TOKENIZERS)
        if not isinstance(self.fingerprint, str) or not self.fingerprint:
            raise ValueError("fingerprint must be a non-empty string")
        if not is_int(self.num_params) or self.num_params < 1:
            raise ValueError(f"num_params must be >= 1, got {self.num_params!r}")
        if self.tokenizer == "bpe":
            if (
                not is_int(self.token_vocab_size)
                or self.token_vocab_size < BPE_MIN_VOCAB_SIZE
            ):
                raise ValueError(
                    f"token_vocab_size for tokenizer='bpe' must be >= {BPE_MIN_VOCAB_SIZE}, "
                    f"got {self.token_vocab_size!r}"
                )
        else:
            self.token_vocab_size = None
        if self.corpus_id is not None:
            validate_corpus_id(self.corpus_id)
        if self.init_from != "scratch" and self.init_from not in PRETRAINED_CONFIGS:
            self.init_from = Path(str(self.init_from)).name
        self.config = {
            k: v for k, v in self.config.items() if k not in UNTRUSTED_PATH_FIELDS
        }

    @property
    def token_dir_name(self) -> str:
        return token_dir_name(self.tokenizer, self.token_vocab_size)

    def meta_path(
        self,
        data_path: Path,
        *,
        checkpoint_dir: Path | None = None,
    ) -> Path | None:
        """Return tokenizer meta.json path, preferring checkpoint_dir's owning data_path."""
        if self.tokenizer == "gpt2":
            return None
        if checkpoint_dir is not None and checkpoint_dir.parent.name == "checkpoints":
            owned = (
                token_dir_path(
                    checkpoint_dir.parent.parent,
                    self.tokenizer,
                    self.token_vocab_size,
                    self.corpus_id,
                )
                / "meta.json"
            )
            if owned.is_file():
                return owned
        return (
            token_dir_path(
                data_path, self.tokenizer, self.token_vocab_size, self.corpus_id
            )
            / "meta.json"
        )

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "stage": self.stage,
            "fingerprint": self.fingerprint,
            "init_from": self.init_from,
            "tokenizer": self.tokenizer,
            "model": asdict(self.model),
            "num_params": self.num_params,
            "config": self.config,
            "losses": self.losses,
            "metrics": self.metrics,
        }
        if self.token_vocab_size is not None:
            out["token_vocab_size"] = self.token_vocab_size
        if self.corpus_id is not None:
            out["corpus_id"] = self.corpus_id
        if self.history:
            out["history"] = self.history
        return out

    @classmethod
    def from_dict(
        cls,
        data: dict[str, Any],
        *,
        arch_override: str | None = None,
    ) -> CheckpointMeta:
        raw_model = data.get("model")
        if not isinstance(raw_model, dict):
            raise TypeError("Checkpoint config.json missing canonical 'model' section")
        model_kwargs = {k: v for k, v in raw_model.items() if k in _GPT_CONFIG_FIELDS}
        if arch_override is not None:
            model_kwargs["arch"] = arch_override
        model_cfg = GPTConfig(**model_kwargs)

        raw_stage = data.get("stage")
        raw_tok = data.get("tokenizer")
        raw_fp = data.get("fingerprint")
        raw_init = data.get("init_from", "scratch")
        raw_params = data.get("num_params")
        raw_cfg = data.get("config")
        if not isinstance(raw_stage, str) or not isinstance(raw_tok, str):
            raise TypeError("Checkpoint config.json missing 'stage' or 'tokenizer'")
        if not isinstance(raw_fp, str) or not isinstance(raw_init, str):
            raise TypeError("Checkpoint config.json missing 'fingerprint'")
        if not is_int(raw_params):
            raise ValueError(f"Invalid 'num_params': {raw_params!r}")
        if not isinstance(raw_cfg, dict):
            raise TypeError("Checkpoint config.json missing 'config' object")

        raw_losses = data.get("losses")
        losses = (
            {
                k: val
                for k, v in raw_losses.items()
                if isinstance(k, str) and (val := as_float(v)) is not None
            }
            if isinstance(raw_losses, dict)
            else {}
        )
        raw_metrics = data.get("metrics")
        metrics = (
            {
                k: val
                for k, v in raw_metrics.items()
                if isinstance(k, str) and (val := as_float(v)) is not None
            }
            if isinstance(raw_metrics, dict)
            else {}
        )
        raw_history = data.get("history")
        history = (
            [entry for entry in raw_history if isinstance(entry, dict)]
            if isinstance(raw_history, list)
            else []
        )

        return cls(
            stage=raw_stage,
            fingerprint=raw_fp,
            init_from=raw_init,
            tokenizer=raw_tok,
            token_vocab_size=data.get("token_vocab_size"),
            corpus_id=data.get("corpus_id"),
            model=model_cfg,
            num_params=raw_params,
            config=raw_cfg,
            losses=losses,
            metrics=metrics,
            history=history,
        )


def save_checkpoint(
    checkpoint_dir: Path,
    model: GPT,
    meta: CheckpointMeta,
) -> Path:
    """Atomically write safetensors weights and canonical config.json."""
    target_dir = Path(checkpoint_dir)
    with atomic_path(target_dir / "model.safetensors") as tmp:
        save_model(model, str(tmp))
    write_json_atomic(target_dir / "config.json", meta.to_dict())
    return target_dir


def load_checkpoint(
    checkpoint_dir: Path,
    device: str | torch.device = "cpu",
    dropout: float | None = None,
) -> tuple[CheckpointMeta, GPT]:
    """Load canonical CheckpointMeta and GPT weights from a checkpoint directory."""
    checkpoint_dir = Path(checkpoint_dir)
    config_file = checkpoint_dir / "config.json"
    weights_file = checkpoint_dir / "model.safetensors"
    if not config_file.is_file() or not weights_file.is_file():
        raise FileNotFoundError(f"Incomplete checkpoint in {checkpoint_dir}")

    saved = read_json_dict(config_file)
    arch = infer_arch_from_weights(weights_file)
    if arch is None:
        raise ValueError(f"Invalid safetensors weights in {checkpoint_dir}")

    meta = CheckpointMeta.from_dict(saved, arch_override=arch)
    model_cfg = (
        replace(meta.model, dropout=dropout) if dropout is not None else meta.model
    )
    model = GPT(model_cfg)
    missing, unexpected = load_model(model, str(weights_file), device="cpu")
    if missing or unexpected:
        raise ValueError(
            f"Checkpoint mismatch in {checkpoint_dir}: missing={missing}, unexpected={unexpected}"
        )
    model.to(device)
    return meta, model


def stage_checkpoint_ready(checkpoint_dir: Path, stage: str, fingerprint: str) -> bool:
    """Return True when valid weights, canonical config, stage, and fingerprint match."""
    keys = read_safetensors_keys(checkpoint_dir / "model.safetensors")
    saved = read_json(checkpoint_dir / "config.json")
    if not keys or saved is None:
        return False
    try:
        meta = CheckpointMeta.from_dict(saved)
    except TypeError, ValueError:
        return False
    return meta.stage == stage and meta.fingerprint == fingerprint


def _leaderboard_sort_key(row: dict[str, Any]) -> tuple[Any, ...]:
    stage = row.get("stage", "pretrain")
    if stage == "rl":
        r = row.get("reward")
        return (2, r is None, -(r if r is not None else -float("inf")), row["name"])
    if stage == "sft":
        v = row.get("val_loss")
        return (1, v is None, v if v is not None else float("inf"), row["name"])
    bpb, v = row.get("val_bpb"), row.get("val_loss")
    return (
        0,
        bpb is None,
        bpb if bpb is not None else float("inf"),
        v is None,
        v if v is not None else float("inf"),
        row["name"],
    )


def list_checkpoints(data_path: Path) -> list[dict[str, Any]]:
    """Scan data_path/checkpoints for valid canonical runs and return sorted entries."""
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
            meta = CheckpointMeta.from_dict(saved, arch_override=arch)
        except TypeError, ValueError:
            continue

        raw_iters = meta.config.get("max_iters")
        entries.append(
            {
                "name": ckpt_dir.name,
                "path": ckpt_dir,
                "stage": meta.stage,
                "corpus": meta.corpus_id or "tiny-shakespeare",
                "arch": meta.model.arch,
                "tokenizer": meta.token_dir_name,
                "params_m": meta.num_params / 1e6,
                "max_iters": raw_iters if is_int(raw_iters) else None,
                "val_loss": meta.losses.get("val"),
                "val_bpb": meta.losses.get("val_bpb"),
                "reward": meta.metrics.get("reward"),
                "clean_stop_rate": meta.metrics.get("clean_stop_rate"),
                "two_line_rate": meta.metrics.get("two_line_rate"),
                "rhyme_rate": meta.metrics.get("rhyme_rate"),
            }
        )

    entries.sort(key=_leaderboard_sort_key)
    return entries


def _opt_round(val: object, ndigits: int) -> float | None:
    num = as_float(val)
    return round(num, ndigits) if num is not None else None


def format_leaderboard_rows(runs: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Format checkpoint leaderboard records into shared table-ready row dicts."""
    return [
        {
            "Checkpoint": run["name"],
            "Stage": run.get("stage", "pretrain"),
            "Corpus": run["corpus"],
            "Arch": run["arch"],
            "Tokenizer": run["tokenizer"],
            "Params (M)": _opt_round(run.get("params_m"), 2),
            "Val Loss": _opt_round(run.get("val_loss"), 4),
            "Val BPB": _opt_round(run.get("val_bpb"), 3),
            "Reward": _opt_round(run.get("reward"), 3),
            "Iters": run.get("max_iters"),
        }
        for run in runs
    ]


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
        checkpoints_dir = (Path(data_path) / "checkpoints").resolve()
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
        f"No checkpoints found in {Path(data_path) / 'checkpoints'}; run `uv run python src/train.py` first."
    )
