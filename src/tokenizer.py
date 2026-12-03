from __future__ import annotations

import math
import os
import shutil
import tempfile
from collections.abc import Callable
from functools import lru_cache
from pathlib import Path
from typing import Any

import tiktoken
import torch
from datasets import DatasetDict, load_dataset, load_from_disk
from safetensors import SafetensorError, safe_open
from safetensors.torch import save_file
from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers

from hyperparameters import (
    DEFAULT_BPE_VOCAB_SIZE,
    TrainConfig,
    atomic_path,
    is_int,
    read_json,
    read_json_dict,
    read_safetensors_keys,
    write_json_atomic,
)

_DATASET_REPO = "Trelis/tiny-shakespeare"
_DATASET_REVISION = "2225a5674b252d623cfb151ef099d179629c2f49"
_EOT_TOKEN = "<|endoftext|>"
_BPE_TOKENIZER_FILE = "tokenizer.json"


@lru_cache(maxsize=1)
def _gpt2_encoding() -> tiktoken.Encoding:
    return tiktoken.get_encoding("gpt2")


def _utf8_bytes(items: list[str]) -> int:
    return sum(len(text.encode("utf-8")) for text in items)


def load_text_file(
    path: Path, val_fraction: float = 0.1
) -> dict[str, dict[str, list[str]]]:
    """Load a UTF-8 text file and split into train/test splits near a newline."""
    if not 0.0 < val_fraction < 1.0:
        raise ValueError(f"val_fraction must be in (0, 1), got {val_fraction}")
    text = Path(path).read_text(encoding="utf-8")
    if not text.strip():
        raise ValueError(f"Text file is empty: {path}")
    if len(text) < 2:
        raise ValueError(f"Text file is too short to split into train/val: {path}")

    split_idx = max(1, min(len(text) - 1, int(len(text) * (1.0 - val_fraction))))
    lo = max(1, split_idx - 256)
    hi = min(len(text) - 1, split_idx + 256)
    nl_after = text.find("\n", split_idx, hi)
    nl_before = text.rfind("\n", lo, split_idx)
    if nl_after != -1 and nl_before != -1:
        split_idx = (
            nl_after + 1
            if (nl_after - split_idx) <= (split_idx - nl_before)
            else nl_before + 1
        )
    elif nl_after != -1:
        split_idx = nl_after + 1
    elif nl_before != -1:
        split_idx = nl_before + 1
    split_idx = max(1, min(len(text) - 1, split_idx))
    return {
        "train": {"text": [text[:split_idx]]},
        "test": {"text": [text[split_idx:]]},
    }


def _split_texts(ds: DatasetDict | dict[str, Any]) -> tuple[list[str], list[str]]:
    val_split = "validation" if "validation" in ds else "test"
    train_items = list(ds["train"]["text"])
    val_items = list(ds[val_split]["text"])
    if not any(train_items):
        raise ValueError("Cannot tokenize empty training dataset")
    return train_items, val_items


def download(config: TrainConfig) -> DatasetDict:
    """Download or load cached tiny-shakespeare dataset."""
    if config.download_path.exists():
        loaded = load_from_disk(config.download_path)
        if not isinstance(loaded, DatasetDict):
            raise TypeError(
                f"Expected DatasetDict at {config.download_path}, got {type(loaded).__name__}"
            )
        return loaded

    dataset = load_dataset(_DATASET_REPO, revision=_DATASET_REVISION)
    if not isinstance(dataset, DatasetDict):
        raise TypeError(
            f"Expected DatasetDict from load_dataset, got {type(dataset).__name__}"
        )
    if "Text" in dataset["train"].column_names:
        dataset = dataset.rename_column("Text", "text")

    config.download_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_dir = Path(tempfile.mkdtemp(dir=config.download_path.parent, prefix=".dl."))
    try:
        dataset.save_to_disk(tmp_dir)
        os.replace(tmp_dir, config.download_path)
    except BaseException:
        shutil.rmtree(tmp_dir, ignore_errors=True)
        raise
    return dataset


def tokenize_char(
    ds: DatasetDict | dict[str, Any],
) -> tuple[dict[str, list[int]], dict[str, Any]]:
    """Character-level tokenize train/val splits and return (tokenized, meta)."""
    train_items, val_items = _split_texts(ds)
    train_text = "".join(train_items)
    val_text = "".join(val_items)
    chars = sorted(set(train_text + val_text))
    stoi = {c: i for i, c in enumerate(chars)}
    train_ids = [stoi[c] for c in train_text]
    val_ids = [stoi[c] for c in val_text]
    print(f"\nTokenize text (char): vocab_size={len(chars):,}")
    return (
        {"train": train_ids, "val": val_ids},
        {
            "tokenizer": "char",
            "vocab_size": len(chars),
            "chars": "".join(chars),
            "train_bytes": _utf8_bytes(train_items),
            "val_bytes": _utf8_bytes(val_items),
            "train_tokens": len(train_ids),
            "val_tokens": len(val_ids),
        },
    )


def tokenize_bpe(
    ds: DatasetDict | dict[str, Any],
    vocab_size: int = DEFAULT_BPE_VOCAB_SIZE,
) -> tuple[dict[str, list[int]], dict[str, Any], Tokenizer]:
    """Train a byte-level BPE tokenizer and return (tokenized, meta, tokenizer)."""
    train_items, val_items = _split_texts(ds)
    tok = Tokenizer(models.BPE())
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(
        vocab_size=vocab_size,
        special_tokens=[_EOT_TOKEN],
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
        show_progress=False,
    )
    tok.train_from_iterator(train_items, trainer=trainer)

    eot_id = tok.token_to_id(_EOT_TOKEN)
    if eot_id is None:
        raise RuntimeError(f"Missing special token {_EOT_TOKEN!r} after BPE training")

    def encode_split(items: list[str]) -> list[int]:
        ids: list[int] = []
        for encoding in tok.encode_batch(items):
            ids.extend(encoding.ids)
            ids.append(eot_id)
        return ids

    actual_vocab_size = tok.get_vocab_size()
    train_ids = encode_split(train_items)
    val_ids = encode_split(val_items)
    print(
        f"\nTokenize text (bpe): vocab_size={actual_vocab_size:,} (target={vocab_size:,})"
    )
    return (
        {"train": train_ids, "val": val_ids},
        {
            "tokenizer": "bpe",
            "vocab_size": actual_vocab_size,
            "bpe_vocab_size": vocab_size,
            "eot_token_id": eot_id,
            "train_bytes": _utf8_bytes(train_items),
            "val_bytes": _utf8_bytes(val_items),
            "train_tokens": len(train_ids),
            "val_tokens": len(val_ids),
        },
        tok,
    )


def tokenize_gpt2(
    ds: DatasetDict | dict[str, Any],
) -> tuple[dict[str, list[int]], dict[str, Any]]:
    """Tokenize train/val splits with GPT-2 BPE (tiktoken) and return (tokenized, meta)."""
    enc = _gpt2_encoding()
    train_items, val_items = _split_texts(ds)

    def encode_split(items: list[str]) -> list[int]:
        ids: list[int] = []
        for text in items:
            ids.extend(enc.encode_ordinary(text))
            ids.append(enc.eot_token)
        return ids

    train_ids = encode_split(train_items)
    val_ids = encode_split(val_items)
    print(f"\nTokenize text (gpt2): vocab_size={enc.n_vocab:,}")
    return (
        {"train": train_ids, "val": val_ids},
        {
            "tokenizer": "gpt2",
            "vocab_size": enc.n_vocab,
            "eot_token_id": enc.eot_token,
            "train_bytes": _utf8_bytes(train_items),
            "val_bytes": _utf8_bytes(val_items),
            "train_tokens": len(train_ids),
            "val_tokens": len(val_ids),
        },
    )


def save_tokens(
    config: TrainConfig,
    tokenized: dict[str, list[int]],
    meta: dict[str, Any],
    bpe_tokenizer: Tokenizer | None = None,
) -> None:
    """Persist tokenized splits, optional BPE tokenizer, and meta.json (written last)."""
    for split, path in (("train", config.train_path), ("val", config.val_path)):
        with atomic_path(path) as tmp:
            save_file({split: torch.tensor(tokenized[split], dtype=torch.long)}, tmp)
    if bpe_tokenizer is not None:
        with atomic_path(config.token_dir / _BPE_TOKENIZER_FILE) as tmp:
            bpe_tokenizer.save(str(tmp))
    write_json_atomic(config.meta_path, meta)


def tokens_ready(config: TrainConfig) -> bool:
    """Return True when valid tokenized splits and matching meta.json exist on disk."""
    meta = read_json(config.meta_path)
    if meta is None or meta.get("tokenizer") != config.tokenizer:
        return False
    vocab_size = meta.get("vocab_size")
    if not is_int(vocab_size) or vocab_size < 1:
        return False
    train_keys = read_safetensors_keys(config.train_path)
    val_keys = read_safetensors_keys(config.val_path)
    if train_keys is None or "train" not in train_keys:
        return False
    if val_keys is None or "val" not in val_keys:
        return False
    if config.tokenizer == "bpe":
        return (
            meta.get("bpe_vocab_size") == config.bpe_vocab_size
            and (config.token_dir / _BPE_TOKENIZER_FILE).is_file()
        )
    if config.tokenizer == "char":
        chars = meta.get("chars")
        return isinstance(chars, str) and len(chars) > 0
    return True


def prepare_tokens(config: TrainConfig, overwrite: bool = False) -> Path:
    """Download/load corpus and tokenize into config.token_dir unless already cached."""
    if not overwrite and tokens_ready(config):
        print(f"Using cached {config.tokenizer} tokens: {config.token_dir}")
        return config.token_dir

    ds: DatasetDict | dict[str, Any]
    if config.text_file is not None:
        ds = load_text_file(config.text_file)
    elif config.corpus_id is not None:
        raise FileNotFoundError(
            f"Cached tokens missing for corpus_id={config.corpus_id!r}; pass --text-file to re-tokenize"
        )
    else:
        ds = download(config)
    bpe_tok: Tokenizer | None = None
    if config.tokenizer == "bpe":
        tokenized, meta, bpe_tok = tokenize_bpe(ds, config.bpe_vocab_size)
    elif config.tokenizer == "gpt2":
        tokenized, meta = tokenize_gpt2(ds)
    else:
        tokenized, meta = tokenize_char(ds)
    save_tokens(config, tokenized, meta, bpe_tok)
    return config.token_dir


def load_tokenizer(
    meta_path: Path | None = None,
) -> tuple[int, Callable[[str], list[int]], Callable[[list[int]], str]]:
    """Return (vocab_size, encode, decode) from meta.json or GPT-2 BPE."""
    if meta_path is not None:
        meta = read_json_dict(meta_path)
        tok_kind = meta.get("tokenizer")
        if tok_kind == "bpe":
            # Fixed filename prevents untrusted meta.json from traversing outside token_dir.
            tok = Tokenizer.from_file(str(meta_path.parent / _BPE_TOKENIZER_FILE))

            def encode_bpe(text: str) -> list[int]:
                return tok.encode(text).ids

            def decode_bpe(ids: list[int]) -> str:
                return tok.decode(ids, skip_special_tokens=False)

            return tok.get_vocab_size(), encode_bpe, decode_bpe

        if tok_kind == "char":
            chars = meta.get("chars")
            if not isinstance(chars, str) or not chars:
                raise ValueError(f"Missing or invalid 'chars' in {meta_path}")
            stoi = {c: i for i, c in enumerate(chars)}
            itos = dict(enumerate(chars))

            def encode_char(text: str) -> list[int]:
                unknown = sorted({c for c in text if c not in stoi})
                if unknown:
                    raise ValueError(
                        f"Unsupported character(s) for char tokenizer: {unknown}"
                    )
                return [stoi[c] for c in text]

            def decode_char(ids: list[int]) -> str:
                return "".join(itos[i] for i in ids)

            return len(chars), encode_char, decode_char

        if tok_kind != "gpt2":
            raise ValueError(f"Unsupported tokenizer {tok_kind!r} in {meta_path}")

    enc = _gpt2_encoding()

    def encode_gpt2(text: str) -> list[int]:
        return enc.encode(text, allowed_special={_EOT_TOKEN})

    return enc.n_vocab, encode_gpt2, enc.decode


def get_eot_token_id(meta_path: Path | None = None) -> int | None:
    """Return the <|endoftext|> token ID for the configured tokenizer, or None for char."""
    if meta_path is None:
        return _gpt2_encoding().eot_token
    meta = read_json_dict(meta_path)
    tok_kind = meta.get("tokenizer")
    if tok_kind == "char":
        return None
    if tok_kind == "gpt2":
        return _gpt2_encoding().eot_token
    if tok_kind == "bpe":
        eot_id = meta.get("eot_token_id")
        if is_int(eot_id):
            return eot_id
        tok = Tokenizer.from_file(str(meta_path.parent / _BPE_TOKENIZER_FILE))
        return tok.token_to_id(_EOT_TOKEN)
    raise ValueError(f"Unsupported tokenizer {tok_kind!r} in {meta_path}")


def compute_bpb(
    val_loss: float,
    meta_path: Path | None,
    val_path: Path | None = None,
) -> float | None:
    """Convert mean cross-entropy val loss (nats/token) into bits-per-byte (BPB)."""
    if not math.isfinite(val_loss):
        return None
    meta = read_json(meta_path) if meta_path is not None else None
    if meta is not None:
        val_bytes = meta.get("val_bytes")
        val_tokens = meta.get("val_tokens")
        if (
            is_int(val_bytes)
            and is_int(val_tokens)
            and val_bytes > 0
            and val_tokens > 0
        ):
            return (val_loss / math.log(2.0)) * (val_tokens / val_bytes)

    if val_path is None or not val_path.is_file():
        return None
    if meta_path is not None and meta is None:
        return None
    try:
        with safe_open(str(val_path), framework="pt", device="cpu") as f:
            if "val" not in set(f.keys()):
                return None
            val_tensor = f.get_tensor("val")
    except OSError, SafetensorError:
        return None
    n_tokens = int(val_tensor.numel())
    if n_tokens <= 0 or n_tokens > 2_000_000:
        return None
    try:
        _, _, decode = load_tokenizer(meta_path)
        eot_id = get_eot_token_id(meta_path)
    except OSError, ValueError:
        return None
    ids = val_tensor.tolist()
    if eot_id is not None:
        ids = [tid for tid in ids if tid != eot_id]
    n_bytes = len(decode(ids).encode("utf-8"))
    if n_bytes <= 0:
        return None
    return (val_loss / math.log(2.0)) * (n_tokens / n_bytes)


def tokenize_pieces(text: str, meta_path: Path | None = None) -> list[tuple[int, str]]:
    """Return (token_id, decoded_piece) pairs for each token in text."""
    _, encode, decode = load_tokenizer(meta_path)
    return [(tid, decode([tid])) for tid in encode(text)]
