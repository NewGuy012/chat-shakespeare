from __future__ import annotations

import csv
import heapq
import itertools
import math
import shutil
from collections import Counter, defaultdict
from collections.abc import Callable
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any

import regex
import tiktoken
import torch
from huggingface_hub import hf_hub_download
from safetensors.torch import save_file
from tokenizers import Regex, Tokenizer, decoders, models, pre_tokenizers

from hyperparameters import (
    BPE_MIN_VOCAB_SIZE,
    DEFAULT_BPE_VOCAB_SIZE,
    TrainConfig,
    atomic_path,
    is_int,
    read_json,
    read_json_dict,
    read_safetensors_keys,
    validate_float,
    write_json_atomic,
)

_DATASET_REPO = "Trelis/tiny-shakespeare"
_DATASET_REVISION = "2225a5674b252d623cfb151ef099d179629c2f49"
_EOT_TOKEN = "<|endoftext|>"
_BPE_TOKENIZER_FILE = "tokenizer.json"
_GPT2_SPLIT_PATTERN = (
    r"'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+"
)
_GPT2_SPLIT_RE = regex.compile(_GPT2_SPLIT_PATTERN)


@dataclass(frozen=True)
class TextTokenizer:
    """Loaded tokenizer bundle avoiding repeated meta.json and tokenizer.json reads."""

    kind: str
    vocab_size: int
    eot_token_id: int | None
    encode: Callable[[str], list[int]]
    decode: Callable[[list[int]], str]


@lru_cache(maxsize=1)
def _byte_to_unicode() -> dict[int, str]:
    """Return GPT-2 reversible byte-to-Unicode table for byte-level BPE."""
    bs = [
        *range(ord("!"), ord("~") + 1),
        *range(ord("¡"), ord("¬") + 1),
        *range(ord("®"), ord("ÿ") + 1),
    ]
    cs = bs[:]
    extra = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + extra)
            extra += 1
    return {b: chr(c) for b, c in zip(bs, cs, strict=True)}


def _train_byte_bpe(items: list[str], vocab_size: int) -> tuple[Tokenizer, Any]:
    """Train a byte-level BPE Tokenizer (v1 spec), returning (tokenizer, ordinary_compiled)."""
    if vocab_size < BPE_MIN_VOCAB_SIZE:
        raise ValueError(
            f"vocab_size must be >= {BPE_MIN_VOCAB_SIZE}, got {vocab_size}"
        )
    b2u = _byte_to_unicode()
    word_freqs: Counter[tuple[str, ...]] = Counter()
    for text in items:
        for chunk in text.split(_EOT_TOKEN):
            for match in _GPT2_SPLIT_RE.finditer(chunk):
                word_freqs[tuple(b2u[b] for b in match.group(0).encode("utf-8"))] += 1

    words = [list(w) for w in word_freqs]
    counts = list(word_freqs.values())
    pair_counts: Counter[tuple[str, str]] = Counter()
    pair_words: defaultdict[tuple[str, str], set[int]] = defaultdict(set)
    for w_idx, (word, count) in enumerate(zip(words, counts, strict=True)):
        for pair in itertools.pairwise(word):
            pair_counts[pair] += count
            pair_words[pair].add(w_idx)

    heap: list[tuple[int, tuple[str, str]]] = [
        (-count, pair) for pair, count in pair_counts.items() if count > 0
    ]
    heapq.heapify(heap)

    vocab: dict[str, int] = {_EOT_TOKEN: 0, **{b2u[b]: b + 1 for b in range(256)}}
    merges: list[tuple[str, str]] = []
    while len(vocab) < vocab_size and heap:
        neg_count, best = heapq.heappop(heap)
        if pair_counts.get(best, 0) != -neg_count or -neg_count <= 0:
            continue
        a, b = best
        merged = a + b
        vocab[merged] = len(vocab)
        merges.append(best)

        touched: set[tuple[str, str]] = set()
        for w_idx in pair_words.pop(best, ()):
            word = words[w_idx]
            if best not in itertools.pairwise(word):
                continue
            count = counts[w_idx]
            for pair in itertools.pairwise(word):
                pair_counts[pair] -= count
                touched.add(pair)
            new_word: list[str] = []
            i = 0
            while i < len(word):
                if i + 1 < len(word) and word[i] == a and word[i + 1] == b:
                    new_word.append(merged)
                    i += 2
                else:
                    new_word.append(word[i])
                    i += 1
            words[w_idx] = new_word
            for pair in itertools.pairwise(new_word):
                pair_counts[pair] += count
                pair_words[pair].add(w_idx)
                touched.add(pair)
        for pair in touched:
            if pair_counts[pair] > 0:
                heapq.heappush(heap, (-pair_counts[pair], pair))

    tok = Tokenizer(models.BPE(vocab=vocab, merges=merges, byte_level=True))
    tok.pre_tokenizer = pre_tokenizers.Split(
        Regex(_GPT2_SPLIT_PATTERN), behavior="isolated"
    )
    tok.decoder = decoders.ByteLevel()
    # Compile before adding special tokens so raw corpus text matches tiktoken.encode_ordinary.
    ordinary_compiled = tok.compile()
    tok.add_special_tokens([_EOT_TOKEN])
    return tok, ordinary_compiled


@lru_cache(maxsize=1)
def _gpt2_encoding() -> tiktoken.Encoding:
    return tiktoken.get_encoding("gpt2")


def _utf8_bytes(items: list[str]) -> int:
    return sum(len(text.encode("utf-8")) for text in items)


def load_text_file(
    path: Path, val_fraction: float = 0.1
) -> dict[str, dict[str, list[str]]]:
    """Load a UTF-8 text file and split into train/test splits near a newline."""
    validate_float(
        "val_fraction",
        val_fraction,
        min_val=0.0,
        max_val=1.0,
        min_inclusive=False,
        max_inclusive=False,
    )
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


def split_texts(ds: dict[str, Any]) -> tuple[list[str], list[str]]:
    """Extract non-empty train and test/val text lists from a dataset dict."""
    train_items = list(ds["train"]["text"])
    val_items = list(ds["test"]["text"])
    if not any(train_items):
        raise ValueError("Cannot tokenize empty training dataset")
    return train_items, val_items


def _read_split_csv(path: Path) -> list[str]:
    with path.open(encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        cols = reader.fieldnames or []
        col = "text" if "text" in cols else "Text" if "Text" in cols else None
        if col is None:
            raise ValueError(f"Missing 'text' column in {path}")
        return [row[col] for row in reader]


def download(
    download_path: Path, accelerator: Any = None
) -> dict[str, dict[str, list[str]]]:
    """Download or load cached tiny-shakespeare CSV splits (multi-GPU safe)."""
    download_path = Path(download_path)

    def _ensure_files() -> None:
        for split in ("train", "test"):
            dst = download_path / f"{split}.csv"
            if not dst.is_file():
                src = hf_hub_download(
                    repo_id=_DATASET_REPO,
                    filename=f"{split}.csv",
                    repo_type="dataset",
                    revision=_DATASET_REVISION,
                )
                with atomic_path(dst) as tmp:
                    shutil.copyfile(src, tmp)

    if accelerator is not None:
        if accelerator.is_main_process:
            _ensure_files()
        accelerator.wait_for_everyone()
    else:
        _ensure_files()

    return {
        split: {"text": _read_split_csv(download_path / f"{split}.csv")}
        for split in ("train", "test")
    }


def _split_stats(
    train_items: list[str],
    val_items: list[str],
    train_ids: list[int],
    val_ids: list[int],
) -> dict[str, int]:
    return {
        "train_bytes": _utf8_bytes(train_items),
        "val_bytes": _utf8_bytes(val_items),
        "train_tokens": len(train_ids),
        "val_tokens": len(val_ids),
    }


def tokenize_char(
    ds: dict[str, Any],
) -> tuple[dict[str, list[int]], dict[str, Any]]:
    """Character-level tokenize train/val splits and return (tokenized, meta)."""
    train_items, val_items = split_texts(ds)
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
            **_split_stats(train_items, val_items, train_ids, val_ids),
        },
    )


def tokenize_bpe(
    ds: dict[str, Any],
    vocab_size: int = DEFAULT_BPE_VOCAB_SIZE,
) -> tuple[dict[str, list[int]], dict[str, Any], Tokenizer]:
    """Train a byte-level BPE tokenizer and return (tokenized, meta, tokenizer)."""
    train_items, val_items = split_texts(ds)
    tok, ordinary_compiled = _train_byte_bpe(train_items, vocab_size)
    compiled = tok.compile()

    eot_id = compiled.token_to_id(_EOT_TOKEN)
    if eot_id is None:
        raise RuntimeError(f"Missing special token {_EOT_TOKEN!r} after BPE training")

    def encode_split(items: list[str]) -> list[int]:
        ids: list[int] = []
        for encoding in ordinary_compiled.encode_batch(items):
            ids.extend(encoding.ids)
            ids.append(eot_id)
        return ids

    actual_vocab_size = compiled.get_vocab_size()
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
            **_split_stats(train_items, val_items, train_ids, val_ids),
        },
        tok,
    )


def tokenize_gpt2(
    ds: dict[str, Any],
) -> tuple[dict[str, list[int]], dict[str, Any]]:
    """Tokenize train/val splits with GPT-2 BPE (tiktoken) and return (tokenized, meta)."""
    enc = _gpt2_encoding()
    train_items, val_items = split_texts(ds)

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
            **_split_stats(train_items, val_items, train_ids, val_ids),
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
    """Return True when valid tokenized splits and complete meta.json exist on disk."""
    meta = read_json(config.meta_path)
    if meta is None or meta.get("tokenizer") != config.tokenizer:
        return False
    for stat_key in (
        "vocab_size",
        "train_bytes",
        "val_bytes",
        "train_tokens",
        "val_tokens",
    ):
        stat_val = meta.get(stat_key)
        if not is_int(stat_val) or stat_val < 1:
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
            and is_int(meta.get("eot_token_id"))
            and (config.token_dir / _BPE_TOKENIZER_FILE).is_file()
        )
    if config.tokenizer == "char":
        chars = meta.get("chars")
        return isinstance(chars, str) and len(chars) > 0
    return is_int(meta.get("eot_token_id"))


def prepare_tokens(config: TrainConfig, overwrite: bool = False) -> Path:
    """Download/load corpus and tokenize into config.token_dir unless already cached."""
    if not overwrite and tokens_ready(config):
        print(f"Using cached {config.tokenizer} tokens: {config.token_dir}")
        return config.token_dir

    ds: dict[str, Any]
    if config.text_file is not None:
        ds = load_text_file(config.text_file)
    elif config.corpus_id is not None:
        raise FileNotFoundError(
            f"Cached tokens missing for corpus_id={config.corpus_id!r}; pass --text-file to re-tokenize"
        )
    else:
        ds = download(config.download_path)
    bpe_tok: Tokenizer | None = None
    if config.tokenizer == "bpe":
        tokenized, meta, bpe_tok = tokenize_bpe(ds, config.bpe_vocab_size)
    elif config.tokenizer == "gpt2":
        tokenized, meta = tokenize_gpt2(ds)
    else:
        tokenized, meta = tokenize_char(ds)
    save_tokens(config, tokenized, meta, bpe_tok)
    return config.token_dir


def load_tokenizer(meta_path: Path | None = None) -> TextTokenizer:
    """Load a TextTokenizer bundle from meta.json or GPT-2 BPE."""
    if meta_path is not None:
        meta = read_json_dict(meta_path)
        tok_kind = meta.get("tokenizer")
        if tok_kind == "bpe":
            # Fixed filename prevents untrusted meta.json from traversing outside token_dir.
            compiled = Tokenizer.from_file(
                str(meta_path.parent / _BPE_TOKENIZER_FILE)
            ).compile()
            raw_eot = meta.get("eot_token_id")
            eot_id = raw_eot if is_int(raw_eot) else compiled.token_to_id(_EOT_TOKEN)

            def encode_bpe(text: str) -> list[int]:
                return compiled.encode(text).ids

            def decode_bpe(ids: list[int]) -> str:
                return compiled.decode(ids, skip_special_tokens=False)

            return TextTokenizer(
                kind="bpe",
                vocab_size=compiled.get_vocab_size(),
                eot_token_id=eot_id,
                encode=encode_bpe,
                decode=decode_bpe,
            )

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

            return TextTokenizer(
                kind="char",
                vocab_size=len(chars),
                eot_token_id=None,
                encode=encode_char,
                decode=decode_char,
            )

        if tok_kind != "gpt2":
            raise ValueError(f"Unsupported tokenizer {tok_kind!r} in {meta_path}")

    enc = _gpt2_encoding()

    def encode_gpt2(text: str) -> list[int]:
        return enc.encode(text, allowed_special={_EOT_TOKEN})

    return TextTokenizer(
        kind="gpt2",
        vocab_size=enc.n_vocab,
        eot_token_id=enc.eot_token,
        encode=encode_gpt2,
        decode=enc.decode,
    )


def compute_bpb(val_loss: float, meta_path: Path | None) -> float | None:
    """Convert mean cross-entropy val loss (nats/token) into bits-per-byte (BPB)."""
    if not math.isfinite(val_loss) or meta_path is None:
        return None
    meta = read_json(meta_path)
    if meta is None:
        return None
    val_bytes = meta.get("val_bytes")
    val_tokens = meta.get("val_tokens")
    if is_int(val_bytes) and is_int(val_tokens) and val_bytes > 0 and val_tokens > 0:
        return (val_loss / math.log(2.0)) * (val_tokens / val_bytes)
    return None


def resolve_meta_path(
    cfg: TrainConfig,
    data_path: Path | None = None,
) -> Path | None:
    """Return tokenizer meta.json path for cfg, or None for GPT-2 BPE."""
    if cfg.tokenizer == "gpt2":
        return None
    if cfg.meta_path.is_file():
        return cfg.meta_path
    if data_path is not None:
        fallback = data_path / cfg.meta_path.relative_to(cfg.data_path)
        if fallback.is_file():
            return fallback
    return cfg.meta_path
