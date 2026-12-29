from __future__ import annotations

import json
import math
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import patch

import torch
from accelerate import Accelerator
from accelerate.state import AcceleratorState, PartialState
from safetensors.torch import save_file, save_model

_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_ROOT / "src"))

from checkpoint import (
    CheckpointMeta,
    format_leaderboard_rows,
    list_checkpoints,
    load_checkpoint,
    resolve_checkpoint,
)
from hyperparameters import GPT2_VOCAB_SIZE, TrainConfig, write_json_atomic
from model import GPT, Block, GPTConfig, KVCache, RMSNorm
from rl import (
    RLConfig,
    ensure_rl_checkpoint,
    grpo_loss,
    rhyme_key,
    rl_checkpoint_ready,
    score_couplet,
    token_logprobs,
)
from rl import main as rl_main
from sample import SampleConfig, encode_prompt, sample, sample_stream, sample_with_stats
from sample import main as sample_main
from sft import (
    SFTConfig,
    encode_sft_pairs,
    ensure_sft_checkpoint,
    extract_dialogue_pairs,
    load_jsonl_pairs,
    sample_sft_batch,
    sft_checkpoint_ready,
    train_sft,
)
from sft import main as sft_main
from tokenizer import (
    compute_bpb,
    download,
    load_text_file,
    load_tokenizer,
    prepare_tokens,
    resolve_meta_path,
    save_tokens,
    tokenize_bpe,
    tokenize_char,
    tokenize_gpt2,
    tokens_ready,
)
from train import (
    build_accelerator,
    build_pretrain_meta,
    checkpoint_ready,
    ensure_checkpoint,
    get_lr,
    initialize_model,
    save_stage_checkpoint,
    train,
)
from train import main as train_main
from visualize import (
    attention_heatmap_chart,
    format_leaderboard,
    loss_curve_chart,
    next_token_chart,
    rl_metrics_chart,
    token_chips_html,
)

_DS = {
    "train": {
        "text": [
            (
                "First Citizen:\nBefore we proceed any further, hear me speak.\n\n"
                "All:\nSpeak, speak.\n\n"
            )
            * 12
        ]
    },
    "test": {
        "text": [
            (
                "ROMEO:\nWhat light through yonder window breaks?\n\n"
                "JULIET:\nSpeak again, bright angel!\n\n"
            )
            * 10
        ]
    },
}


def _tiny_cfg(tmp: str, **overrides: object) -> TrainConfig:
    defaults: dict[str, object] = {
        "data_path": Path(tmp),
        "block_size": 8,
        "batch_size": 2,
        "gradient_accumulation_steps": 1,
        "n_layer": 1,
        "n_head": 2,
        "n_embd": 16,
        "early_stopping_patience": 0,
        "max_iters": 2,
        "warmup_iters": 1,
        "log_iters": 1,
        "eval_iters": 1,
    }
    defaults.update(overrides)
    return TrainConfig.auto("cpu", **defaults)


def _reset_acc() -> None:
    AcceleratorState._reset_state()
    PartialState._reset_state()


class _BasePipelineTest(unittest.TestCase):
    def tearDown(self) -> None:
        _reset_acc()


class TokenizerTests(_BasePipelineTest):
    def test_tokenizers_ordinary_encoding_cache_and_security(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            bpe_cfg = _tiny_cfg(tmp)
            bpe_512 = _tiny_cfg(tmp, vocab_size=512)
            char_cfg = _tiny_cfg(tmp, tokenizer="char")
            gpt2_cfg = _tiny_cfg(tmp, init_from="gpt2")

            tok_bpe, meta_bpe, obj_bpe = tokenize_bpe(_DS, bpe_cfg.vocab_size)
            save_tokens(bpe_cfg, tok_bpe, meta_bpe, obj_bpe)
            bpe = load_tokenizer(bpe_cfg.meta_path)
            self.assertEqual(bpe.vocab_size, meta_bpe["vocab_size"])
            self.assertEqual(bpe.eot_token_id, meta_bpe["eot_token_id"])
            self.assertEqual(
                bpe.decode(bpe.encode("hello? — <|endoftext|>")),
                "hello? — <|endoftext|>",
            )

            # Raw corpus literal <|endoftext|> encodes as ordinary bytes (only 1 boundary EOT).
            lit_ds = {
                "train": {"text": ["alpha <|endoftext|> beta " * 4]},
                "test": {"text": ["alpha <|endoftext|> beta"]},
            }
            lit_tok, lit_meta, _ = tokenize_bpe(lit_ds, 260)
            self.assertEqual(lit_tok["val"].count(lit_meta["eot_token_id"]), 1)

            with self.assertRaises(ValueError):
                tokenize_bpe(_DS, 256)
            self.assertEqual(tokenize_bpe(_DS, 257)[1]["vocab_size"], 257)

            # Large custom BPE vocab is never misclassified as GPT-2.
            large_bpe = _tiny_cfg(tmp, tokenizer="bpe", vocab_size=GPT2_VOCAB_SIZE)
            self.assertEqual(resolve_meta_path(large_bpe), large_bpe.meta_path)
            self.assertIsNone(resolve_meta_path(gpt2_cfg))

            # Path traversal in meta.json cannot escape token_dir.
            poisoned = {**meta_bpe, "tokenizer_file": "../../etc/passwd"}
            bpe_cfg.meta_path.write_text(json.dumps(poisoned), encoding="utf-8")
            self.assertEqual(
                load_tokenizer(bpe_cfg.meta_path).vocab_size, bpe.vocab_size
            )

            # Legacy meta.json missing BPB stats fails tokens_ready().
            stale = {
                "tokenizer": "bpe",
                "vocab_size": meta_bpe["vocab_size"],
                "bpe_vocab_size": bpe_cfg.vocab_size,
            }
            bpe_cfg.meta_path.write_text(json.dumps(stale), encoding="utf-8")
            self.assertFalse(tokens_ready(bpe_cfg))
            bpe_cfg.meta_path.write_text(json.dumps(meta_bpe), encoding="utf-8")
            self.assertTrue(tokens_ready(bpe_cfg))

            tok_char, meta_char = tokenize_char(_DS)
            save_tokens(char_cfg, tok_char, meta_char)
            char_tok = load_tokenizer(char_cfg.meta_path)
            self.assertEqual(char_tok.vocab_size, meta_char["vocab_size"])
            self.assertIsNone(char_tok.eot_token_id)
            self.assertEqual(char_tok.decode(char_tok.encode("First:")), "First:")
            with self.assertRaises(ValueError):
                char_tok.encode("€")

            tok_gpt2, meta_gpt2 = tokenize_gpt2(_DS)
            self.assertEqual(meta_gpt2["vocab_size"], GPT2_VOCAB_SIZE)
            self.assertGreater(len(tok_gpt2["train"]), 0)
            self.assertEqual(load_tokenizer(None).vocab_size, GPT2_VOCAB_SIZE)

            # CSV download and local cache hit via huggingface_hub.
            csv_dir = tmp_path / "hf_csv"
            csv_dir.mkdir()
            (csv_dir / "train.csv").write_text('Text\n"ROMEO:\nHi"\n', encoding="utf-8")
            (csv_dir / "test.csv").write_text('Text\n"JULIET:\nLo"\n', encoding="utf-8")
            with patch(
                "tokenizer.hf_hub_download",
                side_effect=lambda **kw: str(csv_dir / kw["filename"]),
            ) as mock_hf:
                dl1 = download(bpe_cfg.download_path)
                dl2 = download(bpe_cfg.download_path)
                self.assertEqual(mock_hf.call_count, 2)
                self.assertEqual(dl1, dl2)
                self.assertEqual(dl1["train"]["text"], ["ROMEO:\nHi"])

            # Cache hits, isolation, overwrite, and corruption checks.
            with patch("tokenizer.download", return_value=_DS) as mock_dl:
                prepare_tokens(bpe_cfg)
                self.assertEqual(mock_dl.call_count, 0)
                prepare_tokens(bpe_512)
                prepare_tokens(gpt2_cfg)
                self.assertEqual(mock_dl.call_count, 2)
                self.assertTrue(tokens_ready(bpe_512))
                self.assertTrue(tokens_ready(gpt2_cfg))

                (bpe_cfg.token_dir / "tokenizer.json").unlink()
                self.assertFalse(tokens_ready(bpe_cfg))
                prepare_tokens(bpe_cfg)
                bpe_cfg.train_path.write_bytes(b"corrupt")
                self.assertFalse(tokens_ready(bpe_cfg))
                prepare_tokens(bpe_cfg)
                prepare_tokens(char_cfg, overwrite=True)
                self.assertEqual(mock_dl.call_count, 5)

            char_cfg.meta_path.write_text('{"tokenizer": "evil"}', encoding="utf-8")
            self.assertFalse(tokens_ready(char_cfg))
            with self.assertRaises(ValueError):
                load_tokenizer(char_cfg.meta_path)

    def test_text_file_splitting_and_bpb(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            corpus = tmp_path / "my_book.txt"
            corpus.write_text(
                (
                    "ROMEO:\nO, she doth teach the torches to burn bright!\n"
                    "JULIET:\nGood night, good night! Parting is such sweet sorrow.\n"
                )
                * 20,
                encoding="utf-8",
            )
            split_ds = load_text_file(corpus)
            self.assertTrue(split_ds["train"]["text"][0].endswith("\n"))

            empty_file = tmp_path / "empty.txt"
            empty_file.write_text("   \n", encoding="utf-8")
            with self.assertRaises(ValueError):
                load_text_file(empty_file)

            cfg = _tiny_cfg(tmp, text_file=corpus)
            prepare_tokens(cfg)
            meta = json.loads(cfg.meta_path.read_text(encoding="utf-8"))
            expected_bpb = (4.0 / math.log(2.0)) * (
                meta["val_tokens"] / meta["val_bytes"]
            )
            self.assertAlmostEqual(
                compute_bpb(4.0, cfg.meta_path) or 0.0, expected_bpb, places=6
            )
            with self.assertRaises(FileNotFoundError):
                prepare_tokens(_tiny_cfg(tmp, corpus_id="deleted-1234567890ab"))


class ConfigAndCheckpointTests(_BasePipelineTest):
    def test_presets_validation_and_checkpoint_security(self) -> None:
        cpu = TrainConfig.auto("cpu", max_iters=200, learning_rate=5e-4)
        self.assertEqual(
            (
                cpu.arch,
                cpu.mixed_precision,
                cpu.compile_mode,
                cpu.early_stopping_patience,
            ),
            ("modern", "no", "default", 4),
        )
        self.assertEqual(cpu.lr_decay_iters, 200)
        self.assertAlmostEqual(cpu.min_lr, 5e-5)
        self.assertEqual(TrainConfig.auto("mps").device, "mps")

        # All CUDA tiers preserve an identical total token budget in optimizer-step mode.
        token_budgets: list[int] = []
        for vram_gb, exp_bs, exp_acc, exp_iters, exp_b2 in (
            (8, 32, 2, 1500, 0.99),
            (16, 64, 1, 1500, 0.99),
            (48, 128, 1, 750, 0.95),
        ):
            props = SimpleNamespace(total_memory=vram_gb * 1024**3)
            with (
                patch("torch.cuda.is_available", return_value=True),
                patch("torch.cuda.current_device", return_value=0),
                patch("torch.cuda.get_device_properties", return_value=props),
                patch("torch.cuda.is_bf16_supported", return_value=True),
            ):
                cuda_cfg = TrainConfig.auto("cuda")
                self.assertEqual(
                    (
                        cuda_cfg.batch_size,
                        cuda_cfg.gradient_accumulation_steps,
                        cuda_cfg.max_iters,
                        cuda_cfg.lr_decay_iters,
                        cuda_cfg.beta2,
                        cuda_cfg.mixed_precision,
                        cuda_cfg.compile_mode,
                        cuda_cfg.early_stopping_patience,
                    ),
                    (
                        exp_bs,
                        exp_acc,
                        exp_iters,
                        exp_iters,
                        exp_b2,
                        "bf16",
                        "reduce-overhead",
                        4,
                    ),
                )
                token_budgets.append(
                    cuda_cfg.batch_size
                    * cuda_cfg.gradient_accumulation_steps
                    * cuda_cfg.block_size
                    * cuda_cfg.max_iters
                )
        self.assertEqual(len(set(token_budgets)), 1)

        self.assertLess(
            get_lr(
                0,
                learning_rate=cpu.learning_rate,
                min_lr=cpu.min_lr,
                warmup_iters=cpu.warmup_iters,
                lr_decay_iters=cpu.lr_decay_iters,
            ),
            cpu.learning_rate,
        )
        self.assertAlmostEqual(
            get_lr(
                cpu.warmup_iters - 1,
                learning_rate=cpu.learning_rate,
                min_lr=cpu.min_lr,
                warmup_iters=cpu.warmup_iters,
                lr_decay_iters=cpu.lr_decay_iters,
            ),
            cpu.learning_rate,
        )
        self.assertEqual(
            get_lr(
                cpu.lr_decay_iters,
                learning_rate=cpu.learning_rate,
                min_lr=cpu.min_lr,
                warmup_iters=cpu.warmup_iters,
                lr_decay_iters=cpu.lr_decay_iters,
            ),
            cpu.min_lr,
        )
        self.assertEqual(
            get_lr(
                5,
                learning_rate=cpu.learning_rate,
                min_lr=cpu.min_lr,
                warmup_iters=0,
                lr_decay_iters=0,
            ),
            cpu.learning_rate,
        )

        with tempfile.TemporaryDirectory() as t1, tempfile.TemporaryDirectory() as t2:
            a = TrainConfig.auto("cpu", data_path=Path(t1))
            b = TrainConfig.auto(
                "cpu", data_path=Path(t2), log_iters=5, eval_iters=2, compile=True
            )
            self.assertEqual(a.fingerprint(), b.fingerprint())
            self.assertEqual(a.checkpoint_name, b.checkpoint_name)
            self.assertNotEqual(
                TrainConfig.auto("cpu", data_path=Path(t1), arch="gpt2").checkpoint_dir,
                a.checkpoint_dir,
            )
            self.assertNotEqual(
                TrainConfig.auto(
                    "cpu", data_path=Path(t1), vocab_size=512
                ).checkpoint_dir,
                a.checkpoint_dir,
            )

            gpt2_direct = TrainConfig(init_from="gpt2")
            self.assertEqual(
                (gpt2_direct.arch, gpt2_direct.tokenizer), ("gpt2", "gpt2")
            )

            injected = CheckpointMeta.from_dict(
                {
                    "stage": "pretrain",
                    "fingerprint": "abc123",
                    "init_from": "scratch",
                    "tokenizer": "bpe",
                    "token_vocab_size": 1024,
                    "model": {
                        "block_size": 8,
                        "vocab_size": 1024,
                        "n_layer": 1,
                        "n_head": 2,
                        "n_embd": 8,
                        "dropout": 0.0,
                        "bias": False,
                        "arch": "modern",
                    },
                    "num_params": 100,
                    "config": {
                        "data_path": "/etc",
                        "text_file": "/etc/passwd",
                        "max_iters": 2,
                    },
                }
            )
            self.assertNotIn("data_path", injected.config)
            self.assertNotIn("text_file", injected.config)
            with self.assertRaises(ValueError):
                write_json_atomic(Path(t1) / "nan.json", {"val": float("nan")})
            with self.assertRaises(FileNotFoundError):
                resolve_checkpoint(Path("../escape"), Path(t1))

        for bad_id in ("../escape", "..", "a/b", "bad id"):
            with self.assertRaises(ValueError):
                TrainConfig(corpus_id=bad_id)

        bad_cases: tuple[dict[str, Any], ...] = (
            {"arch": "unknown"},
            {"compile_mode": "turbo"},
            {"tokenizer": "unknown"},
            {"vocab_size": 100},
            {"n_embd": 12, "n_head": 4, "arch": "modern"},
            {"device": "mps", "mixed_precision": "fp16"},
            {"batch_size": True},
            {"learning_rate": 1e-4, "min_lr": 1e-3},
            {"weight_decay": -0.1},
            {"weight_decay": float("nan")},
            {"grad_clip": float("inf")},
        )
        for bad in bad_cases:
            with self.assertRaises(ValueError):
                TrainConfig(**bad)
        with self.assertRaises(ValueError):
            TrainConfig.auto("cpu", vocab_size=100)
        bad_sample: tuple[dict[str, Any], ...] = (
            {"top_k": 0},
            {"temperature": -0.5},
            {"temperature": float("nan")},
            {"temperature": float("inf")},
            {"top_p": 0.0},
            {"top_p": 1.2},
            {"top_p": float("nan")},
        )
        for bad_s in bad_sample:
            with self.assertRaises(ValueError):
                SampleConfig(**bad_s)
        with self.assertRaises(ValueError):
            SFTConfig(init_from="x", learning_rate=float("nan"))
        with self.assertRaises(ValueError):
            RLConfig(init_from="x", kl_coef=float("inf"))
        with self.assertRaises(ValueError):
            RLConfig(init_from="x", prompts_per_step=0)
        with self.assertRaises(ValueError):
            load_jsonl_pairs(Path("unused.jsonl"), val_fraction=float("nan"))


class ModelGenerationTests(_BasePipelineTest):
    def test_archs_kv_cache_logits_from_generate_inspect_and_pretrained(self) -> None:
        for arch in ("modern", "gpt2"):
            model = GPT(
                GPTConfig(
                    block_size=8,
                    vocab_size=16,
                    n_layer=2,
                    n_head=2,
                    n_embd=8,
                    arch=arch,
                )
            )
            model.eval()
            block0 = model.transformer.h[0]
            assert isinstance(block0, Block)
            self.assertIsInstance(
                block0.ln_1, RMSNorm if arch == "modern" else torch.nn.LayerNorm
            )

            idx = torch.randint(0, 10, (1, 3))
            logits_none, loss = model(
                idx, torch.randint(0, 16, (1, 3)), return_logits=False
            )
            self.assertIsNone(logits_none)
            assert loss is not None

            # KV cache prefill + decode matches uncached forward logits.
            full_idx = torch.randint(0, 16, (2, 6))
            uncached, _ = model(full_idx)
            cache = KVCache(2, 8)
            model(full_idx[:, :4], pos_offset=0, kv_cache=cache)
            model(full_idx[:, 4:5], pos_offset=4, kv_cache=cache)
            cached, _ = model(full_idx[:, 5:6], pos_offset=5, kv_cache=cache)
            assert uncached is not None and cached is not None
            self.assertTrue(torch.allclose(uncached, cached, atol=1e-4))

            # logits_from matches sliced full logits and rejects out-of-range indices.
            full_logits, _ = model(full_idx, logits_from=0)
            tail_logits, _ = model(full_idx, logits_from=3)
            assert full_logits is not None and tail_logits is not None
            self.assertTrue(
                torch.allclose(full_logits[:, 3:, :], tail_logits, atol=1e-5)
            )
            with self.assertRaises(ValueError):
                model(full_idx, logits_from=full_idx.size(1))

            # Sliding window past block_size + valid_vocab_size + top_p + seeded stream parity.
            out = model.generate(idx, max_new_tokens=9, top_k=4, valid_vocab_size=10)
            self.assertEqual(out.shape, (1, 12))
            self.assertTrue(bool((out[:, 3:] < 10).all()))

            gen_out = model.generate(
                idx, max_new_tokens=5, temperature=0.8, top_k=6, top_p=0.9, seed=123
            )
            stream_tokens = [
                int(t.item())
                for t in model.generate_stream(
                    idx, max_new_tokens=5, temperature=0.8, top_k=6, top_p=0.9, seed=123
                )
            ]
            self.assertEqual(gen_out[0, 3:].tolist(), stream_tokens)
            self.assertEqual(
                model.generate(idx, max_new_tokens=3, top_p=1e-6, seed=7).shape, (1, 6)
            )

            greedy_a = model.generate(idx, max_new_tokens=4, temperature=0.0)
            greedy_b = model.generate(idx, max_new_tokens=4, temperature=0.0)
            self.assertTrue(torch.equal(greedy_a, greedy_b))

            info = model.inspect(idx, temperature=0.0, top_n=5, valid_vocab_size=10)
            self.assertEqual(len(info["top_tokens"]), 1)
            self.assertAlmostEqual(info["top_tokens"][0][1], 1.0, places=5)
            attn0 = info["attentions"][0]
            self.assertEqual(attn0.shape, (2, 3, 3))
            self.assertTrue(
                torch.allclose(attn0.sum(dim=-1), torch.ones(2, 3), atol=1e-5)
            )
            self.assertEqual(float(torch.triu(attn0[0], diagonal=1).abs().max()), 0.0)

            model.crop_block_size(4)
            self.assertEqual(model.config.block_size, 4)
            if model.transformer.wpe is not None:
                self.assertEqual(model.transformer.wpe.num_embeddings, 4)
                self.assertEqual(
                    model.transformer.wpe.weight.untyped_storage().size(), 4 * 8 * 4
                )

            for fn in (
                lambda m=model, i=idx: m.generate(i, 1, temperature=-0.1),
                lambda m=model, i=idx: m.generate(i, 1, temperature=float("nan")),
                lambda m=model, i=idx: m.generate(i, True),
                lambda m=model, i=idx: m.generate(i, 1, top_k=0),
                lambda m=model, i=idx: m.generate(i, 1, top_p=0.0),
                lambda m=model, i=idx: m(i, pos_offset=-1),
                lambda m=model: m(torch.randint(0, 16, (1, 5))),
            ):
                with self.assertRaises(ValueError):
                    fn()

        # stop_token_id halts bsz=1 cleanly without EOT and bsz>1 with EOT emitted for every row.
        m_stop = GPT(
            GPTConfig(block_size=8, vocab_size=16, n_layer=1, n_head=2, n_embd=8)
        )
        idx = torch.randint(0, 10, (1, 3))
        step_calls = 0

        def fake_forward(x: torch.Tensor, **kwargs: Any):
            nonlocal step_calls
            logits = torch.full((x.size(0), 1, 16), -50.0)
            if x.size(0) == 1:
                logits[:, 0, 2 if step_calls == 0 else 0] = 50.0
            elif step_calls == 0:
                logits[0, 0, 0] = 50.0
                logits[1, 0, 3] = 50.0
            else:
                logits[:, 0, 0] = 50.0
            step_calls += 1
            return logits, None

        with patch.object(m_stop, "forward", side_effect=fake_forward):
            self.assertEqual(
                m_stop.generate(
                    idx, max_new_tokens=5, temperature=0.0, stop_token_id=0
                )[0, 3:].tolist(),
                [2],
            )
            step_calls = 0
            out_batch = m_stop.generate(
                idx.expand(2, -1), max_new_tokens=5, temperature=0.0, stop_token_id=0
            )
            self.assertEqual(out_batch[0, 3:].tolist(), [0, 0])
            self.assertEqual(out_batch[1, 3:].tolist(), [3, 0])

        # Pretrained Conv1D transpose + vocab padding zeroing + tied weights.
        tiny_spec = {"gpt2": {"n_layer": 1, "n_head": 2, "n_embd": 8}}
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch("model.PRETRAINED_CONFIGS", tiny_spec),
        ):
            ref = GPT(
                GPTConfig(
                    block_size=1024,
                    vocab_size=GPT2_VOCAB_SIZE,
                    n_layer=1,
                    n_head=2,
                    n_embd=8,
                    bias=True,
                    arch="gpt2",
                )
            )
            conv_keys = (".c_attn.weight", ".c_proj.weight", ".c_fc.weight")
            raw_sd = {
                k.removeprefix("transformer."): (
                    v.t().contiguous() if k.endswith(conv_keys) else v.clone()
                )
                for k, v in ref.state_dict().items()
                if k != "lm_head.weight"
            }
            raw_sd["h.0.attn.bias"] = torch.tril(torch.ones(1, 1, 1024, 1024))
            weights_path = Path(tmp) / "model.safetensors"
            save_file(raw_sd, str(weights_path))

            loaded = GPT.from_pretrained("gpt2", weights_path=weights_path)
            self.assertEqual(
                (loaded.config.arch, loaded.config.vocab_size), ("gpt2", 50304)
            )
            self.assertTrue(
                torch.equal(
                    loaded.transformer.wte.weight[:GPT2_VOCAB_SIZE],
                    raw_sd["wte.weight"],
                )
            )
            self.assertTrue(
                bool((loaded.transformer.wte.weight[GPT2_VOCAB_SIZE:] == 0).all())
            )
            self.assertIs(loaded.transformer.wte.weight, loaded.lm_head.weight)


class PretrainTests(_BasePipelineTest):
    def test_optimizer_step_grad_accum_early_stopping_and_resume(self) -> None:
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch("tokenizer.download", return_value=_DS),
        ):
            tmp_path = Path(tmp)
            cfg = _tiny_cfg(
                tmp,
                max_iters=4,
                gradient_accumulation_steps=2,
                log_iters=2,
                eval_iters=2,
            )
            prepare_tokens(cfg)

            ckpt_dir = ensure_checkpoint(cfg)
            self.assertEqual(ckpt_dir, cfg.checkpoint_dir)
            self.assertTrue(checkpoint_ready(cfg))

            # Optimizer-step semantics guarantee non-zero grad_norm on step 0 even when grad_accum > 1.
            saved_cfg = json.loads(
                (ckpt_dir / "config.json").read_text(encoding="utf-8")
            )
            self.assertNotIn("data_path", saved_cfg["config"])
            self.assertGreater(saved_cfg["history"][0]["grad_norm"], 0.0)
            ckpt_meta, loaded_model = load_checkpoint(ckpt_dir, device="cpu")
            self.assertEqual(ckpt_meta.stage, "pretrain")
            self.assertEqual(ckpt_meta.model.vocab_size, loaded_model.config.vocab_size)

            # Non-training fields hit cache; training fields isolate; corrupt rebuilds.
            same_cfg = _tiny_cfg(
                tmp,
                max_iters=4,
                gradient_accumulation_steps=2,
                log_iters=99,
                eval_iters=2,
            )
            with patch("train.train") as mock_train:
                self.assertEqual(ensure_checkpoint(same_cfg), ckpt_dir)
                mock_train.assert_not_called()

            _reset_acc()
            self.assertNotEqual(
                ensure_checkpoint(_tiny_cfg(tmp, max_iters=3)), ckpt_dir
            )

            (ckpt_dir / "model.safetensors").write_bytes(b"bad")
            self.assertFalse(checkpoint_ready(cfg))
            _reset_acc()
            ensure_checkpoint(cfg)
            self.assertTrue(checkpoint_ready(cfg))

            # CPU-backed TokenBatcher fallback + smaller-context resume + tokenizer guard + early stopping.
            with patch("train._MAX_DEVICE_TOKENS_BYTES", 1):
                _reset_acc()
                _, _, cpu_losses = train(_tiny_cfg(tmp, max_iters=2))
                self.assertIn("val", cpu_losses)

            _reset_acc()
            _, resumed_m, resumed_losses = train(
                _tiny_cfg(tmp, block_size=16, init_from=str(ckpt_dir), max_iters=2)
            )
            self.assertIn("val", resumed_losses)
            assert isinstance(resumed_m, GPT)
            self.assertEqual(resumed_m.config.block_size, 8)
            with self.assertRaises(ValueError):
                initialize_model(
                    TrainConfig(
                        data_path=tmp_path, init_from=str(ckpt_dir), tokenizer="char"
                    )
                )

            _reset_acc()
            es_cfg = _tiny_cfg(
                tmp, max_iters=10, log_iters=2, early_stopping_patience=1
            )
            eval_seq = iter(
                [
                    {"train": 5.0, "val": 5.0},
                    {"train": 4.5, "val": 4.0},
                    {"train": 4.2, "val": 4.3},
                ]
            )
            with patch(
                "train.estimate_loss", side_effect=lambda *a, **k: next(eval_seq)
            ):
                _, _, es_losses = train(
                    es_cfg, accelerator=Accelerator(cpu=True, mixed_precision="no")
                )
            self.assertEqual(es_losses["val"], 4.0)

            # Weight inspection overrides stale config.json arch.
            legacy_dir = tmp_path / "legacy_gpt2"
            legacy_dir.mkdir()
            save_model(
                GPT(
                    GPTConfig(
                        block_size=8,
                        vocab_size=64,
                        n_layer=1,
                        n_head=2,
                        n_embd=8,
                        bias=False,
                        arch="gpt2",
                    )
                ),
                str(legacy_dir / "model.safetensors"),
            )
            (legacy_dir / "config.json").write_text(
                json.dumps(
                    {
                        "stage": "pretrain",
                        "fingerprint": "legacy123",
                        "init_from": "scratch",
                        "tokenizer": "char",
                        "model": {
                            "block_size": 8,
                            "vocab_size": 64,
                            "n_layer": 1,
                            "n_head": 2,
                            "n_embd": 8,
                            "dropout": 0.0,
                            "bias": False,
                            "arch": "modern",
                        },
                        "num_params": 100,
                        "config": {"max_iters": 2},
                    }
                ),
                encoding="utf-8",
            )
            auto_cfg = TrainConfig.auto(
                "cpu", data_path=tmp_path, init_from=str(legacy_dir)
            )
            self.assertEqual(auto_cfg.arch, "gpt2")
            self.assertEqual(load_checkpoint(legacy_dir)[1].config.arch, "gpt2")
            self.assertEqual(initialize_model(auto_cfg)[0].config.arch, "gpt2")

    def test_train_cli_and_custom_text_file_leaderboard(self) -> None:
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch("tokenizer.download", return_value=_DS),
        ):
            tmp_path = Path(tmp)
            cuda_cfg = TrainConfig.auto("cuda", data_path=tmp_path)
            cuda_acc = build_accelerator(
                device=cuda_cfg.device,
                mixed_precision=cuda_cfg.mixed_precision,
                gradient_accumulation_steps=cuda_cfg.gradient_accumulation_steps,
                compile_model=cuda_cfg.compile,
                compile_mode=cuda_cfg.compile_mode,
            )
            assert cuda_acc.state.dynamo_plugin is not None
            self.assertEqual(cuda_acc.state.dynamo_plugin.mode, "reduce-overhead")

            for extra_args, exp in (
                ([], ("modern", "bpe", 1024)),
                (["--vocab-size", "512"], ("modern", "bpe", 512)),
                (["--tokenizer", "char"], ("modern", "char", 1024)),
                (["--init-from", "gpt2"], ("gpt2", "gpt2", 50304)),
                (
                    [
                        "--arch",
                        "gpt2",
                        "--batch-size",
                        "4",
                        "--grad-accum",
                        "1",
                        "--block-size",
                        "32",
                        "--lr",
                        "5e-4",
                        "--no-compile",
                        "--early-stopping",
                        "2",
                    ],
                    ("gpt2", "bpe", 1024),
                ),
            ):
                _reset_acc()
                argv = [
                    "src/train.py",
                    "--device",
                    "cpu",
                    "--max-iters",
                    "2",
                    "--data-path",
                    tmp,
                    *extra_args,
                ]
                with (
                    patch.object(sys, "argv", argv),
                    patch("train.ensure_checkpoint") as mock_ensure,
                ):
                    train_main()
                    c = mock_ensure.call_args.args[0]
                    self.assertEqual((c.arch, c.tokenizer, c.vocab_size), exp)

            with (
                patch.object(
                    sys,
                    "argv",
                    ["src/train.py", "--init-from", str(tmp_path / "missing")],
                ),
                self.assertRaises(SystemExit),
            ):
                train_main()

            corpus = tmp_path / "my_book.txt"
            corpus.write_text(
                (
                    "ROMEO:\nO, she doth teach the torches to burn bright!\n"
                    "JULIET:\nGood night, good night! Parting is such sweet sorrow.\n"
                )
                * 20,
                encoding="utf-8",
            )
            _reset_acc()
            argv = [
                "src/train.py",
                "--device",
                "cpu",
                "--data-path",
                tmp,
                "--text-file",
                str(corpus),
                "--block-size",
                "8",
                "--batch-size",
                "2",
                "--grad-accum",
                "1",
                "--max-iters",
                "3",
                "--log-iters",
                "1",
                "--eval-iters",
                "1",
            ]
            with patch.object(sys, "argv", argv):
                train_main()

            cfg = TrainConfig.auto(
                "cpu",
                data_path=tmp_path,
                text_file=corpus,
                block_size=8,
                batch_size=2,
                gradient_accumulation_steps=1,
                max_iters=3,
                log_iters=1,
                eval_iters=1,
            )
            assert cfg.corpus_id is not None
            self.assertIn(cfg.corpus_id, cfg.token_dir.parts)
            self.assertTrue(checkpoint_ready(cfg))

            saved_cfg = json.loads(
                (cfg.checkpoint_dir / "config.json").read_text(encoding="utf-8")
            )
            self.assertNotIn("text_file", saved_cfg["config"])
            self.assertNotIn("data_path", saved_cfg["config"])
            self.assertIsInstance(saved_cfg["num_params"], int)
            self.assertEqual(len(saved_cfg["history"]), 3)
            self.assertIn("val_bpb", saved_cfg["losses"])

            cont_cfg = TrainConfig.auto(
                "cpu", data_path=tmp_path, init_from=str(cfg.checkpoint_dir)
            )
            self.assertEqual(cont_cfg.corpus_id, cfg.corpus_id)
            corpus.write_text(
                corpus.read_text(encoding="utf-8") + "Extra line.\n", encoding="utf-8"
            )
            self.assertNotEqual(
                _tiny_cfg(tmp, text_file=corpus).corpus_id, cfg.corpus_id
            )

            _reset_acc()
            char_cfg = _tiny_cfg(tmp, tokenizer="char", max_iters=2, log_iters=1)
            prepare_tokens(char_cfg)
            self.assertIsNone(load_tokenizer(char_cfg.meta_path).eot_token_id)
            acc, m, _ = train(char_cfg)
            unwrapped_m = acc.unwrap_model(m, keep_torch_compile=False)
            assert isinstance(unwrapped_m, GPT)
            save_stage_checkpoint(
                acc,
                m,
                char_cfg.checkpoint_dir,
                build_pretrain_meta(
                    char_cfg,
                    unwrapped_m,
                    losses={
                        "train": 1.0,
                        "val": 0.5,
                        "val_bpb": compute_bpb(0.5, char_cfg.meta_path) or 0.5,
                    },
                ),
            )
            (tmp_path / "checkpoints" / "broken").mkdir(parents=True)

            runs = list_checkpoints(tmp_path)
            self.assertEqual(
                [r["name"] for r in runs],
                [char_cfg.checkpoint_name, cfg.checkpoint_name],
            )
            self.assertEqual(runs[1]["corpus"], cfg.corpus_id)


class PostTrainTests(_BasePipelineTest):
    def test_sft_rl_math_and_full_3_stage_pipeline(self) -> None:
        splits = extract_dialogue_pairs(_DS)
        self.assertGreaterEqual(len(splits["train"]), 3)
        self.assertTrue(splits["train"][0][0].endswith("All:\n"))

        encoded = encode_sft_pairs(
            [("A:\nhi\n\nB:\n", "yo"), ("A:\nhello there\n\nB:\n", "ok")],
            lambda s: [ord(c) for c in s],
            eot_id=0,
            block_size=32,
        )
        bx, by = sample_sft_batch(
            encoded, batch_size=2, pad_id=0, device=torch.device("cpu")
        )
        self.assertEqual(bx.shape, by.shape)
        self.assertTrue(bool((by[:, :3] == -1).all()))
        self.assertTrue(bool((by != -1).any()))

        # Couplet rubric + GRPO loss math + completion-only token_logprobs.
        self.assertEqual(rhyme_key("night"), rhyme_key("light"))
        self.assertNotEqual(rhyme_key("speak"), rhyme_key("sword"))
        perfect = score_couplet(
            "O gentle love, look upon this starry night,\nThy noble words bring forth a golden light.",
            stopped_cleanly=True,
        )
        self.assertAlmostEqual(perfect["reward"], 1.0, places=5)
        self.assertEqual(
            (perfect["clean_stop"], perfect["two_line"], perfect["rhyme"]),
            (1.0, 1.0, 1.0),
        )
        self.assertEqual(
            score_couplet(
                "O gentle love, look upon this bright day,\nAnd let thy heart enjoy the happy day.",
                True,
            )["rhyme"],
            0.0,
        )
        self.assertLess(
            score_couplet(
                "O gentle love, look upon this starry night,\nJULIET:\nThy noble words bring forth a golden light.",
                True,
            )["reward"],
            perfect["reward"],
        )
        self.assertLess(
            score_couplet(
                "one two three one two three night\none two three one two three light",
                False,
            )["reward"],
            0.7,
        )

        pol = torch.tensor([[-1.0, -2.0], [-1.5, -1.5]], requires_grad=True)
        ref = pol.detach().clone()
        mask = torch.ones((2, 2), dtype=torch.bool)
        loss_tie, kl_tie = grpo_loss(
            pol, ref, mask, torch.tensor([0.5, 0.5]), kl_coef=0.05
        )
        self.assertAlmostEqual(kl_tie, 0.0, places=6)
        self.assertTrue(torch.isfinite(loss_tie))
        loss_zero, _ = grpo_loss(pol, ref, mask, torch.tensor([0.5, 0.5]), kl_coef=0.0)
        loss_zero.backward()
        assert pol.grad is not None
        self.assertTrue(torch.equal(pol.grad, torch.zeros_like(pol)))
        pol.grad.zero_()
        loss_pg, _ = grpo_loss(pol, ref, mask, torch.tensor([1.0, 0.0]), kl_coef=0.0)
        loss_pg.backward()
        assert pol.grad is not None
        self.assertTrue(bool((pol.grad[0] < 0).all()) and bool((pol.grad[1] > 0).all()))

        tiny_m = GPT(
            GPTConfig(block_size=12, vocab_size=16, n_layer=1, n_head=2, n_embd=8)
        )
        tiny_m.eval()
        x_lp = torch.randint(0, 10, (2, 4))
        y_lp = torch.randint(0, 10, (2, 4))
        lp = token_logprobs(tiny_m, x_lp, y_lp, valid_vocab_size=10)
        self.assertEqual(lp.shape, (2, 4))
        self.assertTrue(bool((lp <= 0).all()))
        lp_tail = token_logprobs(tiny_m, x_lp, y_lp, valid_vocab_size=10, start_pos=2)
        self.assertTrue(torch.allclose(lp[:, 2:], lp_tail, atol=1e-5))

        with (
            tempfile.TemporaryDirectory() as tmp,
            patch("tokenizer.download", return_value=_DS),
            patch("sft.download", return_value=_DS),
            patch("rl.download", return_value=_DS),
        ):
            tmp_path = Path(tmp)
            char_cfg = _tiny_cfg(tmp, tokenizer="char")
            prepare_tokens(char_cfg)
            char_ckpt = ensure_checkpoint(char_cfg)
            with self.assertRaises(ValueError):
                ensure_sft_checkpoint(
                    SFTConfig(
                        init_from=str(char_ckpt),
                        data_path=tmp_path,
                        device="cpu",
                        max_iters=2,
                        log_iters=1,
                        eval_iters=1,
                        batch_size=2,
                    )
                )
            with self.assertRaises(ValueError):
                ensure_rl_checkpoint(
                    RLConfig(
                        init_from=str(char_ckpt),
                        data_path=tmp_path,
                        device="cpu",
                        max_iters=2,
                        prompts_per_step=1,
                        group_size=2,
                        max_new_tokens=4,
                        log_iters=1,
                        eval_prompts=1,
                    )
                )

            _reset_acc()
            base_cfg = _tiny_cfg(tmp, block_size=24)
            prepare_tokens(base_cfg)
            base_ckpt = ensure_checkpoint(base_cfg)

            # Stage 2 SFT + low-LR default min_lr + early stopping + JSONL CLI.
            low_lr_sft = SFTConfig(
                init_from=str(base_ckpt),
                data_path=tmp_path,
                device="cpu",
                learning_rate=1e-5,
            )
            self.assertAlmostEqual(low_lr_sft.min_lr or 0.0, 1e-6)

            sft_cfg = SFTConfig(
                init_from=str(base_ckpt),
                data_path=tmp_path,
                device="cpu",
                max_iters=3,
                warmup_iters=1,
                batch_size=2,
                log_iters=1,
                eval_iters=1,
                eval_samples=2,
            )
            _reset_acc()
            sft_ckpt = ensure_sft_checkpoint(sft_cfg)
            self.assertTrue(sft_checkpoint_ready(sft_cfg))
            with patch("sft.train_sft") as mock_sft:
                self.assertEqual(ensure_sft_checkpoint(sft_cfg), sft_ckpt)
                mock_sft.assert_not_called()

            saved_sft = json.loads(
                (sft_ckpt / "config.json").read_text(encoding="utf-8")
            )
            self.assertEqual(saved_sft["stage"], "sft")
            self.assertNotIn("data_path", saved_sft["config"])
            self.assertNotIn("compile_mode", saved_sft["config"])
            self.assertIn("clean_stop_rate", saved_sft["metrics"])
            self.assertEqual(len(saved_sft["history"]), 3)
            self.assertNotIn("clean_stop_rate", saved_sft["history"][1])

            # SFT early stopping restores best val loss.
            _reset_acc()
            sft_es_cfg = SFTConfig(
                init_from=str(base_ckpt),
                data_path=tmp_path,
                device="cpu",
                max_iters=6,
                batch_size=2,
                log_iters=1,
                eval_iters=1,
                eval_samples=1,
                early_stopping_patience=1,
            )
            sft_losses_seq = iter([5.0, 5.0, 4.5, 4.0, 4.2, 4.4])
            with patch(
                "sft.evaluate_loss", side_effect=lambda *a, **k: next(sft_losses_seq)
            ):
                _, _, _, es_losses, _, _ = train_sft(
                    sft_es_cfg, accelerator=Accelerator(cpu=True, mixed_precision="no")
                )
            self.assertEqual(es_losses["val"], 4.0)

            jsonl_path = tmp_path / "chat.jsonl"
            jsonl_path.write_text(
                "\n".join(
                    json.dumps(
                        {"prompt": f"User: Hi {i}\nBot:", "response": f"Hail {i}"}
                    )
                    for i in range(6)
                ),
                encoding="utf-8",
            )
            parsed = load_jsonl_pairs(jsonl_path)
            self.assertEqual(len(parsed["train"]) + len(parsed["val"]), 6)

            _reset_acc()
            sft_argv = f"src/sft.py --init-from {base_ckpt} --data {jsonl_path} --data-path {tmp} --device cpu --max-iters 2 --batch-size 2 --log-iters 1 --eval-iters 1 --eval-samples 1".split()
            with patch.object(sys, "argv", sft_argv):
                sft_main()

            # Stage 3 RL + multi-prompt mini-batching + cache hit + CLI.
            rl_cfg = RLConfig(
                init_from=str(sft_ckpt),
                data_path=tmp_path,
                device="cpu",
                max_iters=3,
                prompts_per_step=2,
                group_size=2,
                max_new_tokens=6,
                log_iters=1,
                eval_prompts=2,
            )
            _reset_acc()
            rl_ckpt = ensure_rl_checkpoint(rl_cfg)
            self.assertTrue(rl_checkpoint_ready(rl_cfg))
            with patch("rl.train_rl") as mock_rl:
                self.assertEqual(ensure_rl_checkpoint(rl_cfg), rl_ckpt)
                mock_rl.assert_not_called()

            saved_rl = json.loads((rl_ckpt / "config.json").read_text(encoding="utf-8"))
            self.assertEqual(saved_rl["stage"], "rl")
            self.assertEqual(saved_rl["config"]["prompts_per_step"], 2)
            self.assertNotIn("early_stopping_patience", saved_rl["config"])
            self.assertIn("reward", saved_rl["metrics"])
            self.assertEqual(len(saved_rl["history"]), 3)

            _reset_acc()
            rl_argv = f"src/rl.py --data-path {tmp} --device cpu --max-iters 2 --prompts-per-step 2 --group-size 2 --max-new-tokens 4 --kl-coef 0.0 --log-iters 1 --eval-prompts 1".split()
            with patch.object(sys, "argv", rl_argv):
                rl_main()

            runs = list_checkpoints(tmp_path)
            self.assertEqual({r["stage"] for r in runs}, {"pretrain", "sft", "rl"})
            self.assertTrue(
                all(r["val_bpb"] is None for r in runs if r["stage"] == "sft")
            )


class SampleVizAndStudioTests(_BasePipelineTest):
    def test_sampling_streaming_stats_cli_and_accelerate_free_import(self) -> None:
        # Importing sample must not pull in accelerate.
        probe_code = (
            f"import sys; sys.path.insert(0, {str(_ROOT / 'src')!r}); "
            "import sample; assert 'accelerate' not in sys.modules"
        )
        probe = subprocess.run(
            [sys.executable, "-c", probe_code],
            check=False,
            capture_output=True,
            text=True,
        )
        self.assertEqual(probe.returncode, 0, msg=probe.stderr)

        with (
            tempfile.TemporaryDirectory() as tmp,
            patch("tokenizer.download", return_value=_DS),
        ):
            tmp_path = Path(tmp)
            cfg = _tiny_cfg(tmp, max_iters=2, log_iters=1)
            prepare_tokens(cfg)
            ckpt_dir = ensure_checkpoint(cfg)
            _, loaded_model = load_checkpoint(ckpt_dir, device="cpu")

            # Vocab padding masks invalid token IDs.
            char_cfg = _tiny_cfg(tmp, tokenizer="char")
            prepare_tokens(char_cfg)
            char_tok = load_tokenizer(char_cfg.meta_path)
            char_model, _ = initialize_model(char_cfg)
            self.assertEqual(char_model.config.vocab_size, 64)
            with torch.no_grad():
                char_model.transformer.wte.weight[char_tok.vocab_size :].fill_(50.0)
            texts = sample(
                char_cfg,
                SampleConfig(start="First", num_samples=3, max_new_tokens=6, top_k=5),
                model=char_model,
                tokenizer=char_tok,
                quiet=True,
            )
            self.assertTrue(
                len(texts) == 3
                and all(t.startswith("First") and len(t) == 11 for t in texts)
            )

            # UTF-8 streaming + exact token counts under stop_on_eot.
            bpe_tok = load_tokenizer(cfg.meta_path)
            ids, tensor = encode_prompt(bpe_tok, "First", torch.device("cpu"))
            self.assertEqual(tensor.shape, (1, len(ids)))
            em_dash_ids = bpe_tok.encode("—")
            self.assertGreater(len(em_dash_ids), 1)
            fake_toks = [torch.tensor([tid]) for tid in em_dash_ids]
            with patch.object(
                loaded_model, "generate_stream", return_value=iter(fake_toks)
            ):
                chunks = list(
                    sample_stream(
                        cfg,
                        SampleConfig(start="First", max_new_tokens=len(em_dash_ids)),
                        model=loaded_model,
                        tokenizer=bpe_tok,
                    )
                )
            self.assertEqual("".join(chunks), "—")

            eot_id = bpe_tok.eot_token_id
            assert eot_id is not None
            fake_batch = torch.tensor(
                [
                    bpe_tok.encode("First") + [eot_id, bpe_tok.encode("a")[0]],
                    bpe_tok.encode("First") + [bpe_tok.encode("a")[0], eot_id],
                ],
                dtype=torch.long,
            )
            with patch.object(loaded_model, "generate", return_value=fake_batch):
                stats = sample_with_stats(
                    cfg,
                    SampleConfig(
                        start="First", num_samples=2, max_new_tokens=2, stop_on_eot=True
                    ),
                    model=loaded_model,
                    tokenizer=bpe_tok,
                    quiet=True,
                )
            self.assertEqual(stats, [("First", 0), ("Firsta", 1)])

            # CLI --list, explicit checkpoint without --data-path, external copy, error exit, REPL.
            default_cfg = TrainConfig.auto("cpu", data_path=tmp_path)
            (default_cfg.checkpoint_dir / "model.safetensors").parent.mkdir(
                parents=True, exist_ok=True
            )
            (default_cfg.checkpoint_dir / "model.safetensors").write_bytes(b"partial")

            ext_ckpt = tmp_path / "external_ckpt"
            ext_ckpt.mkdir()
            for fn in ("config.json", "model.safetensors"):
                (ext_ckpt / fn).write_bytes((ckpt_dir / fn).read_bytes())

            for cli_cmd in (
                f"src/sample.py --list --data-path {tmp}",
                f"src/sample.py --data-path {tmp} --prompt First --max-new-tokens 3 --device cpu",
                f"src/sample.py --checkpoint {ckpt_dir} --prompt First --max-new-tokens 4 --temperature 0 --top-k 0 --top-p 0 --seed 42 --device cpu",
                f"src/sample.py --checkpoint {ckpt_dir.name} --data-path {tmp} --max-new-tokens 3 --no-stream --device cpu",
            ):
                with patch.object(sys, "argv", cli_cmd.split()):
                    sample_main()

            with (
                patch.object(
                    sys,
                    "argv",
                    ["src/sample.py", "--checkpoint", str(tmp_path), "--device", "cpu"],
                ),
                self.assertRaises(SystemExit),
            ):
                sample_main()

            with (
                patch.object(
                    sys,
                    "argv",
                    f"src/sample.py --interactive --checkpoint {ext_ckpt} --data-path {tmp} --device cpu --max-new-tokens 3".split(),
                ),
                patch(
                    "builtins.input",
                    side_effect=[
                        "/help",
                        "/temp 0",
                        "/topk 5",
                        "/topp 0.8",
                        "/tokens 2",
                        "/seed 7",
                        "/eot on",
                        "/eot bad",
                        "First",
                        "/quit",
                    ],
                ),
            ):
                sample_main()

    def test_visualize_helpers_and_marimo_studio_smoke(self) -> None:
        self.assertEqual(format_leaderboard([]), [])
        sample_runs = [
            {
                "name": "run-a",
                "stage": "pretrain",
                "corpus": "tiny-shakespeare",
                "arch": "modern",
                "tokenizer": "bpe-1024",
                "params_m": 11.0158,
                "val_loss": 4.26341,
                "val_bpb": 2.7257,
                "reward": None,
                "max_iters": 1000,
            }
        ]
        self.assertEqual(
            format_leaderboard(sample_runs), format_leaderboard_rows(sample_runs)
        )
        rows = format_leaderboard(sample_runs)
        self.assertEqual(
            (len(rows), rows[0]["Val BPB"], rows[0]["Stage"]), (1, 2.726, "pretrain")
        )

        rl_spec = rl_metrics_chart(
            [
                {
                    "step": 0,
                    "reward": 0.25,
                    "clean_stop_rate": 0.5,
                    "two_line_rate": 0.2,
                    "rhyme_rate": 0.05,
                    "kl": 0.0,
                    "lr": 3e-5,
                },
                {
                    "step": 20,
                    "reward": 0.65,
                    "clean_stop_rate": 0.9,
                    "two_line_rate": 0.7,
                    "rhyme_rate": 0.45,
                    "kl": 0.03,
                    "lr": 3e-5,
                },
            ]
        ).to_dict()
        self.assertEqual(len(rl_spec["data"]["values"]), 8)

        with self.assertRaises(ValueError):
            loss_curve_chart([])
        loss_spec = loss_curve_chart(
            [
                {
                    "step": 0,
                    "train_loss": 5.5,
                    "val_loss": 5.6,
                    "val_bpb": 3.1,
                    "lr": 1e-4,
                    "grad_norm": 1.2,
                    "tok_per_s": 5000.0,
                },
                {
                    "step": 10,
                    "train_loss": 4.5,
                    "val_loss": 4.8,
                    "val_bpb": 2.7,
                    "lr": 1e-3,
                    "grad_norm": 0.9,
                    "tok_per_s": 5200.0,
                },
            ]
        ).to_dict()
        self.assertEqual(len(loss_spec["data"]["values"]), 4)

        html_out = token_chips_html([(1, "<script>"), (2, " \n")])
        self.assertNotIn("<script>", html_out)
        self.assertIn("&lt;script&gt;", html_out)
        self.assertIn("␣↵", html_out)

        prob_spec = next_token_chart(
            [(5, 0.7), (6, 0.3)], lambda ids: {5: "bright", 6: " dark"}[ids[0]]
        ).to_dict()
        self.assertEqual(prob_spec["mark"]["type"], "bar")

        attn = torch.softmax(torch.randn(2, 10, 10), dim=-1)
        pieces = [(i, f"t{i}") for i in range(10)]
        hm_spec = attention_heatmap_chart(
            attn, pieces, head_idx=1, max_tokens=6
        ).to_dict()
        self.assertEqual(hm_spec["mark"]["type"], "rect")
        self.assertEqual(len(hm_spec["data"]["values"]), 36)
        self.assertIsNone(
            format_leaderboard(
                [
                    {
                        "name": "x",
                        "corpus": "c",
                        "arch": "modern",
                        "tokenizer": "bpe-1024",
                        "val_loss": float("inf"),
                    }
                ]
            )[0]["Val Loss"]
        )
        with self.assertRaises(ValueError):
            attention_heatmap_chart(attn, pieces, head_idx=5)
        with self.assertRaises(ValueError):
            attention_heatmap_chart(attn, pieces, head_idx=0, max_tokens=0)

        # Marimo studio module imports cleanly and defines a valid app graph.
        sys.path.insert(0, str(_ROOT))
        try:
            import main as studio

            self.assertGreaterEqual(len(list(studio.app._cell_manager.cell_data())), 8)
        finally:
            sys.path.remove(str(_ROOT))


class MPSEndToEndTests(_BasePipelineTest):
    @unittest.skipUnless(
        hasattr(torch.backends, "mps") and torch.backends.mps.is_available(),
        "MPS device not available",
    )
    def test_mps_bf16_modern_e2e(self) -> None:
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch("tokenizer.download", return_value=_DS),
        ):
            cfg = TrainConfig.auto(
                "mps",
                data_path=Path(tmp),
                block_size=16,
                batch_size=4,
                gradient_accumulation_steps=1,
                n_layer=1,
                n_head=2,
                n_embd=32,
                early_stopping_patience=0,
                max_iters=3,
                warmup_iters=1,
                log_iters=2,
                eval_iters=1,
            )
            prepare_tokens(cfg)
            acc, trained_model, losses = train(cfg)
            self.assertIn("val", losses)
            unwrapped_mps = acc.unwrap_model(trained_model, keep_torch_compile=False)
            assert isinstance(unwrapped_mps, GPT)
            ckpt_dir = save_stage_checkpoint(
                acc,
                trained_model,
                cfg.checkpoint_dir,
                build_pretrain_meta(cfg, unwrapped_mps, losses=losses),
            )
            self.assertTrue((ckpt_dir / "model.safetensors").exists())
            texts = sample(
                cfg,
                SampleConfig(start="First", num_samples=2, max_new_tokens=8, top_k=5),
                quiet=True,
            )
            self.assertEqual(len(texts), 2)
            self.assertTrue(all(t.startswith("First") for t in texts))


if __name__ == "__main__":
    unittest.main()
