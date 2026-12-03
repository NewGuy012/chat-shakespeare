from __future__ import annotations

import json
import math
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

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from hyperparameters import GPT2_VOCAB_SIZE, TrainConfig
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
from sample import SampleConfig, sample, sample_stream
from sample import main as sample_main
from sft import (
    SFTConfig,
    encode_sft_pairs,
    ensure_sft_checkpoint,
    extract_dialogue_pairs,
    load_jsonl_pairs,
    sample_sft_batch,
    sft_checkpoint_ready,
)
from sft import main as sft_main
from tokenizer import (
    compute_bpb,
    get_eot_token_id,
    load_text_file,
    load_tokenizer,
    prepare_tokens,
    save_tokens,
    tokenize_bpe,
    tokenize_char,
    tokenize_gpt2,
    tokenize_pieces,
    tokens_ready,
)
from train import (
    TokenBatcher,
    build_accelerator,
    checkpoint_ready,
    ensure_checkpoint,
    get_lr,
    initialize_model,
    list_checkpoints,
    load_checkpoint,
    save_checkpoint,
    train,
)
from train import (
    main as train_main,
)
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
        "text": ["First Citizen:\nBefore we proceed any further, hear me speak.\n" * 16]
    },
    "test": {"text": ["All:\nSpeak, speak.\n" * 20]},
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


class PipelineTests(unittest.TestCase):
    def tearDown(self) -> None:
        _reset_acc()

    def test_tokenizers_prepare_and_security(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            bpe_cfg = _tiny_cfg(tmp)
            bpe_512 = _tiny_cfg(tmp, vocab_size=512)
            char_cfg = _tiny_cfg(tmp, tokenizer="char")
            gpt2_cfg = _tiny_cfg(tmp, init_from="gpt2")

            tok_bpe, meta_bpe, obj_bpe = tokenize_bpe(_DS, bpe_cfg.bpe_vocab_size)
            save_tokens(bpe_cfg, tok_bpe, meta_bpe, obj_bpe)
            vocab, enc, dec = load_tokenizer(bpe_cfg.meta_path)
            self.assertEqual(vocab, meta_bpe["vocab_size"])
            self.assertEqual(
                dec(enc("hello? — <|endoftext|>")), "hello? — <|endoftext|>"
            )

            # Path traversal in meta.json cannot escape token_dir.
            poisoned = {**meta_bpe, "tokenizer_file": "../../etc/passwd"}
            bpe_cfg.meta_path.write_text(json.dumps(poisoned), encoding="utf-8")
            self.assertEqual(load_tokenizer(bpe_cfg.meta_path)[0], vocab)

            tok_char, meta_char = tokenize_char(_DS)
            save_tokens(char_cfg, tok_char, meta_char)
            v_c, enc_c, dec_c = load_tokenizer(char_cfg.meta_path)
            self.assertEqual(v_c, meta_char["vocab_size"])
            self.assertEqual(dec_c(enc_c("First:")), "First:")
            with self.assertRaises(ValueError):
                enc_c("?")

            tok_gpt2, meta_gpt2 = tokenize_gpt2(_DS)
            self.assertEqual(meta_gpt2["vocab_size"], GPT2_VOCAB_SIZE)
            self.assertGreater(len(tok_gpt2["train"]), 0)
            self.assertEqual(load_tokenizer(None)[0], GPT2_VOCAB_SIZE)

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
                self.assertEqual(mock_dl.call_count, 3)

                bpe_cfg.train_path.write_bytes(b"corrupt")
                self.assertFalse(tokens_ready(bpe_cfg))
                prepare_tokens(bpe_cfg)
                self.assertEqual(mock_dl.call_count, 4)

                prepare_tokens(char_cfg, overwrite=True)
                self.assertEqual(mock_dl.call_count, 5)

            char_cfg.meta_path.write_text('{"tokenizer": "evil"}', encoding="utf-8")
            self.assertFalse(tokens_ready(char_cfg))
            with self.assertRaises(ValueError):
                load_tokenizer(char_cfg.meta_path)

    def test_config_presets_validation_and_fingerprint(self) -> None:
        cpu = TrainConfig.auto("cpu", max_iters=200, learning_rate=5e-4)
        self.assertEqual(
            (cpu.arch, cpu.mixed_precision, cpu.compile_mode),
            ("modern", "no", "default"),
        )
        self.assertEqual(cpu.lr_decay_iters, 200)
        self.assertAlmostEqual(cpu.min_lr, 5e-5)
        self.assertEqual(TrainConfig.auto("mps").device, "mps")

        for vram_gb, exp_bs, exp_acc, exp_iters, exp_b2 in (
            (8, 32, 2, 5000, 0.99),
            (16, 64, 1, 5000, 0.99),
            (48, 128, 1, 2500, 0.95),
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
                    ),
                    (
                        exp_bs,
                        exp_acc,
                        exp_iters,
                        exp_iters,
                        exp_b2,
                        "bf16",
                        "reduce-overhead",
                    ),
                )

        self.assertLess(get_lr(cpu, 0), cpu.learning_rate)
        self.assertEqual(get_lr(cpu, cpu.lr_decay_iters), cpu.min_lr)
        self.assertEqual(
            get_lr(TrainConfig.auto("cpu", lr_decay_iters=0, warmup_iters=0), 5),
            TrainConfig.auto("cpu").learning_rate,
        )

        with tempfile.TemporaryDirectory() as t1, tempfile.TemporaryDirectory() as t2:
            a = TrainConfig.auto("cpu", data_path=Path(t1))
            b = TrainConfig.auto(
                "cpu", data_path=Path(t2), log_iters=5, eval_iters=2, compile=True
            )
            self.assertEqual(a.fingerprint(), b.fingerprint())
            self.assertEqual(a.checkpoint_name, b.checkpoint_name)

            before = a.checkpoint_dir
            a.vocab_size = 300
            self.assertEqual(a.checkpoint_dir, before)
            self.assertNotEqual(
                TrainConfig.auto("cpu", data_path=Path(t1), arch="gpt2").checkpoint_dir,
                before,
            )
            self.assertNotEqual(
                TrainConfig.auto(
                    "cpu", data_path=Path(t1), vocab_size=512
                ).checkpoint_dir,
                before,
            )

            gpt2_direct = TrainConfig(init_from="gpt2")
            self.assertEqual(
                (gpt2_direct.arch, gpt2_direct.tokenizer), ("gpt2", "gpt2")
            )

        bad_cases: tuple[dict[str, Any], ...] = (
            {"arch": "unknown"},
            {"compile_mode": "turbo"},
            {"tokenizer": "unknown"},
            {"bpe_vocab_size": 100},
            {"n_embd": 12, "n_head": 4, "arch": "modern"},
            {"device": "mps", "mixed_precision": "fp16"},
            {"batch_size": True},
            {"learning_rate": 1e-4, "min_lr": 1e-3},
            {"weight_decay": -0.1},
        )
        for bad in bad_cases:
            with self.assertRaises(ValueError):
                TrainConfig(**bad)
        with self.assertRaises(ValueError):
            TrainConfig.auto("cpu", vocab_size=100)

    def test_model_kv_cache_generate_and_pretrained(self) -> None:
        for arch in ("modern", "gpt2"):
            model = GPT(
                GPTConfig(
                    block_size=8,
                    vocab_size=16,
                    n_layer=1,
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

            idx = torch.randint(0, 16, (1, 4))
            logits_none, loss = model(
                idx, torch.randint(0, 16, (1, 4)), return_logits=False
            )
            self.assertIsNone(logits_none)
            assert loss is not None

            # KV cache prefill + decode matches uncached forward logits.
            full_idx = torch.randint(0, 16, (2, 6))
            uncached, _ = model(full_idx)
            cache = KVCache(1, 8)
            model(full_idx[:, :4], pos_offset=0, kv_cache=cache)
            model(full_idx[:, 4:5], pos_offset=4, kv_cache=cache)
            cached, _ = model(full_idx[:, 5:6], pos_offset=5, kv_cache=cache)
            assert uncached is not None and cached is not None
            self.assertTrue(torch.allclose(uncached, cached, atol=1e-4))

            out = model.generate(idx, max_new_tokens=9, top_k=4, valid_vocab_size=10)
            self.assertEqual(out.shape, (1, 13))
            self.assertTrue(bool((out[:, 4:] < 10).all()))

            model.crop_block_size(4)
            self.assertEqual(model.config.block_size, 4)
            if model.transformer.wpe is not None:
                self.assertEqual(model.transformer.wpe.num_embeddings, 4)

            greedy_a = model.generate(idx, max_new_tokens=4, temperature=0.0)
            greedy_b = model.generate(idx, max_new_tokens=4, temperature=0.0)
            self.assertTrue(torch.equal(greedy_a, greedy_b))

            with self.assertRaises(ValueError):
                model.generate(idx, max_new_tokens=1, temperature=-0.1)
            with self.assertRaises(ValueError):
                model.generate(idx, max_new_tokens=1, top_k=0)
            with self.assertRaises(ValueError):
                model.generate(idx, max_new_tokens=1, top_p=0.0)
            with self.assertRaises(ValueError):
                model(idx, pos_offset=-1)
            with self.assertRaises(ValueError):
                model(torch.randint(0, 16, (1, 5)))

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

    def test_train_checkpoint_portability_and_sample(self) -> None:
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch("tokenizer.download", return_value=_DS),
        ):
            cfg = _tiny_cfg(tmp, max_iters=4, log_iters=2, eval_iters=2)
            prepare_tokens(cfg)

            ckpt_dir = ensure_checkpoint(cfg)
            self.assertEqual(ckpt_dir, cfg.checkpoint_dir)
            self.assertTrue(checkpoint_ready(cfg))

            # Portable config.json omits host data_path; load_checkpoint infers it from checkpoints/.
            saved_cfg = json.loads(
                (ckpt_dir / "config.json").read_text(encoding="utf-8")
            )
            self.assertNotIn("data_path", saved_cfg)

            ckpt_cfg, loaded_model = load_checkpoint(ckpt_dir, device="cpu")
            self.assertEqual(ckpt_cfg.checkpoint_dir, ckpt_dir)
            self.assertEqual(ckpt_cfg.vocab_size, loaded_model.config.vocab_size)

            # Non-training fields hit cache; training fields isolate; overwrite retrains.
            same_cfg = _tiny_cfg(tmp, max_iters=4, log_iters=99, eval_iters=2)
            with patch("train.train") as mock_train:
                self.assertEqual(ensure_checkpoint(same_cfg), ckpt_dir)
                mock_train.assert_not_called()

            _reset_acc()
            other_dir = ensure_checkpoint(_tiny_cfg(tmp, max_iters=3))
            self.assertNotEqual(other_dir, ckpt_dir)

            # Corrupt weights invalidate checkpoint_ready.
            (ckpt_dir / "model.safetensors").write_bytes(b"bad")
            self.assertFalse(checkpoint_ready(cfg))
            _reset_acc()
            ensure_checkpoint(cfg)
            self.assertTrue(checkpoint_ready(cfg))

            # Vocab padding masks invalid token IDs during batched sampling.
            char_cfg = _tiny_cfg(tmp, tokenizer="char")
            prepare_tokens(char_cfg)
            raw_vocab = load_tokenizer(char_cfg.meta_path)[0]
            char_model, _ = initialize_model(char_cfg)
            self.assertEqual(char_model.config.vocab_size, 64)
            with torch.no_grad():
                char_model.transformer.wte.weight[raw_vocab:].fill_(50.0)
            texts = sample(
                char_cfg,
                SampleConfig(start="First", num_samples=3, max_new_tokens=6, top_k=5),
                model=char_model,
            )
            self.assertEqual(len(texts), 3)
            self.assertTrue(all(t.startswith("First") and len(t) == 11 for t in texts))

            disk_texts = sample(
                cfg,
                SampleConfig(start="First", num_samples=1, max_new_tokens=4, top_k=5),
            )
            self.assertEqual(len(disk_texts), 1)
            self.assertTrue(disk_texts[0].startswith("First"))

            # CPU-backed TokenBatcher fallback path (simulating >256MB split).
            cpu_batcher = TokenBatcher(
                torch.arange(40),
                batch_size=2,
                block_size=8,
                target_device=torch.device("cpu"),
            )
            with patch("train._MAX_DEVICE_TOKENS_BYTES", 1):
                _reset_acc()
                _, _, cpu_losses = train(_tiny_cfg(tmp, max_iters=2))
                self.assertIn("val", cpu_losses)
            bx, by = cpu_batcher.next_batch()
            self.assertEqual((bx.shape, by.shape), ((2, 8), (2, 8)))

            # Early stopping restores best val checkpoint.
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

        with self.assertRaises(ValueError):
            SampleConfig(top_k=0)

    def test_legacy_gpt2_detection_and_cli(self) -> None:
        self.assertEqual(
            TrainConfig.from_dict({"init_from": "scratch", "vocab_size": 65}).tokenizer,
            "char",
        )
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch("tokenizer.download", return_value=_DS),
        ):
            ckpt_dir = Path(tmp) / "legacy_gpt2"
            ckpt_dir.mkdir()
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
                str(ckpt_dir / "model.safetensors"),
            )
            legacy_cfg = {
                "block_size": 8,
                "vocab_size": 64,
                "n_layer": 1,
                "n_head": 2,
                "n_embd": 8,
                "bias": False,
                "init_from": "scratch",
                "tokenizer": "char",
                "arch": "modern",
            }
            (ckpt_dir / "config.json").write_text(
                json.dumps(legacy_cfg), encoding="utf-8"
            )

            auto_cfg = TrainConfig.auto(
                "cpu", data_path=Path(tmp), init_from=str(ckpt_dir)
            )
            self.assertEqual(auto_cfg.arch, "gpt2")
            self.assertEqual(load_checkpoint(ckpt_dir)[1].config.arch, "gpt2")
            self.assertEqual(initialize_model(auto_cfg)[0].config.arch, "gpt2")

            cuda_acc = build_accelerator(TrainConfig.auto("cuda", data_path=Path(tmp)))
            assert cuda_acc.state.dynamo_plugin is not None
            self.assertEqual(cuda_acc.state.dynamo_plugin.mode, "reduce-overhead")

            cases = (
                ([], "modern", "bpe", 1024),
                (["--vocab-size", "512"], "modern", "bpe", 512),
                (["--tokenizer", "char"], "modern", "char", 1024),
                (["--init-from", "gpt2"], "gpt2", "gpt2", 50304),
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
                    "gpt2",
                    "bpe",
                    1024,
                ),
            )
            for extra_args, exp_arch, exp_tok, exp_vocab in cases:
                _reset_acc()
                argv = [
                    "src/train.py",
                    "--device",
                    "cpu",
                    "--data-path",
                    tmp,
                    "--max-iters",
                    "2",
                    *extra_args,
                ]
                with (
                    patch.object(sys, "argv", argv),
                    patch("train.ensure_checkpoint") as mock_ensure,
                ):
                    train_main()
                    called = mock_ensure.call_args.args[0]
                    self.assertEqual(
                        (called.arch, called.tokenizer, called.vocab_size),
                        (exp_arch, exp_tok, exp_vocab),
                    )

            with (
                patch.object(
                    sys,
                    "argv",
                    ["src/train.py", "--init-from", str(Path(tmp) / "missing")],
                ),
                self.assertRaises(SystemExit),
            ):
                train_main()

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
                max_iters=3,
                warmup_iters=1,
                log_iters=2,
                eval_iters=1,
            )
            prepare_tokens(cfg)
            acc, trained_model, losses = train(cfg)
            self.assertIn("val", losses)
            ckpt_dir = save_checkpoint(cfg, acc, trained_model, losses)
            self.assertTrue((ckpt_dir / "model.safetensors").exists())
            texts = sample(
                cfg,
                SampleConfig(start="First", num_samples=2, max_new_tokens=8, top_k=5),
            )
            self.assertEqual(len(texts), 2)
            self.assertTrue(all(t.startswith("First") for t in texts))

    def test_text_file_bpb_history_and_leaderboard(self) -> None:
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
            self.assertEqual(len(split_ds["train"]["text"]), 1)
            self.assertEqual(len(split_ds["test"]["text"]), 1)
            self.assertTrue(split_ds["train"]["text"][0].endswith("\n"))

            empty_file = tmp_path / "empty.txt"
            empty_file.write_text("   \n", encoding="utf-8")
            with self.assertRaises(ValueError):
                load_text_file(empty_file)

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
            self.assertIsNotNone(cfg.corpus_id)
            assert cfg.corpus_id is not None
            self.assertIn(cfg.corpus_id, cfg.token_dir.parts)
            self.assertTrue(checkpoint_ready(cfg))

            # Saved config.json omits local host text_file/data_path, includes history & num_params.
            saved_cfg = json.loads(
                (cfg.checkpoint_dir / "config.json").read_text(encoding="utf-8")
            )
            self.assertNotIn("text_file", saved_cfg)
            self.assertNotIn("data_path", saved_cfg)
            self.assertEqual(saved_cfg["corpus_id"], cfg.corpus_id)
            self.assertIsInstance(saved_cfg["num_params"], int)
            self.assertEqual(len(saved_cfg["history"]), 3)
            self.assertIn("val_bpb", saved_cfg["losses"])

            # Inheriting corpus_id when continuing from checkpoint, or overriding with new text_file.
            cont_cfg = TrainConfig.auto(
                "cpu", data_path=tmp_path, init_from=str(cfg.checkpoint_dir)
            )
            self.assertEqual(cont_cfg.corpus_id, cfg.corpus_id)

            corpus.write_text(
                corpus.read_text(encoding="utf-8") + "Extra line.\n", encoding="utf-8"
            )
            edited_cfg = _tiny_cfg(tmp, text_file=corpus)
            self.assertNotEqual(edited_cfg.corpus_id, cfg.corpus_id)

            # Missing custom-corpus cache without --text-file fails explicitly.
            missing_custom = _tiny_cfg(tmp, corpus_id="deleted-1234567890ab")
            with self.assertRaises(FileNotFoundError):
                prepare_tokens(missing_custom)

            # Path traversal in corpus_id is rejected.
            for bad_id in ("../escape", "..", "a/b", "bad id"):
                with self.assertRaises(ValueError):
                    TrainConfig.from_dict({"corpus_id": bad_id})

            # BPB math & legacy meta.json fallback (missing val_bytes/val_tokens).
            meta = json.loads(cfg.meta_path.read_text(encoding="utf-8"))
            expected_bpb = (4.0 / math.log(2.0)) * (
                meta["val_tokens"] / meta["val_bytes"]
            )
            self.assertAlmostEqual(
                compute_bpb(4.0, cfg.meta_path, cfg.val_path) or 0.0,
                expected_bpb,
                places=6,
            )
            legacy_meta = {
                k: v
                for k, v in meta.items()
                if k not in {"val_bytes", "val_tokens", "eot_token_id"}
            }
            cfg.meta_path.write_text(json.dumps(legacy_meta), encoding="utf-8")
            self.assertAlmostEqual(
                compute_bpb(4.0, cfg.meta_path, cfg.val_path) or 0.0,
                expected_bpb,
                places=6,
            )
            self.assertIsNotNone(get_eot_token_id(cfg.meta_path))
            self.assertIsNotNone(get_eot_token_id(None))
            pieces = tokenize_pieces("ROMEO:\n", cfg.meta_path)
            self.assertEqual("".join(piece for _, piece in pieces), "ROMEO:\n")

            # Add a second checkpoint with lower val_bpb and verify leaderboard sorting.
            _reset_acc()
            char_cfg = _tiny_cfg(tmp, tokenizer="char", max_iters=2, log_iters=1)
            with patch("tokenizer.download", return_value=_DS):
                prepare_tokens(char_cfg)
            self.assertIsNone(get_eot_token_id(char_cfg.meta_path))
            acc, m, _ = train(char_cfg)
            save_checkpoint(
                char_cfg,
                acc,
                m,
                losses={"train": 1.0, "val": 0.5},
            )
            # Corrupt dir should be ignored by list_checkpoints.
            (tmp_path / "checkpoints" / "broken").mkdir(parents=True)

            runs = list_checkpoints(tmp_path)
            self.assertEqual(len(runs), 2)
            self.assertEqual(runs[0]["name"], char_cfg.checkpoint_name)
            self.assertEqual(runs[1]["name"], cfg.checkpoint_name)
            self.assertEqual(runs[1]["corpus"], cfg.corpus_id)
            self.assertTrue(runs[1]["has_history"])

    def test_sampling_stream_top_p_eot_inspect_and_cli(self) -> None:
        model = GPT(
            GPTConfig(
                block_size=8,
                vocab_size=16,
                n_layer=2,
                n_head=2,
                n_embd=8,
                arch="modern",
            )
        )
        model.eval()
        idx = torch.randint(0, 10, (1, 3))

        # Seeded generate and generate_stream match exactly.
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

        # Tiny top_p still keeps at least top-1 token without crashing.
        tiny_p = model.generate(idx, max_new_tokens=3, top_p=1e-6, seed=7)
        self.assertEqual(tiny_p.shape, (1, 6))

        # stop_token_id halts bsz=1 cleanly and terminates bsz>1 once all rows hit EOT.
        with patch.object(
            model,
            "generate_stream",
            wraps=model.generate_stream,
        ):
            # Force next token logits to emit token 0 (stop_token_id) at step 1 for bsz=1.
            step_calls = 0

            def fake_forward(x: torch.Tensor, **kwargs: Any):
                nonlocal step_calls
                logits = torch.full((x.size(0), 1, 16), -50.0)
                if x.size(0) == 1:
                    tok = 2 if step_calls == 0 else 0
                    logits[:, 0, tok] = 50.0
                else:
                    # Row 0 stops on step 0, row 1 emits 3 then stops on step 1.
                    if step_calls == 0:
                        logits[0, 0, 0] = 50.0
                        logits[1, 0, 3] = 50.0
                    else:
                        logits[:, 0, 0] = 50.0
                step_calls += 1
                return logits, None

            with patch.object(model, "forward", side_effect=fake_forward):
                out_single = model.generate(
                    idx, max_new_tokens=5, temperature=0.0, stop_token_id=0
                )
                self.assertEqual(out_single[0, 3:].tolist(), [2])

                step_calls = 0
                out_batch = model.generate(
                    idx.expand(2, -1),
                    max_new_tokens=5,
                    temperature=0.0,
                    stop_token_id=0,
                )
                self.assertEqual(out_batch[0, 3:].tolist(), [0])
                self.assertEqual(out_batch[1, 3:].tolist(), [3])

        # Inspect returns filtered top_tokens and causal attention maps.
        info_greedy = model.inspect(idx, temperature=0.0, top_n=5, valid_vocab_size=10)
        self.assertEqual(len(info_greedy["top_tokens"]), 1)
        self.assertAlmostEqual(info_greedy["top_tokens"][0][1], 1.0, places=5)
        self.assertEqual(len(info_greedy["attentions"]), 2)
        attn0 = info_greedy["attentions"][0]
        self.assertEqual(attn0.shape, (2, 3, 3))
        self.assertTrue(torch.allclose(attn0.sum(dim=-1), torch.ones(2, 3), atol=1e-5))
        # Upper triangle above diagonal must be zero (causal mask).
        self.assertEqual(float(torch.triu(attn0[0], diagonal=1).abs().max()), 0.0)

        # SampleConfig validation + streaming UTF-8 multibyte buffering + CLI flags.
        with self.assertRaises(ValueError):
            SampleConfig(temperature=-0.5)
        with self.assertRaises(ValueError):
            SampleConfig(top_p=0.0)
        with self.assertRaises(ValueError):
            SampleConfig(top_p=1.2)

        with (
            tempfile.TemporaryDirectory() as tmp,
            patch("tokenizer.download", return_value=_DS),
        ):
            cfg = _tiny_cfg(tmp, max_iters=2, log_iters=1)
            prepare_tokens(cfg)
            ckpt_dir = ensure_checkpoint(cfg)

            # Force sample_stream to emit 3-byte UTF-8 em-dash across 3 BPE byte tokens.
            _, enc, _ = load_tokenizer(cfg.meta_path)
            em_dash_ids = enc("—")
            self.assertGreater(len(em_dash_ids), 1)
            _, loaded_m = load_checkpoint(ckpt_dir, device="cpu")
            fake_toks = [torch.tensor([tid]) for tid in em_dash_ids]
            with patch.object(
                loaded_m, "generate_stream", return_value=iter(fake_toks)
            ):
                chunks = list(
                    sample_stream(
                        cfg,
                        SampleConfig(start="First", max_new_tokens=len(em_dash_ids)),
                        model=loaded_m,
                    )
                )
            self.assertEqual("".join(chunks), "—")
            self.assertNotIn("\ufffd", "".join(chunks))

            # Batched sample(..., stop_on_eot=True) trims each row at EOT.
            eot_id = get_eot_token_id(cfg.meta_path)
            assert eot_id is not None
            fake_batch = torch.tensor(
                [
                    enc("First") + [eot_id, enc("a")[0]],
                    enc("First") + [enc("a")[0], eot_id],
                ],
                dtype=torch.long,
            )
            with patch.object(loaded_m, "generate", return_value=fake_batch):
                trimmed = sample(
                    cfg,
                    SampleConfig(
                        start="First", num_samples=2, max_new_tokens=2, stop_on_eot=True
                    ),
                    model=loaded_m,
                )
            self.assertEqual(trimmed, ["First", "Firsta"])

            # CLI: --list, standard sampling, and --interactive loop.
            for cli_args in (
                ["src/sample.py", "--list", "--data-path", tmp],
                [
                    "src/sample.py",
                    "--checkpoint",
                    str(ckpt_dir),
                    "--prompt",
                    "First",
                    "--max-new-tokens",
                    "4",
                    "--temperature",
                    "0",
                    "--top-k",
                    "0",
                    "--top-p",
                    "0.9",
                    "--seed",
                    "42",
                    "--device",
                    "cpu",
                ],
                [
                    "src/sample.py",
                    "--checkpoint",
                    ckpt_dir.name,
                    "--data-path",
                    tmp,
                    "--max-new-tokens",
                    "3",
                    "--no-stream",
                    "--device",
                    "cpu",
                ],
            ):
                with patch.object(sys, "argv", cli_args):
                    sample_main()

            with (
                patch.object(
                    sys,
                    "argv",
                    [
                        "src/sample.py",
                        "--interactive",
                        "--data-path",
                        tmp,
                        "--device",
                        "cpu",
                        "--max-new-tokens",
                        "3",
                    ],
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
                        "First",
                        "/quit",
                    ],
                ),
            ):
                sample_main()

    def test_visualize_helpers(self) -> None:
        empty_df = format_leaderboard([])
        self.assertEqual(len(empty_df), 0)
        self.assertIn("Val BPB", empty_df.columns)
        self.assertIn("Stage", empty_df.columns)
        self.assertIn("Reward", empty_df.columns)

        df = format_leaderboard(
            [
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
                    "max_iters": 3000,
                }
            ]
        )
        self.assertEqual(len(df), 1)
        self.assertEqual(df.iloc[0]["Val BPB"], 2.726)
        self.assertEqual(df.iloc[0]["Stage"], "pretrain")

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
        self.assertIn("datasets", rl_spec)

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
        self.assertIn("datasets", loss_spec)

        html_out = token_chips_html([(1, "<script>"), (2, " \n")])
        self.assertNotIn("<script>", html_out)
        self.assertIn("&lt;script&gt;", html_out)
        self.assertIn("␣↵", html_out)
        self.assertIn("2 tokens", html_out)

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
        datasets = next(iter(hm_spec["datasets"].values()))
        self.assertEqual(len(datasets), 36)

        with self.assertRaises(ValueError):
            attention_heatmap_chart(attn, pieces, head_idx=5)

    def test_sft_dialogue_masking_cache_and_cli(self) -> None:
        sft_ds = {
            "train": {
                "text": [
                    (
                        "First Citizen:\nBefore we proceed any further, hear me speak.\n\n"
                        "All:\nSpeak, speak.\n\n"
                        "First Citizen:\nYou are all resolved?\n\n"
                        "All:\nResolved, resolved.\n\n"
                    )
                    * 4
                ]
            },
            "test": {
                "text": [
                    (
                        "ROMEO:\nWhat light through yonder window breaks?\n\n"
                        "JULIET:\nSpeak again, bright angel!\n\n"
                    )
                    * 3
                ]
            },
        }
        splits = extract_dialogue_pairs(sft_ds)
        self.assertGreaterEqual(len(splits["train"]), 3)
        self.assertGreaterEqual(len(splits["val"]), 2)
        self.assertTrue(splits["train"][0][0].endswith("All:\n"))

        # Verify prompt and right-padding tokens are masked with -1.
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

        with (
            tempfile.TemporaryDirectory() as tmp,
            patch("sft.download", return_value=sft_ds),
            patch("tokenizer.download", return_value=sft_ds),
        ):
            tmp_path = Path(tmp)
            # Char checkpoint has no <|endoftext|> and must be rejected.
            char_cfg = _tiny_cfg(tmp, tokenizer="char", max_iters=2, log_iters=1)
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

            _reset_acc()
            base_cfg = _tiny_cfg(tmp, block_size=24, max_iters=2, log_iters=1)
            prepare_tokens(base_cfg)
            base_ckpt = ensure_checkpoint(base_cfg)

            sft_cfg = SFTConfig(
                init_from=str(base_ckpt),
                data_path=tmp_path,
                device="cpu",
                max_iters=4,
                warmup_iters=1,
                batch_size=2,
                log_iters=2,
                eval_iters=1,
                eval_samples=2,
            )
            _reset_acc()
            sft_ckpt = ensure_sft_checkpoint(sft_cfg)
            self.assertTrue(sft_checkpoint_ready(sft_cfg))

            # Cache hit skips train_sft.
            with patch("sft.train_sft") as mock_sft:
                self.assertEqual(ensure_sft_checkpoint(sft_cfg), sft_ckpt)
                mock_sft.assert_not_called()

            saved = json.loads((sft_ckpt / "config.json").read_text(encoding="utf-8"))
            self.assertEqual(saved["stage"], "sft")
            self.assertNotIn("data_path", saved)
            self.assertIn("clean_stop_rate", saved["metrics"])
            self.assertGreaterEqual(len(saved["history"]), 2)

            # JSONL custom pairs + CLI test.
            jsonl_path = tmp_path / "chat.jsonl"
            jsonl_lines = [
                json.dumps({"prompt": f"User: Hi {i}\nBot:", "response": f"Hail {i}"})
                for i in range(6)
            ]
            jsonl_path.write_text("\n".join(jsonl_lines), encoding="utf-8")
            parsed = load_jsonl_pairs(jsonl_path)
            self.assertEqual(len(parsed["train"]) + len(parsed["val"]), 6)

            _reset_acc()
            with patch.object(
                sys,
                "argv",
                [
                    "src/sft.py",
                    "--init-from",
                    str(base_ckpt),
                    "--data",
                    str(jsonl_path),
                    "--data-path",
                    tmp,
                    "--device",
                    "cpu",
                    "--max-iters",
                    "2",
                    "--batch-size",
                    "2",
                    "--log-iters",
                    "1",
                    "--eval-iters",
                    "1",
                    "--eval-samples",
                    "1",
                ],
            ):
                sft_main()

            runs = list_checkpoints(tmp_path)
            sft_runs = [r for r in runs if r["stage"] == "sft"]
            self.assertEqual(len(sft_runs), 2)
            self.assertTrue(all(r["val_bpb"] is None for r in sft_runs))

            with patch.object(
                sys, "argv", ["src/sample.py", "--list", "--data-path", tmp]
            ):
                sample_main()

    def test_rl_couplet_rubric_grpo_cache_and_cli(self) -> None:
        self.assertEqual(rhyme_key("night"), rhyme_key("light"))
        self.assertNotEqual(rhyme_key("speak"), rhyme_key("sword"))

        perfect = score_couplet(
            "O gentle love, look upon this starry night,\n"
            "Thy noble words bring forth a golden light.",
            stopped_cleanly=True,
        )
        self.assertEqual(perfect["clean_stop"], 1.0)
        self.assertEqual(perfect["two_line"], 1.0)
        self.assertEqual(perfect["rhyme"], 1.0)
        self.assertAlmostEqual(perfect["reward"], 1.0, places=5)

        same_word = score_couplet(
            "O gentle love, look upon this bright day,\n"
            "And let thy heart enjoy the happy day.",
            stopped_cleanly=True,
        )
        self.assertEqual(same_word["rhyme"], 0.0)

        leaked = score_couplet(
            "O gentle love, look upon this starry night,\n"
            "JULIET:\nThy noble words bring forth a golden light.",
            stopped_cleanly=True,
        )
        self.assertLess(leaked["reward"], perfect["reward"])

        spam = score_couplet(
            "one two three one two three night\none two three one two three light",
            stopped_cleanly=False,
        )
        self.assertLess(spam["reward"], 0.7)

        # GRPO loss math: zero KL at step 0, tie stability, and policy gradient direction.
        pol = torch.tensor([[-1.0, -2.0], [-1.5, -1.5]], requires_grad=True)
        ref = pol.detach().clone()
        mask = torch.ones((2, 2), dtype=torch.bool)
        loss_tie, stats_tie = grpo_loss(
            pol, ref, mask, torch.tensor([0.5, 0.5]), kl_coef=0.05
        )
        self.assertAlmostEqual(stats_tie["kl"], 0.0, places=6)
        self.assertEqual(stats_tie["adv_std"], 0.0)
        self.assertTrue(torch.isfinite(loss_tie))

        loss_pg, _ = grpo_loss(pol, ref, mask, torch.tensor([1.0, 0.0]), kl_coef=0.0)
        loss_pg.backward()
        assert pol.grad is not None
        # Positive advantage row 0 has negative gradient -> SGD/AdamW increases logp.
        self.assertTrue(bool((pol.grad[0] < 0).all()))
        self.assertTrue(bool((pol.grad[1] > 0).all()))

        tiny_m = GPT(
            GPTConfig(block_size=12, vocab_size=16, n_layer=1, n_head=2, n_embd=8)
        )
        tiny_m.eval()
        lp = token_logprobs(
            tiny_m,
            torch.randint(0, 10, (2, 4)),
            torch.randint(0, 10, (2, 4)),
            valid_vocab_size=10,
        )
        self.assertEqual(lp.shape, (2, 4))
        self.assertTrue(bool((lp <= 0).all()))

        rl_ds = {
            "train": {
                "text": [
                    (
                        "First Citizen:\nBefore we proceed any further, hear me speak.\n\n"
                        "All:\nSpeak, speak.\n\n"
                    )
                    * 8
                ]
            },
            "test": {
                "text": [
                    (
                        "ROMEO:\nWhat light through yonder window breaks?\n\n"
                        "JULIET:\nSpeak again, bright angel!\n\n"
                    )
                    * 4
                ]
            },
        }
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch("tokenizer.download", return_value=rl_ds),
            patch("sft.download", return_value=rl_ds),
            patch("rl.download", return_value=rl_ds),
        ):
            tmp_path = Path(tmp)
            char_cfg = _tiny_cfg(tmp, tokenizer="char", max_iters=2, log_iters=1)
            prepare_tokens(char_cfg)
            char_ckpt = ensure_checkpoint(char_cfg)
            with self.assertRaises(ValueError):
                ensure_rl_checkpoint(
                    RLConfig(
                        init_from=str(char_ckpt),
                        data_path=tmp_path,
                        device="cpu",
                        max_iters=2,
                        group_size=2,
                        max_new_tokens=4,
                        log_iters=1,
                        eval_prompts=1,
                    )
                )

            _reset_acc()
            base_cfg = _tiny_cfg(tmp, block_size=24, max_iters=2, log_iters=1)
            prepare_tokens(base_cfg)
            base_ckpt = ensure_checkpoint(base_cfg)

            _reset_acc()
            sft_ckpt = ensure_sft_checkpoint(
                SFTConfig(
                    init_from=str(base_ckpt),
                    data_path=tmp_path,
                    device="cpu",
                    max_iters=2,
                    warmup_iters=1,
                    batch_size=2,
                    log_iters=1,
                    eval_iters=1,
                    eval_samples=1,
                )
            )

            rl_cfg = RLConfig(
                init_from=str(sft_ckpt),
                data_path=tmp_path,
                device="cpu",
                max_iters=3,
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

            saved = json.loads((rl_ckpt / "config.json").read_text(encoding="utf-8"))
            self.assertEqual(saved["stage"], "rl")
            self.assertIn("reward", saved["metrics"])
            self.assertEqual(len(saved["history"]), 3)

            # CLI smoke test with kl_coef=0.0 (auto-picks sft_ckpt).
            _reset_acc()
            with patch.object(
                sys,
                "argv",
                [
                    "src/rl.py",
                    "--data-path",
                    tmp,
                    "--device",
                    "cpu",
                    "--max-iters",
                    "2",
                    "--group-size",
                    "2",
                    "--max-new-tokens",
                    "4",
                    "--kl-coef",
                    "0.0",
                    "--log-iters",
                    "1",
                    "--eval-prompts",
                    "1",
                ],
            ):
                rl_main()

            runs = list_checkpoints(tmp_path)
            stages = [r["stage"] for r in runs]
            self.assertIn("pretrain", stages)
            self.assertIn("sft", stages)
            self.assertIn("rl", stages)


if __name__ == "__main__":
    unittest.main()
