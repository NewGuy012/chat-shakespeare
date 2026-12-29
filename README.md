<h1 align="center">
  <img src="docs/logo.png" alt="Chat Shakespeare logo" width="44" valign="middle" />&nbsp; Chat Shakespeare
</h1>

<p align="center">
  A minimal GPT language model built from scratch in PyTorch. Train on Shakespeare and generate plays in a <a href="https://marimo.io">marimo</a> studio or the terminal.
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Python-%3E%3D3.14-3776AB?logo=python&logoColor=white" alt="Python >=3.14" />
  <img src="https://img.shields.io/badge/PyTorch-%3E%3D2.15-EE4C2C?logo=pytorch&logoColor=white" alt="PyTorch >=2.15" />
  <img src="https://img.shields.io/badge/Accelerate-%3E%3D1.16-FFD21E?logo=huggingface&logoColor=000" alt="Accelerate >=1.16" />
  <img src="https://img.shields.io/badge/safetensors-%3E%3D0.8-0EA5E9" alt="safetensors >=0.8" />
  <img src="https://img.shields.io/badge/marimo-%3E%3D0.26-1C7D78" alt="marimo >=0.26" />
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-BSD--2--Clause-2563EB" alt="BSD-2-Clause License" /></a>
  <a href="https://molab.marimo.io/github/NewGuy012/chat-shakespeare/blob/master/main.py"><img src="https://marimo.io/molab-shield.svg" alt="Open in molab" /></a>
</p>

- **Studio or CLI**: Run [`main.py`](main.py) for an interactive marimo UI (leaderboard, training curves, sampling, and token/attention X-Ray) or use the scripts in [`src/`](src).
- **Hardware-aware**: Auto-tunes model size, batching, and precision for CPU, Apple Silicon (`mps`), or NVIDIA GPUs (`cuda`).
- **Full 3-stage LLM pipeline**: Pretrain from scratch (or `--text-file`), fine-tune dialogue turns with **SFT** ([`src/sft.py`](src/sft.py)), and polish rhyming couplets with **mini-GRPO RL** ([`src/rl.py`](src/rl.py)).

> **How it works:** Read **[`docs/architecture.md`](docs/architecture.md)** for a concise guide to the architecture, tokenization, training/SFT/RL stages, 8 hands-on experiments, and code map.

| Interactive marimo studio ([`main.py`](main.py)) | Terminal training & sampling |
| :---: | :---: |
| <img src="docs/marimo-notebook.png" alt="marimo studio UI" width="400" /> | <img src="docs/cli-sample.png" alt="CLI training and sample output" width="400" /> |

## Quickstart

Requires Python `>=3.14` and [`uv`](https://docs.astral.sh/uv/).

```bash
git clone https://github.com/NewGuy012/chat-shakespeare.git
cd chat-shakespeare
uv sync
```

### Interactive Studio (Recommended)

```bash
uv run marimo edit main.py
# Or run as a read-only app:
uv run marimo run main.py
```

Opens the reactive studio with automatic dataset/checkpoint caching (also available on [marimo molab](https://molab.marimo.io/github/NewGuy012/chat-shakespeare/blob/master/main.py)).

### Terminal Pipeline

```bash
# Stage 1: Pretrain with hardware-aware defaults
uv run python src/train.py

# Stage 2 (optional): Single-turn dialogue SFT & clean <|endoftext|> stopping
uv run python src/sft.py --max-iters 150

# Stage 3 (optional): 2-line rhyming couplet RL via mini-GRPO (try --kl-coef 0.0 for reward hacking)
uv run python src/rl.py --max-iters 60

# Generate text, launch an interactive prompt REPL, or rank checkpoints
uv run python src/sample.py --prompt $'ROMEO:\n'
uv run python src/sample.py --interactive
uv run python src/sample.py --list
```

<details>
<summary>More CLI options, custom corpora, multi-GPU, tests, and CUDA tips</summary>

```bash
# Custom corpus, pretrained GPT-2 fine-tuning, classic GPT-2 arch, or disable early stopping
uv run python src/train.py --text-file path/to/corpus.txt
uv run python src/train.py --init-from gpt2 --lr 3e-4
uv run python src/train.py --arch gpt2 --early-stopping 0

# Sampling modes: greedy, nucleus + seed + stop-on-EOT
uv run python src/sample.py --prompt $'HAMLET:\n' --temperature 0
uv run python src/sample.py --prompt $'ROMEO:\n' --top-p 0.9 --seed 42 --stop-on-eot

# Multi-GPU or forced CPU via Accelerate
uv run accelerate launch --multi_gpu --mixed_precision bf16 src/train.py
uv run accelerate launch --cpu src/train.py

# Inspect all flags or run the test suite
uv run python src/train.py --help   # also sft.py, rl.py, sample.py
uv run python -m unittest discover -s tests
```

- **Cloud GPU note:** First CUDA runs take extra time compiling kernels (`--no-compile` skips this for quick checks). PyTorch's default PyPI Linux wheels bundle CUDA 13; if your host requires CUDA 12, add a PyTorch `cu12x` `[[tool.uv.index]]` / `[tool.uv.sources]` override in [`pyproject.toml`](pyproject.toml).

</details>

## Hardware Defaults & Project Layout

| Hardware | Model Size | Context | Precision |
| :--- | :--- | ---: | :--- |
| CPU | ~0.92M params (`4` layers) | 128 | `fp32` |
| Apple Silicon (`mps`) | ~11.02M params (`6` layers) | 256 | `bf16` (macOS 14+) |
| NVIDIA GPU (`cuda`) | ~11.02M params (`6` layers) | 256 | `bf16` / `fp16` |

- [`main.py`](main.py) — Interactive marimo studio
- [`src/`](src) — Configs, canonical checkpoints, tokenization, GPT model, pretraining, SFT, RL, sampling CLI, and Altair charts
- [`docs/architecture.md`](docs/architecture.md) — Architecture guide, [hardware preset details](docs/architecture.md#hardware-presets), 8 experiments, and [code reading map](docs/architecture.md#code-reading-map)
- `data/` — Cached downloads, tokenized splits, and checkpoints (created on first run)

---

BSD 2-Clause [LICENSE](LICENSE) · Moses Yoo · Inspired by Andrej Karpathy's [nanoGPT](https://github.com/karpathy/nanoGPT) and Zero to Hero series.
