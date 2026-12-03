<h1 align="center">
  <img src="docs/logo.png" alt="Chat Shakespeare logo" width="44" valign="middle" />&nbsp; Chat Shakespeare
</h1>

<p align="center">
  A small GPT language model built from scratch in PyTorch. Train it on Shakespeare and generate new plays in a <a href="https://marimo.io">marimo</a> notebook or from your terminal.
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

- **Notebook or terminal**: Run [`main.py`](main.py) as an interactive marimo studio (checkpoint leaderboard, loss/reward curves, and token/attention X-Ray), or use the CLI scripts in [`src/`](src).
- **Works on your hardware**: Automatically picks a good model size and speed settings for your CPU, Mac (Apple Silicon), or NVIDIA GPU.
- **Full 3-stage pipeline**: Pretrain from scratch (or on `--text-file`), fine-tune dialogue turns with **SFT** ([`src/sft.py`](src/sft.py)), and polish rhyming couplets with **mini-GRPO RL** ([`src/rl.py`](src/rl.py)).

> **New to LLMs?** Read **[`docs/concepts.md`](docs/concepts.md)** for a plain-English guide to how GPT works (tokens, attention, pretraining, SFT, RL, and text generation), 8 hands-on experiments, and how modern frontier LLMs build on these basics.

| Interactive marimo notebook ([`main.py`](main.py)) | Terminal training & text generation on Mac (Apple Silicon) |
| :---: | :---: |
| <img src="docs/marimo-notebook.png" alt="marimo notebook training and sample output" width="400" /> | <img src="docs/cli-sample.png" alt="CLI training and sample output" width="400" /> |

## Quickstart

Requires Python `>=3.14` and [`uv`](https://docs.astral.sh/uv/) (which sets up the environment and packages for you).

### 1. Install

```bash
git clone https://github.com/NewGuy012/chat-shakespeare.git
cd chat-shakespeare
uv sync
```

### 2. Run the Interactive Studio (Recommended)

```bash
uv run marimo edit main.py
# Or launch directly as an interactive web app:
uv run marimo run main.py
```

This opens a reactive studio that downloads Shakespeare, prepares the text, trains your model, and lets you switch checkpoints from the leaderboard, inspect train/val loss curves, tweak generation controls (`temperature`, `top_k`, `top_p`, `seed`), and open the **X-Ray** tab to view token chips, live next-token probabilities, and attention heatmaps—saved progress is reused automatically. Or view/open [`main.py` in marimo molab](https://molab.marimo.io/github/NewGuy012/chat-shakespeare/blob/master/main.py).

### 3. Or Train & Generate in the Terminal

```bash
# Train with automatic settings for your machine
uv run python src/train.py

# Stream generated Shakespeare from the trained model
uv run python src/sample.py --prompt $'ROMEO:\n'

# Or start an interactive prompt REPL, or rank saved checkpoints
uv run python src/sample.py --interactive
uv run python src/sample.py --list
```

Want to run Stage 2 (**SFT** for single-turn dialogue), Stage 3 (**RL / mini-GRPO** for 2-line rhyming couplets), train on your own text file, or fine-tune pretrained GPT-2?

```bash
# Stage 2: Teach single-turn dialogue & clean <|endoftext|> stopping (zero extra data)
uv run python src/sft.py --max-iters 150

# Stage 3: Optimize 2-line rhyming couplets via verifiable-reward GRPO (try --kl-coef 0.0 to see reward hacking!)
uv run python src/rl.py --max-iters 60

# Bring your own text file, or fine-tune pretrained GPT-2
uv run python src/train.py --text-file path/to/corpus.txt
uv run python src/train.py --init-from gpt2 --lr 3e-4
```

<details>
<summary>More options: sampling controls, multiple GPUs, tests, and cloud GPU tips</summary>

```bash
# Use the classic GPT-2 design, or stop early if training stops improving
uv run python src/train.py --arch gpt2 --early-stopping 3

# Greedy decoding (temperature=0), nucleus sampling (top-p), or reproducible seed
uv run python src/sample.py --prompt $'HAMLET:\n' --temperature 0
uv run python src/sample.py --prompt $'ROMEO:\n' --top-p 0.9 --seed 42 --stop-on-eot

# Run on multiple GPUs, or force CPU mode
uv run accelerate launch --multi_gpu --mixed_precision bf16 src/train.py
uv run accelerate launch --cpu src/train.py

# See all command-line options
uv run python src/train.py --help
uv run python src/sft.py --help
uv run python src/rl.py --help
uv run python src/sample.py --help

# Run tests
uv run python -m unittest discover -s tests
```

- **Cloud GPU tips:** The first GPU run takes a little longer while PyTorch optimizes code for your graphics card—pass `--no-compile` to skip this for quick tests, or keep your cache folder on persistent storage so restarts stay fast. Linux installs PyTorch for CUDA 13 by default; if a cloud GPU uses CUDA 12, configure a CUDA 12 PyTorch source in [`pyproject.toml`](pyproject.toml).

</details>

## Default Settings by Hardware & Project Files

The code automatically scales the model to fit your device (and adjusts batch size for NVIDIA GPU memory):

| Hardware | Model Size | Context Length | Precision |
| :--- | :--- | ---: | :--- |
| CPU | ~0.92M params (`4` layers) | 128 tokens | Standard (`fp32`) |
| Apple Silicon Mac | ~11.02M params (`6` layers) | 256 tokens | Fast 16-bit (`bf16`) |
| NVIDIA GPU | ~11.02M params (`6` layers) | 256 tokens | Fast 16-bit (`bf16` / `fp16`) |

- [`main.py`](main.py) — Interactive marimo studio (configure, train, leaderboard, playground, and X-Ray)
- [`src/`](src) — Core Python code for tokenizing, model building, pretraining, SFT, RL, sampling CLI, and charts
- [`docs/concepts.md`](docs/concepts.md) — Beginner's guide, 8 hands-on experiments, full [hardware preset details](docs/concepts.md#44-hardware-tricks-presets-mixed-precision-accumulation-and-accelerate), and [code reading map](docs/concepts.md#code-reading-map)
- `data/` — Downloaded text, tokens, and saved models (created automatically on first run)

---

BSD 2-Clause [LICENSE](LICENSE) · Moses Yoo · Inspired by Andrej Karpathy's [nanoGPT](https://github.com/karpathy/nanoGPT) and Zero to Hero series.
