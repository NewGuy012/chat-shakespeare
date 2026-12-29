# Chat Shakespeare Architecture and Guide

Chat Shakespeare is a minimal, from-scratch **GPT (Generative Pre-trained Transformer)** in ~5,010 lines of Python across nine modules in [`src/`](../src). It implements the same **Pretraining → SFT → Verifiable-Reward RL** pipeline used by modern LLMs, scaled down to run on a laptop and stay easy to inspect line by line.

## Contents

- [Pipeline Overview](#pipeline-overview)
- [1. Tokenization](#1-tokenization)
- [2. Context Windows and Batching](#2-context-windows-and-batching)
- [3. GPT Model Architecture](#3-gpt-model-architecture)
- [4. Training, SFT, and RL](#4-training-sft-and-rl)
  - [Hardware Presets](#hardware-presets)
- [5. Sampling and Model X-Ray](#5-sampling-and-model-x-ray)
- [6. Beyond Chat Shakespeare: Frontier LLMs](#6-beyond-chat-shakespeare-frontier-llms)
  - [Pretraining, Optimizers, and Scaling](#pretraining-optimizers-and-scaling)
  - [Post-Training, Reasoning, and Adaptation](#post-training-reasoning-and-adaptation)
  - [Frontier Architectures](#frontier-architectures)
  - [Inference Serving and Systems](#inference-serving-and-systems)
  - [Agents, Context Engineering, and Interpretability](#agents-context-engineering-and-interpretability)
- [7. Learn by Doing: 8 Hands-On Experiments](#7-learn-by-doing-8-hands-on-experiments)
- [8. Reference](#8-reference)
  - [Code Reading Map](#code-reading-map)
  - [Hyperparameter Cheat Sheet](#hyperparameter-cheat-sheet)

---

## Pipeline Overview

Every GPT language model does one core task: **given tokens so far, predict the probability of every possible next token.** Learning to predict Shakespeare forces the model to absorb spelling, punctuation, speaker turns (`ROMEO:\n...`), and poetic cadence.

```mermaid
flowchart LR
    A["1. Configure (hyperparameters.py)"] --> B["2. Tokenize (tokenizer.py)"]
    B -->|"tokens (.safetensors)"| C["3. Pretrain GPT (model.py + train.py)"]
    C -->|"base checkpoint"| D["4. Post-Train CLI (sft.py → rl.py)"]
    C -->|"base checkpoint"| E["5. Leaderboard & Load (checkpoint.py + main.py)"]
    D -->|"SFT / RL checkpoint"| E
    E --> F["6. Sample & X-Ray (sample.py + visualize.py)"]
```

[`main.py`](../main.py) connects this flow inside a reactive [marimo](https://marimo.io) studio alongside the terminal CLIs:

1. **Configure** — `TrainConfig.auto()` ([`src/hyperparameters.py`](../src/hyperparameters.py)) picks calibrated optimizer-step defaults for CPU, Apple Silicon, or CUDA (or points `--text-file` at a custom `.txt` corpus).
2. **Tokenize** — `prepare_tokens()` ([`src/tokenizer.py`](../src/tokenizer.py)) fetches Tiny Shakespeare (or splits `--text-file`) and caches `.safetensors` splits + `TextTokenizer` metadata.
3. **Pretrain** — `ensure_checkpoint()` ([`src/train.py`](../src/train.py)) runs next-token pretraining with default early stopping and saves a fingerprinted canonical checkpoint with training history.
4. **Post-Train (CLI)** — [`src/sft.py`](../src/sft.py) teaches single-turn dialogue and `<|endoftext|>` stopping; [`src/rl.py`](../src/rl.py) runs multi-prompt mini-GRPO to polish 2-line rhyming couplets.
5. **Leaderboard & Load** — `list_checkpoints()` and `load_checkpoint()` ([`src/checkpoint.py`](../src/checkpoint.py)) rank `pretrain`, `sft`, and `rl` runs and load canonical `CheckpointMeta` + weights without importing `accelerate`.
6. **Sample & X-Ray** — `sample()` / `sample_with_stats()` ([`src/sample.py`](../src/sample.py)), `GPT.inspect()` ([`src/model.py`](../src/model.py)), and [`src/visualize.py`](../src/visualize.py) power cached-tokenizer live generation, token chips, next-token bars, and attention heatmaps (computing only the active studio tab).

---

## 1. Tokenization

> **Code:** [`src/tokenizer.py`](../src/tokenizer.py)

Tokenizers map text to integer IDs (`encode`) and back (`decode`). Three options are built in:

| Feature | Custom Byte-Level BPE (`bpe`, default) | Character (`char`) | GPT-2 BPE (`gpt2`, `tiktoken`) |
| :--- | :--- | :--- | :--- |
| **Unit** | Learned Shakespeare subwords + `<\|endoftext\|>` | Individual characters | General English subwords + `<\|endoftext\|>` |
| **Tokenizer `vocab_size`** | **1,024** default (`--vocab-size`, min **257**) | **65** (unique chars in Tiny Shakespeare) | **50,257** |
| **Model embedding rows** | **1,024** (aligned to 64 if custom) | **128** (`65` padded to `2 × 64`) | **50,304** (`50,257` padded to `786 × 64`) |
| **Compression** | ~2.4× vs. `char` | 1 char = 1 token | Highest (~3.3× vs. `char`) |
| **Unknown chars** | Handled via byte-level fallback | Raises `ValueError` | Handled via byte-level fallback |
| **Best for** | Scratch training (default) | Inspecting character-level learning | Fine-tuning pretrained GPT-2 |

- **Why 1,024-token Byte-Level BPE?** It gives ~2.4× more play text per `block_size` window than `char`, avoids GPT-2's 50K mostly unused embedding rows, and falls back to 256 raw bytes (+ `<|endoftext|>`, hence `min = 257`) so any UTF-8 prompt works.
- **Pure-Python training, Rust runtime (`TextTokenizer`):** Because `tokenizers>=1.0` removed `BpeTrainer`, `_train_byte_bpe()` learns merges in pure Python, compiles an ordinary-text encoder for corpus splits (matching `tiktoken.encode_ordinary` so literal `<|endoftext|>` in raw text is not split early), and executes encoding/decoding via the compiled `tokenizers` v1.0+ Rust runtime. `load_tokenizer()` returns a unified `TextTokenizer` bundle (`kind`, `vocab_size`, `eot_token_id`, `encode`, `decode`) in a single disk read.
- **64-aligned embeddings:** `pad_vocab_size()` ([`src/hyperparameters.py`](../src/hyperparameters.py)) pads embedding tables up to multiples of 64 for faster GPU/SIMD matmuls without mutating `TrainConfig.vocab_size`; padded IDs are masked to `-inf` during sampling.
- **Splits & custom corpora:** Tiny Shakespeare (`Trelis/tiny-shakespeare`, pinned revision via `huggingface_hub`, multi-GPU safe via `download()`) or `--text-file` (90%/10% split near a newline, keyed by SHA-256 `corpus_id`) is stored as `train.safetensors`, `val.safetensors`, and `meta.json` (plus `tokenizer.json` for BPE). Writes use temp siblings via `atomic_path()` with `meta.json` written last, avoiding `pickle` security risks and half-written caches. `tokens_ready()` verifies complete BPB byte/token counts and `eot_token_id`, allowing `compute_bpb()` to report tokenizer-independent **Bits-Per-Byte (BPB)**.

---

## 2. Context Windows and Batching

> **Code:** `TokenBatcher` in [`src/train.py`](../src/train.py)

Language modeling is **self-supervised**: the target `y` for any context window `x` of length `T = block_size` is the same sequence shifted right by one token:

```text
Tokens:  [ F, i, r, s, t,  , C, i, t ]
Input x: [ F, i, r, s, t,  , C, i ]      (positions 0..7)
Target y:[ i, r, s, t,  , C, i, t ]      (positions 1..8)
```

One `(B, T)` batch yields `B × T` parallel next-token predictions (thanks to the causal mask preventing tokens from peeking ahead). `TokenBatcher` keeps small splits (`<= 256 MB`) resident on the target device for on-device vectorized indexing (avoiding CPU→GPU copies), streams larger splits from CPU RAM (`non_blocking=True` on CUDA), and uses seeded `torch.Generator`s (`iter_eval()` resets its seed every eval for consistent comparisons).

---

## 3. GPT Model Architecture

> **Code:** [`src/model.py`](../src/model.py)

Scratch training defaults to `arch="modern"`, swapping 2019 GPT-2 choices for modern LLM components. Loading `--init-from gpt2` or a saved GPT-2 checkpoint switches automatically to `arch="gpt2"`:

| Component | `modern` (default from scratch) | `gpt2` (auto-enabled for GPT-2 weights) |
| :--- | :--- | :--- |
| **Position encoding** | **RoPE** (Rotary Position Embeddings on Q/K) | Learned `wpe` table |
| **Normalization** | **`RMSNorm`** (pre-norm + QK-Norm) | `LayerNorm` |
| **MLP activation** | **`ReLU²`** (`F.relu(h).square()`) | `GELU` (`approximate="tanh"`) |
| **Linear biases** | `bias=False` | `bias=True` |

```mermaid
flowchart TD
    IN["Token IDs idx — shape (B, T)"] --> EMB["Token Embedding wte (+ wpe in gpt2) + Dropout"]
    EMB --> X0["Hidden Vectors x — shape (B, T, C)"]
    X0 --> BLK["Block × n_layer (Pre-Norm CausalSelfAttention + Pre-Norm MLP)"]
    BLK --> LNF["Final Norm ln_f — shape (B, T, C)"]
    LNF --> HEAD["Linear Head lm_head (weight-tied with wte)"]
    HEAD --> LOGITS["Logits — shape (B, T, vocab_size)"]
```

- **Embeddings & Position (`Transformer`)**: Maps token IDs to vectors of width `C = n_embd`. `modern` applies **RoPE** (`_build_rope_cache`, `_apply_rope`) inside attention so Q·K dot products encode relative distance (requiring even `head_dim = n_embd // n_head`); `gpt2` adds a learned `wpe` table. Both RoPE cos/sin tables and GPT-2's `pos` buffer are registered with `persistent=False` so they move with the device without bloating checkpoints.
- **Transformer Block (`Block`)**: *"Communicate, then think"* with pre-norm and residual highways (`x = x + attn(ln_1(x))`, then `x = x + mlp(ln_2(x))`). Residuals keep gradient flow healthy; `c_proj` weights are scaled by $1/\sqrt{2 \cdot n_{\text{layer}}}$ at init so the residual stream stays bounded across depth.
- **Causal Self-Attention (`CausalSelfAttention`)**: Projects each token into Query (`q`), Key (`k`), and Value (`v`) across `n_head` parallel heads (`head_dim = C // n_head`):

$$
\text{Attention}(Q, K, V) = \text{softmax}\!\left(\frac{Q K^\top}{\sqrt{d_{\text{head}}}} + \text{causal mask}\right) V
$$

  The causal mask blocks attention to future positions (`j > i`). `modern` applies per-head `RMSNorm` (**QK-Norm**) to `q` and `k` before RoPE to stabilize high-LR training. Forward passes use PyTorch's fused `F.scaled_dot_product_attention` (FlashAttention on CUDA when eligible), falling back to explicit scores only when X-Ray (`attn_out`) captures attention maps.
- **MLP (`MLP`)**: Expands `C → 4C`, applies `ReLU²` (`modern`) or `GELU` (`gpt2`), and projects `4C → C` with dropout.
- **Weight Tying & Fast Paths (`GPT.forward`)**: `wte.weight` and `lm_head.weight` share the same matrix. During training (`return_logits=False`), `GPT.forward` returns `(None, loss)` to avoid retaining full logits under autocast; during generation (`targets=None`), it projects only the final position `x[:, [-1], :]` and reuses `KVCache` (or projects `x[:, logits_from:, :]` when RL computes completion-only log-probabilities).
- **Pretrained GPT-2 (`GPT.from_pretrained`)**: Supports `gpt2` (124M), `gpt2-medium` (355M), `gpt2-large` (774M), and `gpt2-xl` (1.5B) directly from pinned HF Hub `model.safetensors` revisions—transposing OpenAI's 4 `Conv1D` weights to `nn.Linear`, padding vocab `50,257 → 50,304`, and cropping context via `crop_block_size()` if `block_size < 1024`.

---

## 4. Training, SFT, and RL

> **Code:** [`src/train.py`](../src/train.py), [`src/sft.py`](../src/sft.py), [`src/rl.py`](../src/rl.py), [`src/checkpoint.py`](../src/checkpoint.py), [`src/hyperparameters.py`](../src/hyperparameters.py)

```mermaid
flowchart LR
    A["1. Sample batch (x, y)"] --> B["2. Forward pass (loss)"]
    B --> C["3. Backward pass (grads)"]
    C --> D["4. Clip norm & LR schedule"]
    D --> E["5. AdamW step"]
    E --> A
```

- **Loss, BPB, & Early Stopping**: Cross-entropy loss scores the true next token as $-\ln(p)$. At step 0, random weights yield loss $\approx \ln(V)$ (~`6.93` for default 1,024-token BPE, ~`4.85` for 65-char padded to 128, ~`10.83` for GPT-2 padded to 50,304). `compute_bpb()` converts `val_loss` into **Bits-Per-Byte**: $\text{BPB} = (\text{val\_loss} / \ln 2) \times (\text{val\_tokens} / \text{val\_bytes})$, enabling apples-to-apples comparisons across tokenizers. `TrainConfig.auto()` presets enable `early_stopping_patience = 4` by default via `EarlyStopper`, snapshotting best validation weights on CPU and restoring them if validation stops improving (pass `--early-stopping 0` to disable).
- **Optimization & Schedule**: `configure_optimizers()` runs fused `AdamW` with `weight_decay = 0.1` on 2D+ weight matrices (Linear weights and embeddings) and `0.0` on 1D biases/norms. `run_optimizer_step()` accumulates `gradient_accumulation_steps` micro-batches per optimizer step, clips gradients at `grad_clip = 1.0`, and applies `get_lr()` linear warmup (`warmup_iters`) followed by cosine decay to `min_lr` (`0.1 × learning_rate`; set `lr_decay_iters=0` for constant LR).

### Hardware Presets

`TrainConfig.auto()` configures model size, batching, precision, and compilation via [Hugging Face Accelerate](https://huggingface.co/docs/accelerate) (also supporting `accelerate launch --multi_gpu`):

| Target | Model (`L / H / C`) | Block | Batch × Accum | LR / Beta2 | Opt Steps | Early Stop | Precision | Compile |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | :--- | :--- |
| `cpu` | 4L / 4H / 128d (~0.92M) | 128 | 16 × 2 | `1.5e-3` / `0.99` | 600 | 4 | `no` (`fp32`) | `False` |
| `mps` | 6L / 6H / 384d (~11.02M) | 256 | 32 × 2 | `1e-3` / `0.99` | 1,000 | 4 | `bf16` (macOS 14+) | `False` |
| `cuda` (`<12GB`) | 6L / 6H / 384d (~11.02M) | 256 | 32 × 2 | `1e-3` / `0.99` | 1,500 | 4 | `bf16` / `fp16` | `True` (`reduce-overhead`) |
| `cuda` (`12–<40GB`) | 6L / 6H / 384d (~11.02M) | 256 | 64 × 1 | `1e-3` / `0.99` | 1,500 | 4 | `bf16` / `fp16` | `True` (`reduce-overhead`) |
| `cuda` (`>=40GB`) | 6L / 6H / 384d (~11.02M) | 256 | 128 × 1 | `1.4e-3` / `0.95` | 750 | 4 | `bf16` / `fp16` | `True` (`reduce-overhead`) |

*(All iteration counts measure **optimizer steps**—each running `gradient_accumulation_steps` micro-batches—so every CUDA tier shares the exact same 24.58M-token budget. CUDA tiers auto-select `bf16` when supported and fall back to `fp16` otherwise.)*

### Caching, Artifacts, and Leaderboard

```text
data/
├── download/                              # Pinned Tiny Shakespeare CSVs
├── tokens/
│   ├── <tokenizer>/                       # train.safetensors, val.safetensors, meta.json (+ tokenizer.json)
│   └── <corpus_id>/<tokenizer>/           # Isolated caches for --text-file corpora
└── checkpoints/
    └── <run-slug>-<12-char-sha256>/       # e.g. scratch-..., gpt2-..., sft-..., or rl-...
        ├── model.safetensors              # Unwrapped model weights
        └── config.json                    # Canonical CheckpointMeta (stage, model, config, metrics, history)
```

`TrainConfig.fingerprint()` hashes training-affecting fields (ignoring `device`, `compile`/`compile_mode`, `log_iters`, `eval_iters`, and host paths) so unchanged runs reuse cached checkpoints unless `--overwrite` is passed. [`src/checkpoint.py`](../src/checkpoint.py) persists a canonical `CheckpointMeta` schema (`stage`, `fingerprint`, `init_from`, `tokenizer`, `token_vocab_size`, `corpus_id`, `model`, `num_params`, stage-specific `config`, `losses`, `metrics`, `history`), stripping host paths (`data_path`, `text_file`, `data_file`) for portability and keeping `sample.py --list` free of `accelerate` imports. `list_checkpoints()` ranks `pretrain` by `val_bpb`, `sft` by `val_loss`, and `rl` by mean `reward`.

### Stage 2: Dialogue SFT (`src/sft.py`)

Pretrained base models ramble across characters endlessly. `extract_dialogue_pairs()` parses consecutive `(Speaker A cue → Speaker B reply)` turns from Tiny Shakespeare (`7,372` train / `978` val pairs, or custom `--data pairs.jsonl`). `encode_sft_pairs()` appends `<|endoftext|>` to the reply and masks prompt and padding targets to `-1` (`F.cross_entropy(..., ignore_index=-1)`), reusing Stage 1's `run_optimizer_step()`, `evaluate_loss()`, and optional `EarlyStopper` (`--early-stopping`) to teach the model to answer as Speaker B and stop cleanly.

### Stage 3: Verifiable-Reward RL (`src/rl.py`)

Starting from an SFT (or base) checkpoint, `train_rl()` runs **mini-GRPO** without a critic or learned reward model:
1. Samples `prompts_per_step = 4` cues per optimizer step (`--prompts-per-step`), generating `group_size = 8` completions per cue (`max_new_tokens = 48`) and accumulating gradients across cues via Accelerate.
2. Scores each rollout in `[0, 1]` using the deterministic `score_couplet()` rubric (clean `<|endoftext|>` stop, no speaker-prefix leak, 2-line count, line length, trigram anti-repetition penalty, and ending-word rhyme).
3. Computes completion-only log-probabilities via `GPT.forward(..., logits_from=prompt_len - 1)`, normalizes advantages within each group, and optimizes `grpo_loss()` with a non-negative Schulman `k3` KL penalty (`kl_coef = 0.05`) against a frozen reference policy. It is *mini*-GRPO because each rollout group gets a single on-policy gradient update—no PPO importance-ratio clipping or multi-epoch reuse. Setting `--kl-coef 0.0` demonstrates **reward hacking** live.

---

## 5. Sampling and Model X-Ray

> **Code:** [`src/sample.py`](../src/sample.py), `GPT.generate_stream` / `GPT.inspect` in [`src/model.py`](../src/model.py), [`src/visualize.py`](../src/visualize.py)

Generation runs autoregressively under `model.eval()` and `torch.no_grad()` (with `bf16`/`fp16` autocast on GPU/MPS):
- **KV Cache & Sliding Window (`KVCache`)**: Prefills the prompt once (`pos_offset=0`), then decodes one token at a time reusing cached Keys/Values. Past `block_size`, it slides the window to `max(block_size // 2, 1)` tokens and re-prefills so scenes can grow arbitrarily long.
- **Decoding Controls**:
  - `temperature`: `0.0` picks `argmax` greedily; `< 1.0` sharpens choices; `> 1.0` increases randomness.
  - `top_k` / `top_p`: Restricts to top-`k` tokens or the smallest probability mass summing to `top_p` (nucleus sampling).
  - `valid_vocab_size` & `stop_on_eot`: Masks padded vocab indices to `-inf`; halts on `<|endoftext|>` when `--stop-on-eot` is enabled.
  - **Streaming**: `sample_stream()` buffers partial UTF-8 BPE byte tokens so multibyte characters render cleanly; `--interactive` starts a fast multi-prompt REPL.
- **Live X-Ray (`GPT.inspect`)**: Runs one forward pass to populate [`main.py`](../main.py)'s X-Ray tab with colored token chips, post-filter next-token probabilities, and per-layer/per-head causal attention heatmaps.

---

## 6. Beyond Chat Shakespeare: Frontier LLMs

Frontier models (e.g., Gemini 4) use the exact same next-token foundation and post-training loop, scaled across data, architectures, and agent harnesses:

```mermaid
flowchart LR
    A["1. Pretraining (src/train.py)"] --> B["2. SFT (src/sft.py)"]
    B --> C["3. Verifiable-Reward RL (src/rl.py)"]
    C --> D["Frontier LLM (e.g., Gemini 4)"]
    D --> E["Agent System (Harness, MCP, Skills)"]
```

| Dimension | Chat Shakespeare | Frontier LLMs (e.g., Gemini 4) |
| :--- | :--- | :--- |
| **Pipeline** | Pretraining + Dialogue SFT + Couplet GRPO | Pretraining + Long-context + SFT + RL |
| **Data & Modalities** | ~1.34 MB text | Trillions of tokens (text, code, images, audio, video) |
| **Context (`block_size`)** | 128–256 tokens | Up to **1M+ tokens** |
| **Architecture** | Small dense GPT (~1M–11M params) | Large **Sparse MoE** + compressed-KV attention |
| **Interaction** | Completion, single-turn dialogue (SFT), and rhyming couplets (RL) | Multi-turn chat, tool use, adaptive "thinking" |
| **Hardware** | CPU, Apple Silicon, or 1–8 GPUs | Thousands of GPUs/TPUs |

### Pretraining, Optimizers, and Scaling

- **Data, Synthetic Corpora, and Mid-Training**: Trillion-token filtered and deduplicated mixes (web, code, math, multilingual) paired with curated **synthetic data**; a **mid-training** phase anneals onto high-quality reasoning/code corpora while adjusting RoPE frequencies for long-context extension.
- **LR Schedules (`get_lr()`)**: Beyond fixed-horizon cosine decay ([`src/train.py`](../src/train.py)), many frontier runs use **WSD (Warmup–Stable–Decay)** schedules so checkpoints stay reusable and annealing branches can fork without restarting from step 0.
- **Optimizers and Low Precision (`configure_optimizers()`)**: Alongside fused AdamW ([`src/model.py`](../src/model.py)), **Muon** (Newton-Schulz orthogonalized updates on 2D matrices) speeds convergence and stabilizes large runs. Native **FP8** and **FP4 / NVFP4** training (with outlier transforms) replace `bf16`/`fp16` on newer accelerators to multiply throughput.
- **5D Parallelism, Over-Training, and Multimodality**: Clusters combine **Data** (incl. FSDP/ZeRO), **Tensor**, **Pipeline**, **Context Parallelism (CP)** for long sequences, and **Expert Parallelism (EP)** for MoE. Models are routinely **over-trained** past Chinchilla-optimal token counts to shrink serving cost, with **native multimodal tokenization** (images, audio, video) entering one shared Transformer.

### Post-Training, Reasoning, and Adaptation

- **Templates and Preference Alignment**: Multi-turn chat and tool-call templates scale [`src/sft.py`](../src/sft.py)'s `-1` target masking to assistant-only spans, followed by preference alignment (**RLHF** / **DPO**) for tone, helpfulness, and safety.
- **RLVR and GRPO Successors**: **Verifiable-reward RL** (unit tests, math checkers, schema validators) scales [`src/rl.py`](../src/rl.py)'s mini-GRPO with **DAPO** (decoupled clipping, dynamic sampling, token-level loss), **Dr. GRPO** (removing length/std bias), and **GSPO** (sequence-level group optimization) to stabilize long-horizon reasoning runs.
- **Test-Time Compute and Agentic RL**: Models spend **adaptive internal "thinking" tokens** scaled to problem difficulty and train via **multi-turn agentic RL** inside live code, terminal, and browser sandboxes.
- **Distillation and Lightweight Adaptation**: **Reasoning / on-policy distillation** transfers frontier capabilities into fast smaller models, while **LoRA / QLoRA** adapt frozen base weights on a single GPU without full fine-tuning.

### Frontier Architectures

- **Fine-Grained Sparse MoE and Gated MLPs**: Routing each token to a small subset of **routed experts** alongside **shared experts** (with auxiliary-loss-free load balancing) decouples total capacity from active FLOPs per token; **SwiGLU** gated MLPs replace [`src/model.py`](../src/model.py)'s dense `ReLU²` MLP.
- **Memory-Efficient and Hybrid Attention**: Alongside **QK-Norm**, frontier models cut KV-cache memory via **GQA** and DeepSeek-style **MLA** (low-rank KV compression). **Hybrid linear/SSM** (e.g., Mamba-2, Gated DeltaNet) interleaved with full attention, plus **native / dynamic sparse attention** (e.g., NSA, DeepSeek Sparse Attention / **DSA**), approach $O(T)$ long-context scaling.
- **Beyond Next-Token Dense Transformers**: **Multi-token prediction (MTP)** auxiliary heads improve training signal and draft speed; emerging **block/masked diffusion LLMs** decode tokens in parallel, and **byte-level latent models** explore replacing static BPE vocabularies altogether.

### Inference Serving and Systems

- **Disaggregated Prefill–Decode (PD)**: Production serving separates compute-bound prompt prefill from HBM-bandwidth-bound decode—splitting the two phases combined inside `GPT.generate_stream()`'s `KVCache` loop ([`src/model.py`](../src/model.py)) onto dedicated pools connected via fast interconnects.
- **KV Management and Batching**: **PagedAttention** eliminates KV-cache fragmentation, **RadixAttention / KV prefix caching** reuses shared system/codebase prefixes across requests, and **continuous batching** keeps GPU utilization high under uneven turn lengths.
- **Speculative Decoding, Quantization, and Constrained Output**: **Speculative decoding** drafts multiple tokens cheaply and verifies them in one parallel pass without changing the output distribution; **`FP8` / `INT4` / `FP4`** quantization shrinks weights and KV caches; grammar/schema-constrained **structured outputs** generalize `valid_vocab_size` logit masking—all orchestrated by engines like **vLLM** and **SGLang**.

### Agents, Context Engineering, and Interpretability

- **Agent Harnesses, Computer Use, and Security**: Production wrappers turn [`src/sample.py`](../src/sample.py)'s single pass into an **observe–think–act** loop with tool permissions and sandboxed **computer use** (terminal, browser, GUI), defended against prompt injection via least-privilege boundaries and isolation.
- **Context Engineering and RAG**: Rather than stuffing everything into a 1M-token window (which degrades into **context rot**), systems actively **write, select, compress/compact, and isolate** state across turns with **cache-aware prompt layouts** and **RAG** retrieval.
- **Open Standards and Orchestration**: **MCP** standardizes agent-to-tool connections, **A2A** handles agent-to-agent delegation across vendors, **`AGENTS.md`** encodes concise repository conventions, **Skills** package on-demand workflows, and **orchestration** coordinates parallel subagents in isolated workspaces.
- **Evals and Mechanistic Interpretability**: Automated task **evals** (coding, math, safety, multi-step tool use) measure real capability beyond `val_bpb`, while **mechanistic interpretability** (feature probing, sparse autoencoders) scales up the attention and next-token probability visibility shown in [`main.py`](../main.py)'s **X-Ray** tab.

---

## 7. Learn by Doing: 8 Hands-On Experiments

Launch the studio with `uv run marimo edit main.py` (changing `TrainConfig` automatically keys a new folder under `data/checkpoints/`):

1. **Watch language emerge**: Compare `TrainConfig.auto(max_iters=10)`, `200`, and `1000` (or `src/train.py --max-iters ...`). Step 0 starts near $\ln(1024) \approx 6.93$; formatting (`KING:`) appears first, then grammar and cadence.
2. **Feel decoding controls live**: Keep a loaded checkpoint in [`main.py`](../main.py) and drag `temperature` (`0.0` greedy, `0.3` focused, `0.95` balanced, `1.8` chaotic), `top_k`, and `top_p` while locking `seed=42` and watching X-Ray probabilities shift.
3. **Trigger & catch overfitting**: Train with `dropout=0.0, weight_decay=0.0, early_stopping_patience=0` until `val loss` climbs while `train loss` drops, then enable `dropout=0.2` or `--early-stopping 4`.
4. **Goldfish memory**: Compare `block_size=16` vs. `256`—short context handles local spelling but forgets who is speaking.
5. **Inspect disk artifacts**: Open `data/tokens/bpe-1024/meta.json` (`tokenizer.json`) and `data/checkpoints/<run>/config.json` to see portable configs, fingerprints, BPB stats, and `history`.
6. **Fine-tune GPT-2**: Run `uv run python src/train.py --init-from gpt2 --lr 3e-4 --max-iters 200` and compare adaptation speed vs. scratch training (or test classic `--arch gpt2` from scratch).
7. **Stage 2 SFT**: Run `uv run python src/sft.py --max-iters 150`, locate the new `sft-...` checkpoint name with `uv run python src/sample.py --list`, then run `uv run python src/sample.py --checkpoint <sft-dir> --interactive --stop-on-eot`—watch `clean_stop_rate` climb from ~0% as the model learns to end its turn.
8. **Stage 3 RL & reward hacking**: Run `uv run python src/rl.py --max-iters 60` and inspect the RL chart in [`main.py`](../main.py). Re-run with `--kl-coef 0.0` to watch reward spike while `kl` explodes and outputs collapse into formatting hacks!

---

## 8. Reference

### Code Reading Map

| Order | File | Lines | Responsibility |
| :---: | :--- | ---: | :--- |
| 1 | [`src/hyperparameters.py`](../src/hyperparameters.py) | 733 | Constants, calibrated optimizer-step presets, validation, atomic JSON I/O, `corpus_id` hashing, `TrainConfig` |
| 2 | [`src/tokenizer.py`](../src/tokenizer.py) | 526 | `TextTokenizer`, Tiny Shakespeare & `--text-file` loading, BPE / char / GPT-2 tokenizers, BPB, `safetensors` cache |
| 3 | [`src/model.py`](../src/model.py) | 775 | `modern` & `gpt2` blocks, `KVCache`, `logits_from`, streaming/top-p/greedy sampling, `inspect`, `from_pretrained` |
| 4 | [`src/checkpoint.py`](../src/checkpoint.py) | 380 | Canonical `CheckpointMeta`, `accelerate`-free save/load, leaderboard ranking/formatting, checkpoint resolution |
| 5 | [`src/train.py`](../src/train.py) | 647 | `build_accelerator`, shared optimizer-step/eval/`EarlyStopper` helpers, `TokenBatcher`, Stage 1 pretrain CLI |
| 6 | [`src/sft.py`](../src/sft.py) | 654 | Stage 2 dialogue-turn SFT, `-1` target masking, optional early stopping, clean-stop metrics, CLI |
| 7 | [`src/rl.py`](../src/rl.py) | 569 | Stage 3 multi-prompt mini-GRPO, completion-only `token_logprobs`, couplet rubric, `k3` KL penalty, CLI |
| 8 | [`src/sample.py`](../src/sample.py) | 430 | `encode_prompt`, `sample_with_stats`, UTF-8 streaming, interactive REPL, `accelerate`-free `--list`, CLI |
| 9 | [`src/visualize.py`](../src/visualize.py) | 299 | Altair loss/RL curves, next-token bars, attention heatmaps, token chips, leaderboard view |
| 10 | [`main.py`](../main.py) | 535 | Reactive marimo studio with cached tokenizer, active-tab-only Generate/X-Ray, and live token throughput |
| 11 | [`tests/test_pipeline.py`](../tests/test_pipeline.py) | 1,514 | Modular unit & E2E tests covering tokenizers, checkpoints, model, pretrain, SFT/RL, sampling/studio, and MPS |

### Hyperparameter Cheat Sheet

| Parameter | Config | Purpose & Effect |
| :--- | :--- | :--- |
| `arch` | `TrainConfig` | `modern` (RoPE, `RMSNorm`, QK-Norm, `ReLU²`) or `gpt2` (learned `wpe`, `LayerNorm`, `GELU`) |
| `init_from` | `TrainConfig` | `scratch`, HF model (`gpt2`..`gpt2-xl`), or local checkpoint dir |
| `text_file` / `corpus_id` | `TrainConfig` | Local UTF-8 `.txt` path & content-hashed ID (`data/tokens/<corpus_id>/`) |
| `tokenizer` / `vocab_size` | `TrainConfig` | `bpe` (target vocab `>= 257`, default `1024`), `char`, or `gpt2` (`50304`); model rows 64-aligned at init |
| `n_layer` / `n_head` / `n_embd` | `TrainConfig` | Depth, attention heads (`n_embd % n_head == 0`; even `head_dim` for RoPE), and hidden width |
| `block_size` | `TrainConfig` | Context window `T` (cropped automatically if resuming from a larger pretrained context) |
| `bias` / `dropout` | `TrainConfig` | Linear/norm bias toggle and dropout rate |
| `batch_size` / `gradient_accumulation_steps` | `TrainConfig` | Micro-batch `B` and accumulation steps per optimizer step (`effective_batch = B × accum`) |
| `learning_rate` / `min_lr` / `warmup_iters` / `lr_decay_iters` | `TrainConfig` | Peak LR, cosine floor, linear warmup optimizer steps, decay horizon (`0` = constant LR) |
| `max_iters` / `early_stopping_patience` | `TrainConfig` | Total optimizer steps and eval rounds before restoring best val weights (`4` in `auto()`; `0` disables) |
| `weight_decay` / `grad_clip` | `TrainConfig` | L2 shrinkage on 2D+ weights and max gradient norm |
| `mixed_precision` / `compile` / `compile_mode` | `TrainConfig` | `no` (`fp32`), `bf16`, `fp16` (MPS supports `bf16`/`no`), and `torch.compile` settings |
| `seed` | `TrainConfig` / `SampleConfig` | RNG seed (`42` default in training; `None` by default in sampling) |
| `start` / `num_samples` / `max_new_tokens` | `SampleConfig` | Prompt text, parallel sequences, and max generated tokens |
| `temperature` / `top_k` / `top_p` | `SampleConfig` | `0.0` greedy or sampling temp, top-`k` (`None` off; `0` in CLI/UI), nucleus mass (`0 < p <= 1`; `0` in CLI/REPL or `1.0` in UI disables) |
| `stop_on_eot` / `stream` | `SampleConfig` | Stop at `<\|endoftext\|>` and yield decoded text incrementally |
| `data_file` / `eval_samples` / `early_stopping_patience` | `SFTConfig` | Custom JSONL prompt/response path (`--data`), val cues scored for `clean_stop_rate`/`no_leak_rate`, and optional early stopping (`0` disables) |
| `learning_rate` / `weight_decay` | `SFTConfig` | Fine-tuning LR (`2e-4` default, `min_lr = 0.1 × lr`; `3e-5` in `RLConfig`) and weight decay (`0.01`; `0.0` in `RLConfig`) |
| `prompts_per_step` / `group_size` / `kl_coef` / `max_new_tokens` / `temperature` / `top_k` / `eval_prompts` | `RLConfig` | Cues accumulated per step (`4`), rollouts per cue (`8`), `k3` KL penalty (`0.05`; `0.0` disables), rollout cap (`48`), sampling (`0.9` / `50`; `None` or CLI `0` disables `top_k`), and val cues scored (`16`) |
