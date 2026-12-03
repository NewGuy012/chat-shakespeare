# How Chat Shakespeare Works: A Beginner's Guide to Building an LLM

Chat Shakespeare is a minimal, from-scratch **GPT (Generative Pre-trained Transformer)** written in ~4,490 lines of readable Python across eight modules in [`src/`](../src). It implements the exact same **Pretraining → SFT → Verifiable-Reward RL** pipeline used by modern Large Language Models (LLMs) — just scaled down so you can train one on your own laptop, inspect every line of code, and learn by experimenting.

You don't need a PhD or a heavy math background to follow along. If you know basic Python and have heard of arrays (tensors), you're ready.

---

## Table of Contents

- [The Big Picture: What Is an LLM Actually Doing?](#the-big-picture-what-is-an-llm-actually-doing)
- [Step 1: Tokenization (Turning Text into Numbers)](#step-1-tokenization-turning-text-into-numbers)
- [Step 2: Training Data (Context Windows and Shifted Targets)](#step-2-training-data-context-windows-and-shifted-targets)
- [Step 3: Inside the GPT Architecture](#step-3-inside-the-gpt-architecture)
  - [3.1 Embeddings: Meaning and Position](#31-embeddings-meaning-and-position)
  - [3.2 The Transformer Block: Communicate, Then Think](#32-the-transformer-block-communicate-then-think)
  - [3.3 Causal Self-Attention: Looking Backward for Context](#33-causal-self-attention-looking-backward-for-context)
  - [3.4 The MLP: Thinking About What Was Gathered](#34-the-mlp-thinking-about-what-was-gathered)
  - [3.5 Residual Connections and Normalization](#35-residual-connections-and-normalization)
  - [3.6 Predicting the Next Token and Weight Tying](#36-predicting-the-next-token-and-weight-tying)
  - [3.7 Bonus: Loading Real Pretrained GPT-2 Weights](#37-bonus-loading-real-pretrained-gpt-2-weights)
- [Step 4: Training (How the Model Actually Learns)](#step-4-training-how-the-model-actually-learns)
  - [4.1 Cross-Entropy Loss: Measuring Surprise](#41-cross-entropy-loss-measuring-surprise)
  - [4.2 Backpropagation, AdamW, and Gradient Clipping](#42-backpropagation-adamw-and-gradient-clipping)
  - [4.3 Learning Rate Schedule: Warmup and Cosine Decay](#43-learning-rate-schedule-warmup-and-cosine-decay)
  - [4.4 Hardware Tricks: Presets, Mixed Precision, Accumulation, and Accelerate](#44-hardware-tricks-presets-mixed-precision-accumulation-and-accelerate)
  - [4.5 Smart Caching, Portable Checkpoints, and Leaderboard](#45-smart-caching-portable-checkpoints-and-leaderboard)
- [Step 5: Sampling (Generating New Shakespeare)](#step-5-sampling-generating-new-shakespeare)
- [Beyond Chat Shakespeare: How Frontier LLMs Like Gemini 4 Are Trained](#beyond-chat-shakespeare-how-frontier-llms-like-gemini-4-are-trained)
  - [Pretraining at Frontier Scale: Data, Long Context, and Multimodality](#pretraining-at-frontier-scale-data-long-context-and-multimodality)
  - [Supervised Fine-Tuning (SFT): Turning Autocomplete into a Conversation](#supervised-fine-tuning-sft-turning-autocomplete-into-a-conversation)
  - [Post-Training with Reinforcement Learning: Alignment and Reasoning](#post-training-with-reinforcement-learning-alignment-and-reasoning)
  - [Latest Neural Network Architectures: MoE, Smarter Attention, and Beyond](#latest-neural-network-architectures-moe-smarter-attention-and-beyond)
  - [From Model to Agent: Harnesses, MCP, Skills, and Orchestration](#from-model-to-agent-harnesses-mcp-skills-and-orchestration)
- [Learn by Doing: 8 Hands-On Experiments](#learn-by-doing-8-hands-on-experiments)
- [Code Reading Map](#code-reading-map)
- [Hyperparameter Cheat Sheet](#hyperparameter-cheat-sheet)

---

## The Big Picture: What Is an LLM Actually Doing?

Under the hood, every GPT-style LLM has one surprisingly simple job:

> **Given some text so far, predict the probability of every possible next piece of text (token).**

That's it! When you feed `"ROMEO:\nO, she doth teach the torches to burn "`, the model outputs a score for every token it knows. A well-trained model puts a high probability on `"bright"` (or `"b"` if you choose the character-level tokenizer), and tiny probabilities on `"?"` or `"z"`.

What makes this magical is what emerges as a side effect. To get really good at guessing the next token of Shakespeare, the model *has* to learn:
- Spelling and English words
- Punctuation and capitalization
- Play formatting (`CHARACTER NAME:\nDialogue...`)
- Poetic rhythm and dramatic tone

### The Full Pipeline in This Repo

```mermaid
flowchart LR
    A["1. Configure (hyperparameters.py)"] --> B["2. Tokenize (tokenizer.py)"]
    B -->|"tokens (.safetensors)"| C["3. Pretrain GPT (model.py + train.py)"]
    C -->|"base checkpoint"| D["4. Post-Train CLI (sft.py → rl.py)"]
    C -->|"base checkpoint"| E["5. Leaderboard & Load (train.py + main.py)"]
    D -->|"SFT / RL checkpoint"| E
    E --> F["6. Sample & X-Ray (sample.py + visualize.py)"]
```

[`main.py`](../main.py) connects configuration, tokenization, pretraining, checkpoint leaderboard loading, and interactive sampling/X-Ray inside a [marimo](https://marimo.io) studio, alongside optional CLI post-training:
1. **Configure** — [`TrainConfig.auto()`](../src/hyperparameters.py#L597-L664) picks hardware-aware defaults for your CPU, Apple Silicon, or CUDA GPU (or points `--text-file` at your own `.txt` corpus).
2. **Tokenize** — [`prepare_tokens()`](../src/tokenizer.py#L268-L291) downloads Tiny Shakespeare (or splits a custom text file) and tokenizes it once, reusing the cache on future runs.
3. **Train** — [`ensure_checkpoint()`](../src/train.py#L525-L537) trains the model and saves a fingerprinted checkpoint with step-by-step loss history (or skips straight to the cache).
4. **Post-Train (Optional CLI)** — [`src/sft.py`](../src/sft.py) teaches clean single-turn dialogue & `<|endoftext|>` stopping, and [`src/rl.py`](../src/rl.py) runs mini-GRPO to polish 2-line rhyming couplets.
5. **Leaderboard & Load** — [`list_checkpoints()`](../src/train.py#L559-L630) ranks local runs across `pretrain`, `sft`, and `rl` stages, and [`load_checkpoint()`](../src/train.py#L218-L251) loads the selected model alongside its stage-specific training curves.
6. **Playground & X-Ray** — [`sample()`](../src/sample.py#L134-L194) and [`GPT.inspect()`](../src/model.py#L710-L755) power live generation controls (`temperature`, `top_k`, `top_p`, `seed`, `stop_on_eot`) plus colored token chips, next-token probability bars, and per-head attention heatmaps via [`src/visualize.py`](../src/visualize.py).

---

## Step 1: Tokenization (Turning Text into Numbers)

> **Code:** [`src/tokenizer.py`](../src/tokenizer.py)

Neural networks can only do math on numbers, not text. A **tokenizer** is the translator between human text and integer IDs:

- **`encode(text)`**: converts text into a list of integer token IDs (e.g., subword chunks in BPE, or individual letters in character mode).
- **`decode(ids)`**: converts those token IDs right back into readable text.

The set of all unique symbols a tokenizer knows is its **vocabulary**, and its size is called `vocab_size`.

Chat Shakespeare includes **three tokenizers** so you can compare custom subword, character-level, and pretrained tokenization:

| Feature | Custom Byte-Level BPE (`tokenize_bpe`, default) | Character-level (`tokenize_char`) | GPT-2 BPE (`tokenize_gpt2`, via `tiktoken`) |
| :--- | :--- | :--- | :--- |
| **Unit** | Learned Shakespeare subwords (`'ROMEO'`, `' the'`, `'ing'`) + `<\|endoftext\|>` | Single characters (`'R'`, `'O'`, `'M'`, `'E'`, `'O'`) | General English subword chunks (`'Sh'`, `'akespeare'`) + `<\|endoftext\|>` |
| **Tokenizer `vocab_size`** | **1,024** default (`--vocab-size`, min **257**) | **65** (every unique character in Tiny Shakespeare) | **50,257** |
| **Model embedding size** | **1,024** (padded up to a multiple of 64 if custom) | **128** (`65` padded up to `2 × 64`) | **50,304** (`50,257` padded up to `786 × 64`) |
| **Sequence length** | Medium (~2.4× compression; `"Shakespeare"` = 7 tokens) | Longest (`"Shakespeare"` = 11 tokens) | Shortest (`"Shakespeare"` = 2 tokens) |
| **Unknown characters** | Handled cleanly via byte-level fallback | Raises `ValueError` on unseen characters | Handled cleanly via byte-level fallback |
| **Best for** | Training from scratch (default) | Studying character-by-character learning | Fine-tuning pretrained GPT-2 weights |

### Why default to a 1,024-token Byte-Level BPE when training from scratch?
A small Byte-Pair Encoding (BPE) vocabulary trained directly on Tiny Shakespeare via Hugging Face `tokenizers` gives you the best of both worlds:
- **~2.4× longer effective context** inside the same `block_size` window compared to character-level tokens — the model sees more than twice as much play dialogue at once.
- **No wasted parameters or OOV errors:** Unlike GPT-2's 50,257-token table (where most tokens never appear in Shakespeare), every token in a 1,024-token vocabulary is learned directly from the corpus, and byte-level fallback (starting from the 256 raw byte values plus `<|endoftext|>`, hence the minimum `bpe_vocab_size = 257`) handles any UTF-8 prompt character cleanly.

> **Why pad model vocab sizes up to multiples of 64?**  
> GPUs and modern CPU vector instructions run matrix multiplications fastest when dimensions are clean multiples of 64. [`pad_vocab_size()`](../src/hyperparameters.py#L128-L132) automatically rounds the model's embedding table up (`65 → 128`, `50,257 → 50,304`, while `1,024 = 16 × 64` is already aligned!). During text generation, any padded slots are masked out so the model can never sample a fake token ID.

### Train Split, Validation Split, and Custom Text Files (`--text-file`)
[`src/tokenizer.py`](../src/tokenizer.py) caches each tokenizer in its own folder under `data/tokens/<tokenizer>/` (or `data/tokens/<corpus_id>/<tokenizer>/` when training on a custom `--text-file`, where `corpus_id` includes a SHA-256 prefix of the file contents so edits never clobber or silently reuse stale tokens) and saves two split files:
- `train.safetensors` — the text the model studies from (for custom text files, [`load_text_file()`](../src/tokenizer.py#L44-L75) splits 90%/10% near a newline boundary).
- `val.safetensors` — text kept **hidden** from training so we can test whether the model is genuinely learning style or just memorizing the training text.
- `meta.json` — stores tokenizer metadata plus `train_bytes`, `val_bytes`, `train_tokens`, `val_tokens`, and `eot_token_id` so training can compute tokenizer-independent **Bits-Per-Byte (BPB)**.

### Why `safetensors`, atomic JSON writes, and pinned Hub revisions?
Older tutorials often save data with Python's `pickle`. Pickle files can execute arbitrary code when loaded (a security hazard) and aren't human-readable. Instead, this repo builds caching with safety and reproducibility in mind:
- **`.safetensors`** for raw numeric tensors — fast, zero arbitrary code execution, and validated via header checks in [`tokens_ready()`](../src/tokenizer.py#L243-L265).
- **Atomic writes (`meta.json` last)**: [`tokenize_bpe()`](../src/tokenizer.py#L152-L196), [`tokenize_char()`](../src/tokenizer.py#L129-L149), and [`tokenize_gpt2()`](../src/tokenizer.py#L199-L224) are pure functions; [`save_tokens()`](../src/tokenizer.py#L227-L240) writes each file to a temporary sibling first ([`atomic_path()`](../src/hyperparameters.py#L160-L173)) and writes `meta.json` **last** so a Ctrl+C mid-save can never leave a half-written cache that looks complete. When loading BPE, [`load_tokenizer()`](../src/tokenizer.py#L294-L341) always reads the fixed `tokenizer.json` inside `token_dir` so untrusted metadata can't point outside the cache directory.
- **Pinned Hugging Face Hub revisions & CSV download** in [`src/tokenizer.py`](../src/tokenizer.py#L29-L30) (`Trelis/tiny-shakespeare`, fetched directly as CSVs via `huggingface_hub` without needing `datasets`) and [`src/hyperparameters.py`](../src/hyperparameters.py#L41-L46) (pretrained GPT-2 weights) so downloads are minimal and reproducible.

---

## Step 2: Training Data (Context Windows and Shifted Targets)

> **Code:** [`TokenBatcher`](../src/train.py#L99-L172) and [`_build_batcher`](../src/train.py#L175-L199) in `src/train.py`

Where do the "right answers" come from if nobody manually labeled Shakespeare?

**The text itself is the answer key!** This is called **self-supervised learning**.

We slice the long 1D stream of token IDs into chunks of length `block_size` (also called the **context window** — e.g., 128 tokens on CPU or 256 on Apple Silicon / CUDA). For every input chunk `x`, the target `y` is the exact same chunk **shifted right by 1 position** *(shown with single characters below for readability; with the default BPE tokenizer, each slot holds a subword token instead)*:

```text
Text stream:  F  i  r  s  t     C  i  t  i  z  e  n

Input  x:   [ F, i, r, s, t,  , C, i ]   (positions 0..7)
Target y:   [ i, r, s, t,  , C, i, t ]   (positions 1..8)
```

### The Parallel Training Trick
Notice how clever this is! One chunk of length `T = 8` doesn't just give the model 1 prediction task — it gives **8 tasks at the exact same time**:

- Given `F` → predict `i`
- Given `Fi` → predict `r`
- Given `Fir` → predict `s`
- ...
- Given `First Ci` → predict `t`

We then group `batch_size` (written `B`) independent chunks together into a 2D tensor of shape **`(B, T)`** so the CPU or GPU crunches many windows in parallel.

### Fast, Deterministic Batching with `TokenBatcher`
Because Tiny Shakespeare's tokenized splits are only a few megabytes, [`TokenBatcher`](../src/train.py#L99-L172) automatically optimizes memory placement:
- **Small splits (`<= 256 MB`)**: kept directly on your CPU, MPS, or CUDA device so random `(B, T)` batches are gathered on the fly with vectorized indexing (`starts[:, None] + offsets[None, :]`) and zero per-step host-to-device copies.
- **Large splits (`> 256 MB`)**: kept in CPU RAM, transferring only each sampled `(B, T)` batch (using `non_blocking=True` on CUDA).
- **Reproducible batches**: each split and distributed worker gets its own seeded `torch.Generator`, and [`iter_eval()`](../src/train.py#L163-L172) resets a fresh seeded generator every evaluation so validation loss comparisons stay apples-to-apples across training steps.

---

## Step 3: Inside the GPT Architecture

> **Code:** [`src/model.py`](../src/model.py)

From-scratch training defaults to **`arch="modern"`**, which keeps the classic Transformer block layout while swapping in modern LLM upgrades that train faster and stay stable at higher learning rates. Whenever you load pretrained OpenAI GPT-2 weights (`--init-from gpt2`) or a saved GPT-2 checkpoint, Chat Shakespeare automatically switches to **`arch="gpt2"`**:

| Component | `modern` (default from scratch) | `gpt2` (auto-enabled for GPT-2 weights) |
| :--- | :--- | :--- |
| **Position encoding** | **RoPE** (Rotary Position Embeddings on Q/K) | Learned position table (`wpe`) |
| **Normalization** | **`RMSNorm`** (pre-norm + QK-Norm) | `LayerNorm` |
| **MLP activation** | **`ReLU²`** (`F.relu(h).square()`) | `GELU` (`F.gelu(h, approximate="tanh")`) |
| **Linear biases** | `bias=False` by default for scratch training | `bias=True` when loading pretrained GPT-2 |

Let's follow a batch of token IDs of shape `(B, T)` as it travels from the front of [`GPT.forward`](../src/model.py#L419-L471) to the final next-token predictions:

```mermaid
flowchart TD
    IN["Token IDs idx — shape (B, T)"] --> EMB["Token Embedding (wte) (+ wpe in gpt2) + Dropout"]
    EMB --> X0["Hidden Vectors x — shape (B, T, C)"]
    X0 --> BLK["Transformer Block × n_layer (Pre-Norm Attention + Pre-Norm MLP)"]
    BLK --> LNF["Final Norm (ln_f) — shape (B, T, C)"]
    LNF --> HEAD["Output Linear Head (lm_head, weight-tied with wte)"]
    HEAD --> LOGITS["Logits — shape (B, T, vocab_size)"]
```

*(Here `B` = `batch_size`, `T` = sequence length `<= block_size`, and `C` = `n_embd`, the vector size representing each token.)*

### 3.1 Embeddings: Meaning and Position

> **Code:** [`Transformer`](../src/model.py#L266-L293), [`_build_rope_cache`](../src/model.py#L79-L91), and [`_apply_rope`](../src/model.py#L94-L98)

Token ID `42` isn't "greater than" token ID `10` — they are just arbitrary labels. So the very first step converts each integer ID into a **vector** of `n_embd` (e.g., `128` on CPU, `384` on MPS/CUDA, `768` on GPT-2 Small) learnable floating-point numbers:

1. **Token Embedding (`wte`)**: A lookup table of shape `(vocab_size, n_embd)`. Think of each row as a learned list of features describing what that token tends to mean and how it behaves.
2. **Position Information (`RoPE` vs. `wpe`)**: Attention alone treats inputs like a shuffled bag of tokens (`"dog bites man"` looks identical to `"man bites dog"`).
   - In **`arch="modern"`** (default): instead of adding a learned table at the input, **Rotary Position Embeddings (RoPE)** rotate pairs of coordinates in each Query and Key vector inside attention like clock hands turning with position. When a Query and Key take a dot product, the angle *between* them naturally encodes **relative distance**! *(Because RoPE rotates dimensions in pairs, `arch="modern"` requires `head_dim = n_embd // n_head` to be even.)*
   - In **`arch="gpt2"`**: a learned position table (`wpe`) of shape `(block_size, n_embd)` is looked up and added to `wte(idx)`.

*(Both the precomputed RoPE cosine/sine tables and GPT-2's `pos` index tensor are registered as non-persistent buffers so they move to your GPU automatically without bloating saved checkpoints.)*

Now every token at every position has its own rich vector of size `C = n_embd`, giving tensor shape **`(B, T, C)`**.

*(The `drop` step is **Dropout**: during training, it randomly zeroes out a fraction of numbers — e.g., `0.1` on CPU or `0.2` on MPS/CUDA — forcing the model not to over-rely on any single memorized path.)*

### 3.2 The Transformer Block: Communicate, Then Think

> **Code:** [`Block`](../src/model.py#L240-L263)

The core of GPT is simply a stack of `n_layer` identical **Transformer Blocks** (4 layers on CPU, 6 on MPS/CUDA, 12 on GPT-2 Small, up to 48 on GPT-2 XL). Each block updates every token's vector in two stages:

```python
x = x + self.attn(
    self.ln_1(x), rope=rope, pos_offset=pos_offset, kv_cache=kv_cache
)  # 1. Communicate with earlier tokens
return x + self.mlp(self.ln_2(x))  # 2. Think individually about what was gathered
```

Think of a group of readers sitting in a row, each holding one token of a sentence:
1. **Attention (`attn`)** is the **communication step**: each reader asks earlier readers for context (*"Are we inside a character name? Did someone just open a quote? What phrase started a few tokens ago?"*).
2. **MLP (`mlp`)** is the **thinking step**: each reader privately digests the notes they just collected before passing their updated vector to the next layer.

Repeating this 4 to 6 times lets the network build progressively higher-level understanding — from neighboring tokens in early layers, to whole words and syntax, to speaker turns and dramatic dialogue in deeper layers.

### 3.3 Causal Self-Attention: Looking Backward for Context

> **Code:** [`CausalSelfAttention`](../src/model.py#L145-L223)

Self-attention is the breakthrough idea from *"Attention Is All You Need"*. Here's the intuition:

For every token vector, the layer creates three projections using a single linear layer (`c_attn`):
- **Query (`q`)** — *"What kind of information am I looking for right now?"*
- **Key (`k`)** — *"What kind of information do I contain?"*
- **Value (`v`)** — *"If you decide to pay attention to me, here is the information I will give you."*

Next, each token compares its **Query** against every other token's **Key** via a dot product:

$$\text{Attention}(Q, K, V) = \text{softmax}\!\left(\frac{Q K^\top}{\sqrt{d_{\text{head}}}} + \text{causal mask}\right) V$$

Let's unpack every single piece of that formula:
1. **Dot product ($Q K^\top$)**: Measures compatibility. High score = *"this earlier token has what I'm looking for!"*
2. **Scaling ($\div \sqrt{d_{\text{head}}}$)**: Keeps dot products from growing too large as vectors get wider; otherwise softmax turns overly sharp and training stalls.
3. **Causal Mask**: Blocks every token from looking into the **future**. Token #3 can only attend to tokens #0, #1, #2, #3 — never #4 or #5. Without this mask, the model would cheat during training by peeking ahead at the answer!
   ```text
   Token attending ↓  | Can look at →  0   1   2   3
   -------------------+-----------------------------
   Position 0 ('F')   |                ✓   ✗   ✗   ✗
   Position 1 ('i')   |                ✓   ✓   ✗   ✗
   Position 2 ('r')   |                ✓   ✓   ✓   ✗
   Position 3 ('s')   |                ✓   ✓   ✓   ✓
   ```
4. **Softmax**: Turns allowed scores into positive weights that sum to `1.0` (like percentages of attention).
5. **Weighted sum of Values ($\times V$)**: Blends the Value vectors of earlier tokens according to those attention weights.

#### Multi-Head Attention (`n_head`)
Instead of doing one big attention lookup over all `n_embd` numbers, we split each vector into `n_head` parallel **heads**, each of width `head_dim = n_embd // n_head` (which is why `n_embd` must be divisible by `n_head`!).

- On `mps` / `cuda`: `n_embd = 384`, `n_head = 6` → **6 heads**, each of dimension **64**.
- Different heads naturally specialize: one might track the previous couple of tokens for spelling or phrasing, another might track newlines and colons for speaker turns, another might look further back for rhythm or punctuation.
- Afterward, the heads are stitched back together into `(B, T, C)` and mixed via `c_proj`.

> **Modern Upgrades Inside Attention:**
> - **Fused Attention (`F.scaled_dot_product_attention`)**: [`src/model.py`](../src/model.py#L214-L221) lets PyTorch handle scaling, masking, softmax, and dropout in one call — automatically dispatching to ultra-fast fused kernels (like FlashAttention on CUDA). During training it sets `is_causal=True`; during KV-cached decoding it automatically adapts the causal mask for single-token or multi-token appends. (When inspecting a prompt in X-Ray mode, `attn_out` opts into explicit attention weights without slowing down training or sampling.)
> - **QK-Norm (`arch="modern"`)**: Right before RoPE rotation, queries and keys each pass through per-head [`RMSNorm`](../src/model.py#L64-L76). Without it, attention dot products can occasionally spike at higher learning rates and cause softmax to collapse onto a single token.

### 3.4 The MLP: Thinking About What Was Gathered

> **Code:** [`MLP`](../src/model.py#L226-L237)

After attention gathers context across positions, each token independently passes through a two-layer **Multi-Layer Perceptron (MLP)** (also called a Feed-Forward Network):

1. **Expand 4×** (`c_fc`): `n_embd` → `4 * n_embd` (gives the network extra scratchpad space to compute complex feature combinations).
2. **Activation (`ReLU²` or `GELU`)**: Applies a nonlinear curve — **`ReLU²`** (`F.relu(h).square()`) in `modern`, or **`GELU`** (`F.gelu(h, approximate="tanh")`) in `gpt2`. Without a nonlinearity, stacking linear layers would mathematically collapse into a single matrix multiplication and couldn't learn complex patterns! `ReLU²` is fast, cleanly zeroes out negative activations for sparsity, and trains noticeably well on compact Transformers.
3. **Compress back** (`c_proj`): `4 * n_embd` → `n_embd`, followed by dropout.

### 3.5 Residual Connections and Normalization

Look again at those two lines in [`Block.forward`](../src/model.py#L248-L263):

```python
x = x + self.attn(
    self.ln_1(x),
    rope=rope,
    pos_offset=pos_offset,
    kv_cache=kv_cache,
    attn_out=attn_out,
)
return x + self.mlp(self.ln_2(x))
```

Two quiet engineering ideas here are what make deep Transformers actually trainable:

- **Residual Connections (`x + ...`)**: Instead of overwriting `x`, each layer adds a *refinement* onto `x`. Think of `x` as a clean "information highway" running straight from the input to the output. During backpropagation, gradients can flow directly down that highway without fading away (*vanishing gradients*).
  *(This is also why [`GPT.__init__`](../src/model.py#L391-L403) scales down the initial weights of every `c_proj` layer by $1 / \sqrt{2 \cdot n_{\text{layer}}}$: it keeps the residual stream from growing wildly as more blocks add onto it.)*
- **Pre-Norm (`ln_1`, `ln_2`, `ln_f`)**: Before entering attention or the MLP, each token vector's magnitude is rescaled so numbers neither explode nor shrink to zero across layers:
  - **`RMSNorm`** (default in `modern`, [`src/model.py`](../src/model.py#L64-L76)): divides by the vector's root-mean-square magnitude and applies a learned scale (skipping mean-centering for speed and simplicity, while cleanly matching the activation dtype under mixed-precision autocast).
  - **`LayerNorm`** (used in `gpt2`): subtracts the mean and divides by the standard deviation before scaling.

### 3.6 Predicting the Next Token and Weight Tying

> **Code:** [`GPT.__init__`](../src/model.py#L391-L403) and [`GPT.forward`](../src/model.py#L419-L471)

After the final Transformer block and final normalization (`ln_f`), the **language modeling head (`lm_head`)** projects each token's `n_embd` vector into `vocab_size` raw scores called **logits** — one score for every token in the vocabulary.

Two neat details in [`src/model.py`](../src/model.py):
- **Weight Tying** (`self.transformer.wte.weight = self.lm_head.weight`): The input token embedding table and the final output projection share the **exact same matrix**! Intuitively, if two tokens behave similarly going *in*, they should also occupy similar directions coming *out*. This cuts down parameter count and improves generalization.
- **Training & inference fast paths**: During training (`targets is not None` with `return_logits=False`), `GPT.forward` computes cross-entropy loss and returns `(None, loss)` so mixed-precision wrappers never keep a giant logits tensor alive. During text generation (`targets is None`), we only run `lm_head` on the very last position `x[:, [-1], :]` and reuse cached keys/values via [`KVCache`](../src/model.py#L107-L142).

### 3.7 Bonus: Loading Real Pretrained GPT-2 Weights

> **Code:** [`GPT.from_pretrained`](../src/model.py#L501-L573), [`crop_block_size`](../src/model.py#L473-L498), and [`infer_arch_from_weights`](../src/hyperparameters.py#L193-L201)

Even though [`src/model.py`](../src/model.py) is compact, switching `arch="gpt2"` makes it **architecturally identical to OpenAI's GPT-2** across all four sizes (`gpt2` 124M, `gpt2-medium` 355M, `gpt2-large` 774M, `gpt2-xl` 1.5B):
- `GPT.from_pretrained("gpt2")` downloads the official `model.safetensors` weights straight from a pinned Hugging Face Hub revision — without even needing the `transformers` library or `pickle`.
- It transposes OpenAI's 4 `Conv1D` matrices to match PyTorch's `nn.Linear`, pads the 50,257-row vocabulary cleanly to `50,304` (zeroing the 47 padding rows), and verifies that every expected weight key matches strictly.
- **Automatic detection**: passing `--init-from gpt2` automatically sets `arch="gpt2"` and `tokenizer="gpt2"`. You can also pass any saved local checkpoint folder (`--init-from data/checkpoints/<run>`) to continue fine-tuning; both [`TrainConfig.auto`](../src/hyperparameters.py#L597-L664) and [`load_checkpoint`](../src/train.py#L218-L251) inspect `model.safetensors` keys (`wpe.weight`) via [`infer_arch_from_weights()`](../src/hyperparameters.py#L193-L201) so saved checkpoints always load with the right architecture.
- **Shorter context fine-tuning**: if you fine-tune 1,024-context GPT-2 (or any checkpoint) with a smaller `block_size` (e.g., `block_size=256`), [`crop_block_size()`](../src/model.py#L473-L498) cleanly trims `wpe` / `pos` (or the RoPE tables in `modern`) to fit.

---

## Step 4: Training (How the Model Actually Learns)

> **Code:** [`src/train.py`](../src/train.py) and [`src/hyperparameters.py`](../src/hyperparameters.py)

At step 0, all weights are random noise, so the model outputs pure gibberish. Training repeats a simple 5-step loop `max_iters` times:

```mermaid
flowchart LR
    A["1. Grab batch (x, y)"] --> B["2. Forward pass (loss)"]
    B --> C["3. Backward pass (gradients)"]
    C --> D["4. Clip gradients & set LR"]
    D --> E["5. AdamW weight update"]
    E --> A
```

### 4.1 Cross-Entropy Loss: Measuring Surprise

How do we score the model's guesses? With **Cross-Entropy Loss** (`F.cross_entropy`):
1. Convert the raw logits for a position into probabilities using **softmax**.
2. Look up the probability $p$ the model gave to the **actual** next token.
3. Compute $-\ln(p)$.

- If the model was 100% confident in the right token ($p = 1.0$), loss = $-\ln(1) = 0$.
- If the model gave the right token a tiny probability ($p = 0.01$), loss = $-\ln(0.01) \approx 4.61$ (big penalty!).

#### Sanity-Check Math You Can Verify Live!
At step 0, with random weights and a model output table of size $V$ (after rounding up to a multiple of 64), the untrained model assigns roughly $1/V$ probability to every output slot:

$$\text{Expected initial loss} = -\ln\!\left(\frac{1}{V}\right) = \ln(V)$$

- **Default 1,024-token BPE** ($V = 1024$): $\ln(1024) \approx 6.93$.
- **65-character tokenizer** (`--tokenizer char`, padded to $V = 128$ in the model): $\ln(128) \approx 4.85$ *(even though only 65 characters exist, the random initial weights spread probability across all 128 padded slots; within a few steps the model learns to push the 63 unused slots toward zero!)*.
- **GPT-2 BPE from scratch** (`--tokenizer gpt2`, padded to $V = 50,304$): $\ln(50304) \approx 10.83$.

When you run training, watch **Step 0** in the logs — it will start right around that theoretical baseline! *(Note: raw cross-entropy loss rises with larger vocabularies because each step predicts one of $V$ tokens instead of one character. To compare `char`, `bpe`, and `gpt2` models apples-to-apples, [`compute_bpb()`](../src/tokenizer.py#L363-L374) converts `val loss` into **Bits-Per-Byte (BPB)**: $\text{BPB} = (\text{val\_loss} / \ln 2) \times (\text{val\_tokens} / \text{val\_bytes})$ — lower BPB always means better compression of the original text, regardless of tokenizer.)*

#### Watching Logs, Overfitting, Early Stopping, and History
Every `log_iters` steps (and on the final iteration), [`estimate_loss`](../src/train.py#L304-L321) evaluates the average loss on both `train` and `val` splits, and [`train`](../src/train.py#L324-L461) prints `train loss`, `val loss`, `val bpb`, gradient `norm`, and throughput (`ms/iter` and `tok/s`), while recording a `history` list for the notebook loss curves:
- **Healthy learning**: both `train loss` and `val loss` drop together.
- **Overfitting**: `train loss` keeps dropping, while `val loss` flattens out or starts **rising** — meaning the model is memorizing the training lines instead of learning general Shakespearean patterns.
- **Early stopping**: pass `--early-stopping N` (or `early_stopping_patience=N`) to snapshot the best validation weights in CPU memory whenever `val loss` improves, stop automatically after `N` consecutive non-improving evaluations, and restore those best weights before saving!

### 4.2 Backpropagation, AdamW, and Gradient Clipping

- **Backpropagation (`accelerator.backward(loss)`)**: Uses calculus (the chain rule) to compute a **gradient** for every single weight — a number saying *"if you nudge this weight slightly up, does the loss go up or down, and by how much?"*
- **Gradient Clipping (`grad_clip = 1.0`)**: Occasionally a weird batch produces a giant gradient spike that can derail training. Whenever gradients synchronize (`accelerator.sync_gradients`), clipping caps the combined gradient length (printed as `norm`) to `1.0` so no single step causes an explosion — and [`train`](../src/train.py#L324-L461) keeps that scalar on-device until `log_iters` so async GPU/MPS queues never stall between log intervals.
- **AdamW Optimizer ([`configure_optimizers`](../src/model.py#L575-L588))**: Rather than taking blind fixed-size steps, AdamW tracks:
  - **Momentum (`beta1 = 0.9`)**: smooths noisy gradients across steps.
  - **Adaptive step size (`beta2 = 0.99`, or `0.95` on `>=40GB` GPUs with larger batch size 128)**: automatically takes smaller steps on sensitive parameters and larger steps on quiet ones.
  - **Weight Decay (`weight_decay = 0.1`)**: gently shrinks 2D weight matrices toward zero every step to discourage memorization (notice how [`configure_optimizers`](../src/model.py#L575-L588) intentionally skips weight decay on 1D biases and norm parameters!).
  - **`fused=True`**: combines all the optimizer math into a single fast kernel.

### 4.3 Learning Rate Schedule: Warmup and Cosine Decay

> **Code:** [`get_lr`](../src/train.py#L202-L215)

The **learning rate (`lr`)** controls how big a step the optimizer takes. Keeping it constant isn't ideal, so this repo uses the industry-standard schedule:

```text
LR
 ▲
 │      /‾‾‾‾‾‾\
 │     /        \          <- Cosine decay: smooth slowdown
 │    /          \            to settle into a good minimum
 │   /            \___
 │  /                 ‾‾‾  <- min_lr
 └──────────────────────────▶ Training Step
    ▲             ▲
 warmup_iters  lr_decay_iters
 (gentle ramp)
```

1. **Linear Warmup (`warmup_iters`)**: Weights start random, so early gradients are noisy. Ramping LR gently from near `0` up to `learning_rate` prevents early instability.
2. **Cosine Decay**: Gradually lowers LR down to `min_lr` (10% of peak LR) along a smooth cosine curve so the model makes broad progress early and fine-grained refinements late. *(Setting `lr_decay_iters=0` disables decay and keeps LR constant after warmup; [`TrainConfig.auto()`](../src/hyperparameters.py#L597-L664) also automatically syncs `lr_decay_iters = max_iters` and `min_lr = 0.1 * learning_rate` whenever you override `max_iters` or `learning_rate`.)*

### 4.4 Hardware Tricks: Presets, Mixed Precision, Accumulation, and Accelerate

> **Code:** [`TrainConfig.auto`](../src/hyperparameters.py#L597-L664), [`_device_preset`](../src/hyperparameters.py#L290-L333), and [`build_accelerator`](../src/train.py#L64-L96)

Modern LLM training uses a few practical tricks so bigger models run fast on modest hardware — all built right into this repo via [Hugging Face Accelerate](https://huggingface.co/docs/accelerate) and automatically configured by `TrainConfig.auto()`:

| Target | Model | Block | Batch × Accum | LR / Beta2 | Iters | Precision | Compile |
| :--- | :--- | ---: | ---: | ---: | ---: | :--- | :--- |
| `cpu` | 4L / 4H / 128d (~0.92M) | 128 | 16 × 2 | `1.5e-3` / `0.99` | 1,000 | `no` (`fp32`) | `False` |
| `mps` | 6L / 6H / 384d (~11.02M) | 256 | 32 × 2 | `1e-3` / `0.99` | 3,000 | `bf16` (macOS 14+) | `False` |
| `cuda` (`<12GB`) | 6L / 6H / 384d (~11.02M) | 256 | 32 × 2 | `1e-3` / `0.99` | 5,000 | `bf16` / `fp16` | `True` (`reduce-overhead`) |
| `cuda` (`12–39GB`) | 6L / 6H / 384d (~11.02M) | 256 | 64 × 1 | `1e-3` / `0.99` | 5,000 | `bf16` / `fp16` | `True` (`reduce-overhead`) |
| `cuda` (`>=40GB`) | 6L / 6H / 384d (~11.02M) | 256 | 128 × 1 | `1.4e-3` / `0.95` | 2,500 | `bf16` | `True` (`reduce-overhead`) |

- **Mixed Precision (`bf16` / `fp16` vs. `fp32`)**: Standard floats (`fp32`) use 32 bits per number. Brain Float 16 (`bf16`, used on Apple Silicon macOS 14+ and modern CUDA GPUs) uses half the memory and multiplies much faster, while `accelerator.autocast()` keeps numerically sensitive ops safe (plus TF32 matmul precision on CUDA). *(Note: Apple MPS does not support `fp16` autocast, so `TrainConfig` validates that MPS only uses `bf16` or `no`.)*
- **Gradient Accumulation (`gradient_accumulation_steps`)**: Larger batches give cleaner gradient estimates, but might not fit in RAM/VRAM. Instead of running one giant batch of 64, we run **2 micro-batches of 32**, add their gradients together inside `with accelerator.accumulate(model):`, and only update the weights once! Same math as batch size 64, half the peak memory.
- **On-device batching (`TokenBatcher`) & `torch.compile` (`reduce-overhead`)**: Keeps small datasets resident on-device for zero-copy static `(B, T)` batches and enables CUDA Graphs (`mode="reduce-overhead"`) on CUDA GPUs to cut down kernel launch overhead.
- **One Codebase, Any Hardware**: `Accelerate` lets the exact same [`train()`](../src/train.py#L324-L461) function run on CPU, Apple Silicon (`mps`), a single CUDA GPU, or multiple GPUs (`accelerate launch --multi_gpu`, with `gradient_as_bucket_view=True` and `bf16` DDP communication hooks on CUDA).

### 4.5 Smart Caching, Portable Checkpoints, and Leaderboard

> **Code:** [`TrainConfig.fingerprint`](../src/hyperparameters.py#L486-L527), [`save_checkpoint`](../src/train.py#L464-L499), [`checkpoint_ready`](../src/train.py#L514-L522), [`ensure_checkpoint`](../src/train.py#L525-L537), and [`list_checkpoints`](../src/train.py#L559-L630)

Experimenting with LLMs is way more fun when you don't accidentally overwrite yesterday's best run or wait for unchanged steps to redo work. Everything Chat Shakespeare saves lives cleanly under `data/`:

```text
data/
├── download/                              # Pinned Tiny Shakespeare CSVs from HF Hub
├── tokens/
│   ├── bpe-1024/                          # train.safetensors, val.safetensors, tokenizer.json, meta.json
│   ├── char/                              # Separate folder per tokenizer (never clobbers bpe!)
│   ├── gpt2/
│   └── <corpus_id>/<tokenizer>/           # Isolated tokens for --text-file corpora
└── checkpoints/
    └── scratch-modern-bpe1024-6l384d-b256-<12-char-sha256>/
        ├── model.safetensors              # Safe, unwrapped model weights
        └── config.json                    # Portable config, fingerprint, losses (+ val_bpb), & history
```

- **Fingerprinted runs**: [`TrainConfig.fingerprint()`](../src/hyperparameters.py#L486-L527) hashes every training-relevant hyperparameter (architecture, tokenizer, corpus ID, block size, learning rate, batch size, seed, etc.) into a deterministic SHA-256 digest while ignoring non-training knobs like `log_iters`, `eval_iters`, `compile`, and `data_path`. Change a hyperparameter and you automatically get a fresh folder; re-run the same config and [`ensure_checkpoint()`](../src/train.py#L525-L537) skips straight to the cached checkpoint!
- **Integrity checks & portability**: [`checkpoint_ready()`](../src/train.py#L514-L522) verifies that `model.safetensors` has valid headers and a matching fingerprint before trusting the cache, and [`save_checkpoint()`](../src/train.py#L464-L499) writes both `model.safetensors` and strict `config.json` (`allow_nan=False`) atomically. [`TrainConfig.to_dict()`](../src/hyperparameters.py#L567-L575) omits machine-local `data_path` and `text_file` paths (and `TrainConfig.from_dict()` ignores untrusted host path keys), so you can copy any checkpoint folder to another machine and [`load_checkpoint()`](../src/train.py#L218-L251) still knows where to find `data/`.
- **Local leaderboard**: [`list_checkpoints()`](../src/train.py#L559-L630) scans `data/checkpoints/` (also exposed via `python src/sample.py --list` and the marimo studio) and ranks `pretrain` runs by `val_bpb`, `sft` runs by masked `val_loss`, and `rl` runs by mean `reward`.
- **Force a rebuild**: pass `--overwrite` on the CLI (or flip `overwrite_tokens = True` / `overwrite_training = True` in [`main.py`](../main.py)) whenever you want to re-run from scratch for the exact same config.

---

## Step 5: Sampling (Generating New Shakespeare)

> **Code:** [`src/sample.py`](../src/sample.py), [`GPT.generate_stream`](../src/model.py#L591-L676), [`GPT.generate`](../src/model.py#L679-L707), and [`GPT.inspect`](../src/model.py#L710-L755)

Once weights are saved in `data/checkpoints/<run>/model.safetensors`, generating text is an **autoregressive loop** — the model writes one token at a time and feeds its own output back in as the next input:

```text
Prompt:  "\nROMEO:"
  Step 1 → model predicts "\n"      → "\nROMEO:\n"
  Step 2 → model predicts "O,"      → "\nROMEO:\nO,"
  Step 3 → model predicts " she"    → "\nROMEO:\nO, she"
  ... repeats max_new_tokens times!
```

### Key Details Inside `GPT.generate_stream`, `sample`, and `GPT.inspect`
1. **Evaluation Mode, Autocast, Streaming & Batched Sampling**: [`sample()`](../src/sample.py#L134-L194) switches to `model.eval()`, wraps generation in `torch.no_grad()` plus `bf16`/`fp16` autocast on GPU/MPS, and supports both live single-sequence streaming via [`sample_stream()`](../src/sample.py#L87-L131) (which buffers multi-byte UTF-8 sequences across partial BPE byte tokens so characters never tear mid-stream) and parallel batched generation (`num_samples > 1`). Run `uv run python src/sample.py --interactive` for a fast multi-prompt REPL, or pass `--stop-on-eot` to halt when `<|endoftext|>` is emitted.
2. **KV Cache (Prefill + Fast Decode) & Sliding Window**: Without caching, generating token #200 would re-process all 199 earlier tokens from scratch! [`KVCache`](../src/model.py#L107-L142) pre-allocates per-layer Key and Value buffers:
   - **Prefill**: processes your prompt once (`pos_offset=0`) to populate the cache.
   - **Decode**: each subsequent step only feeds the **single newest token** (`T = 1`) at `pos_offset = cache_len`, appending its K/V to the buffers instead of recomputing history.
   - **Sliding window**: once generated text reaches `block_size`, the cache cleanly keeps the most recent `max(block_size // 2, 1)` tokens and re-prefills at `pos_offset=0`, letting you generate arbitrarily long scenes past `block_size`.
3. **Vocab Padding Mask (`valid_vocab_size`)**: When a model's embedding table is padded up to a clean multiple of 64 for GPU/SIMD speed (e.g., `65 → 128` for char or `50,257 → 50,304` for GPT-2), logits at padded indices are masked to `-inf` in [`_filter_logits()`](../src/model.py#L321-L364) so they can never be sampled.
4. **Temperature (`temperature`, default `0.95`)**:
   - **`0.0` (Greedy decoding)**: always picks the single highest-scoring token (`argmax`) deterministically.
   - **Low (`0.2`–`0.5`)**: exaggerates differences between scores → confident, conservative, sometimes repetitive.
   - **`1.0`**: samples from the exact learned probabilities.
   - **High (`1.3`–`2.0`)**: flattens probabilities → wilder, more surprising, eventually chaotic gibberish.
5. **Top-k (`top_k`, default `200`) & Top-p / Nucleus Filtering (`top_p`, optional)**:
   - **`top_k`**: keeps only the `k` highest-scoring valid tokens (`0` in the CLI/sliders disables it).
   - **`top_p`** (e.g., `0.9`): keeps the smallest set of top-ranked tokens whose cumulative probability reaches `top_p`, dynamically widening choices when the model is uncertain and narrowing when it is confident.
6. **Multinomial Sampling & Seed (`seed`)**: Rolls a weighted die (`torch.multinomial`) according to the final probabilities (or pass `seed=42` / `--seed 42` for reproducible generation).
7. **Live Model X-Ray (`GPT.inspect`)**: In [`main.py`](../main.py), [`GPT.inspect()`](../src/model.py#L710-L755) runs a single forward pass to display colored token chips, post-filter next-token probability bars, and per-layer/per-head causal attention heatmaps ([`src/visualize.py`](../src/visualize.py)).

---

## Beyond Chat Shakespeare: How Frontier LLMs Like Gemini 4 Are Trained

Everything you built in Steps 1–5 covers **Stage 1 (Pretraining)**: teaching a Transformer to predict the next token from raw text. The result is a **base model** — a powerful autocomplete engine that rambles across speakers forever instead of stopping cleanly after one turn.

Frontier LLMs like **Gemini 4** start with this exact same next-token prediction foundation, add **Stage 2 (SFT)** and **Stage 3 (RL)** — both of which you can now run right inside Chat Shakespeare via [`src/sft.py`](../src/sft.py) and [`src/rl.py`](../src/rl.py) — and scale up across **compute**, **newer architectures**, and **agent harnesses**:

```mermaid
flowchart LR
    A["1. Pretraining (src/train.py)"] --> B["2. Supervised Fine-Tuning (src/sft.py)"]
    B --> C["3. Verifiable-Reward RL (src/rl.py)"]
    C --> D["Frontier LLM (e.g., Gemini 4)"]
    D --> E["Agent System (Harness, MCP, Skills)"]
```

Before diving into each upgrade, here is how Chat Shakespeare compares side-by-side with a modern frontier model:

| Dimension | Chat Shakespeare (This Repo) | Frontier LLMs (e.g., Gemini 4) |
| :--- | :--- | :--- |
| **Training stage** | Pretraining (`train.py`) + Dialogue SFT (`sft.py`) + Couplet GRPO (`rl.py`) | Pretraining + Long-context + SFT + Reinforcement Learning |
| **Training data** | ~1.1 MB of Tiny Shakespeare (~0.3M–1.1M tokens) | Trillions of curated tokens across web text, code, math, images, audio, and video |
| **Modalities** | Text only | **Natively multimodal** (text, images, audio, video, PDFs in one model) |
| **Context window (`block_size`)** | 128–256 tokens (a few paragraphs) | Up to **1 million tokens** (entire codebases, books, or hours of video) |
| **Architecture** | Small **dense** GPT (~1M–11M params; `RMSNorm`, RoPE, QK-Norm, `ReLU²`) | Large **Sparse Mixture-of-Experts (MoE)** + memory-efficient attention |
| **Interaction style** | Raw text completion (`prompt → continuation`) | Multi-turn chat, instruction following, tool use, and step-by-step "thinking" |
| **Hardware** | 1 laptop CPU, Apple Silicon, or 1–8 GPUs | Clusters of thousands of specialized GPUs or TPUs |

### Pretraining at Frontier Scale: Data, Long Context, and Multimodality

At its core, pretraining a frontier model like Gemini 4 runs the exact same next-token cross-entropy loss as [`src/train.py`](../src/train.py) — just scaled up dramatically in four ways:

- **Curated, Trillion-Token Datasets**: Instead of one 1.1 MB play collection, frontier teams assemble trillions of tokens from web pages, books, scientific papers, math derivations, and source code across hundreds of languages. Huge engineering effort goes into **filtering, deduplication, and data mixing** — because cleaner, more diverse data often matters more than raw size.
- **Distributed Parallelism Across Thousands of Chips**: Chat Shakespeare uses [`build_accelerator()`](../src/train.py#L64-L96) for **Data Parallelism** (each GPU holds a full copy of the model and processes a different batch). Frontier models are far too big for one chip, so training combines Data Parallelism with **Tensor Parallelism** (splitting single matrix multiplications across chips), **Pipeline Parallelism** (placing different layers on different chips), and **FSDP / ZeRO** (sharding weights and optimizer states across the cluster).
- **Mid-Training & Million-Token Context Windows**: Training every step at 1,000,000 tokens from day one would be painfully slow. Instead, models typically pretrain first on shorter chunks (e.g., 4k–32k tokens) and then run a **long-context extension** phase — adjusting RoPE frequencies and feeding long repositories, documents, and videos so the model learns to track details across up to a million tokens at once.
- **Native Multimodality**: In Step 1, [`src/tokenizer.py`](../src/tokenizer.py) turned text into integer token IDs. Frontier models like Gemini 4 generalize that idea so **images, audio clips, video frames, and documents are all converted into tokens** inside the exact same Transformer. Rather than stitching a separate vision model onto a text model afterward, the network learns text, vision, and audio together in one shared representation space.

### Supervised Fine-Tuning (SFT): Turning Autocomplete into a Conversation

Once pretraining finishes, the model knows an enormous amount about language, facts, and code — it just doesn't know how to hold a helpful back-and-forth conversation. **Supervised Fine-Tuning (SFT)** bridges that gap.

The trick is surprisingly close to what you already built:

1. **Add Conversation Structure (Chat Templates & Special Tokens)**: Just as [`src/tokenizer.py`](../src/tokenizer.py) reserves `<|endoftext|>` to mark document boundaries, conversational models add special role tokens to pack multi-turn dialogues into one flat token stream:
   ```text
   <|system|> You are a helpful assistant who speaks clearly. <|end|>
   <|user|> Summarize Hamlet in one sentence. <|end|>
   <|assistant|> A Danish prince wrestles with grief and doubt while avenging his father's murder. <|end|>
   ```
2. **Train on Curated Prompt–Response Examples**: Researchers assemble high-quality questions, instructions, coding tasks, and multi-turn chats — written by humans or distilled and verified from stronger models — formatted with that chat template.
3. **Mask the Loss on User Turns**: SFT runs the **exact same next-token cross-entropy loss** as pretraining (usually with a smaller learning rate so the model keeps its pretrained knowledge), with one crucial twist: loss is **only computed on the `<|assistant|>` tokens** while user and system tokens are ignored. The model isn't graded on guessing what the user will ask — only on giving a great answer and knowing when to emit `<|end|>` to stop talking!
4. **Tool Use & Agentic Workflows**: Using this same template idea, SFT can also teach a model special syntax to call external tools — running code, searching the web, reading files, or calling APIs — pausing to inspect the tool's output before answering.

> **Run Stage 2 right in this repo ([`src/sft.py`](../src/sft.py)):**  
> [`extract_dialogue_pairs()`](../src/sft.py#L166-L187) parses ~7,372 consecutive `(Speaker A cue → Speaker B reply)` turns directly out of Tiny Shakespeare (or loads custom `--data pairs.jsonl`), [`encode_sft_pairs()`](../src/sft.py#L222-L249) masks prompt and padding targets to `-1` (reusing `F.cross_entropy(..., ignore_index=-1)` in [`GPT.forward`](../src/model.py#L465-L470)), and trains the model to answer as Speaker B and emit `<|endoftext|>` when finished!

### Post-Training with Reinforcement Learning: Alignment and Reasoning

SFT teaches a model *how* to talk like an assistant by imitating example answers. But imitation alone has two limits: a model can sound polite while confidently making things up, and it struggles when a hard problem requires planning, trial-and-error, or self-correction. That is where **Reinforcement Learning (RL)** comes in.

- **Preference Alignment (RLHF & DPO)**: Instead of writing one "perfect" answer for every prompt, humans (and carefully calibrated AI judges) compare two candidate responses from the model and pick which one is more helpful, accurate, steerable, and safe. Methods like **RLHF** (*Reinforcement Learning from Human Feedback*, using a learned reward model) and **DPO** (*Direct Preference Optimization*, which optimizes directly on preference pairs) nudge the model's probabilities toward better answers and away from unhelpful or fabricated ones.
- **RL for Reasoning & Verifiable Rewards (GRPO)**: One of the biggest breakthroughs behind modern frontier models like Gemini 4 is training with **verifiable rewards** on tasks with objective pass/fail checks — like math problems with exact answers, logic puzzles, or software engineering tasks backed by automated test suites. When the model is rewarded purely for arriving at a verified right answer, it learns to spend internal **"thinking tokens"** before replying: breaking tough problems into steps, testing hypotheses, catching bugs in its own draft, and self-correcting. Modern models can even adjust their **thinking budget** on the fly — answering simple questions immediately while dedicating deep internal reasoning to hard ones.

> **Run Stage 3 right in this repo ([`src/rl.py`](../src/rl.py)):**  
> [`train_rl()`](../src/rl.py#L348-L518) implements a **mini-GRPO** loop with zero reward model or critic: for each Shakespeare cue, it generates `G = 8` completions in parallel, scores them with a deterministic Python **2-line rhyming couplet rubric** ([`score_couplet()`](../src/rl.py#L139-L195)), normalizes advantages within the group, and optimizes [`grpo_loss()`](../src/rl.py#L222-L249) with a non-negative KL penalty against a frozen reference copy. Pass `--kl-coef 0.0` to watch **reward hacking** happen live!

### Latest Neural Network Architectures: MoE, Smarter Attention, and Beyond

First, give yourself credit: Chat Shakespeare's default `arch="modern"` in [`src/model.py`](../src/model.py) is **already much closer to a modern LLM than 2019 GPT-2**! It uses `RoPE`, `RMSNorm`, `QK-Norm`, `ReLU²`, fused FlashAttention via `F.scaled_dot_product_attention`, `bf16` mixed precision, and KV-cached generation.

When scaling up to frontier models like Gemini 4, researchers layer on several newer architectural upgrades to boost intelligence without letting memory or latency explode:

- **Sparse Mixture-of-Experts (MoE)**: In Chat Shakespeare, every token passes through the exact same MLP weights in every layer — a **dense** Transformer. Making a dense model 10× bigger usually makes it ~10× slower. **Sparse MoE** (used in flagship Gemini 4 models) replaces each block's single MLP with a pool of many specialized "expert" MLPs plus a tiny **router** network. For each token, the router activates only a small handful of experts. The model gains massive total knowledge capacity while keeping active compute per token fast and practical.
- **Memory-Efficient Attention (`GQA` and `MLA`)**: Recall from Step 5 that [`KVCache`](../src/model.py#L107-L142) stores past Key and Value vectors for every attention head. At a million tokens of context, a naive KV cache can consume tens of gigabytes of memory per user!
  - **Grouped-Query Attention (GQA)** lets groups of Query heads share a smaller number of Key and Value heads, dramatically shrinking the KV cache with almost no quality loss.
  - **Multi-Head Latent Attention (MLA)** goes even further by compressing Keys and Values into a compact shared latent vector before caching them.
- **Long-Context & Hybrid Architectures (Sliding Window & State Space Models)**: Standard causal self-attention compares every token to every earlier token, so compute grows quadratically (`O(T²)`) with sequence length. Newer architectures sidestep this bottleneck by **alternating local sliding-window attention** (each token only attends to nearby neighbors) with periodic **global attention** layers — or by mixing Transformer attention blocks with linear-time recurrent layers such as **State Space Models (SSMs)** (like Mamba) and linear-attention variants that process long sequences in `O(T)` time.
- **Gated MLPs (`SwiGLU`)**: While `ReLU²` shines on compact models like Chat Shakespeare, many large frontier Transformers use gated feed-forward layers like **SwiGLU**, which add a third learned "gate" projection inside the MLP so the network can smoothly control which features pass through.
- **Faster Decoding & Multi-Token Prediction**: Chat Shakespeare generates strictly one token at a time. At production scale, techniques like **Multi-Token Prediction** (training the model to predict several future tokens at once) and **Speculative Decoding** (having a tiny, ultra-fast draft model propose the next few tokens while the large model verifies them all in one parallel forward pass) speed up generation dramatically without changing the output distribution.

### From Model to Agent: Harnesses, MCP, Skills, and Orchestration

Even the smartest trained model weights (`model.safetensors`) are just a brain in a jar — by themselves they can only take tokens in and emit tokens out. Turning an LLM like Gemini 4 into a practical assistant or coding agent requires a software layer built *around* the model:

- **Agent Harness**: In Chat Shakespeare, [`src/sample.py`](../src/sample.py) is the simplest possible wrapper: pass a prompt in, print generated tokens out. An **agent harness** upgrades that single pass into a continuous **observe → think → act** loop. It manages the conversation state and context window (trimming or compacting long histories), runs the tools the model requests inside safe sandboxes, enforces permissions and guardrails, and feeds real-world results (file edits, terminal output, test failures) right back into the next turn until the goal is finished.
- **MCP (Model Context Protocol)**: Think of **MCP** as a "USB-C port for AI tools and data." Instead of writing one-off glue code to connect every AI app to every external service, MCP defines an open standard so any harness can plug into external tools, databases, docs, calendars, issue trackers, and local files through reusable **MCP servers**.
- **Skills (and Customizations)**: You don't need to retrain or fine-tune a model's weights every time you want it to follow a specialized team workflow. **Skills** are modular bundles of instructions, best practices, templates, and helper scripts stored on disk that an agent dynamically loads *only* when a relevant task comes up — giving the model instant domain expertise without cluttering every prompt.
- **Agent Orchestration**: Big, open-ended tasks often outgrow a single linear conversation. **Agent orchestration** coordinates multiple specialized agents working together — for example, a lead planner spinning up background **subagents** in parallel to research a codebase, run experiments, write tests, or edit isolated branches, then passing messages back and merging verified results.

#### Other Notable Topics in the LLM Ecosystem
As you explore further beyond Chat Shakespeare, you will also run into these closely related ideas — several of which connect directly to concepts you already saw in this repo:

- **RAG (Retrieval-Augmented Generation) & Context Engineering**: Rather than forcing a model to memorize every private document in its weights, RAG searches a knowledge base or codebase on the fly and injects only the relevant snippets into the prompt. **Context engineering** is the broader craft of deciding *what* information, memory, and tool outputs belong in the model's context window at each step.
- **Structured Outputs**: Constrained decoding restricts which tokens are allowed at each sampling step (just like `valid_vocab_size` masking in [`src/sample.py`](../src/sample.py)!) so an LLM is guaranteed to emit valid JSON or match a strict schema for reliable software integration.
- **Quantization & Inference Serving Engines**: Shrinking weights from 16-bit floats down to 8-bit or 4-bit numbers (`FP8`, `INT8`, `INT4`) cuts memory and speeds up generation, while production serving engines (like vLLM or SGLang) combine paged KV caching and continuous batching to serve thousands of users at once.
- **Evals & Benchmarks**: In [`src/train.py`](../src/train.py), we track `val loss` to see how well the model predicts Shakespeare tokens. For real assistants and agents, teams run **evals** — automated test suites grading real-world coding, math, instruction following, safety, and multi-step tool use.

> **The Encouraging Takeaway:**  
> Even with Mixture-of-Experts routing, million-token multimodal contexts, SFT chat templates, reinforcement-learned reasoning, and full MCP-powered agent harnesses, **the core engine inside a frontier LLM like Gemini 4 is still the exact Transformer loop you just learned in [`src/model.py`](../src/model.py) and [`src/train.py`](../src/train.py)**: token embeddings, causal attention, MLPs, residual connections, normalization, and next-token cross-entropy loss. Once you understand Chat Shakespeare, every advanced LLM paper — and every agent framework built around it — is an upgrade on top of a machine you already know inside and out!

---

## Learn by Doing: 8 Hands-On Experiments

The best way to understand LLMs is to poke them and watch what breaks or improves. Launch the interactive notebook:

```bash
uv run marimo edit main.py
```

*(Changing `TrainConfig` automatically keys a new cache directory under `data/checkpoints/<run>/` so prior experiments stay preserved; only flip `overwrite_tokens = True` or `overwrite_training = True` in [`main.py`](../main.py) if you want to force rebuilding the same config!)*

### Experiment 1: Watch Language Emerge Over Time
In the first cell of [`main.py`](../main.py), try `config = TrainConfig.auto(max_iters=10)`, then `200`, then `1000`+ — marimo will train, load, and print a fresh sample each time. *(Prefer the CLI? Run `uv run python src/train.py --max-iters 10` to train and cache a checkpoint, then point `main.py` at the same config to sample.)*
- **What to watch:** At step 0, loss starts near $\ln(1024) \approx 6.93$ (or $\ln(128) \approx 4.85$ with `--tokenizer char`, since char's 65 symbols are padded to 128 in the model) and output is gibberish. Within a couple hundred steps, spaces, line breaks, and speaker prefixes (`KING:`, `FIRST CITIZEN:`) appear first. Coherent phrases and dramatic cadence emerge later!

### Experiment 2: Feel Temperature, Top-k, and Top-p Live (No Retraining Needed!)
In the interactive playground of [`main.py`](../main.py), keep your already-loaded checkpoint and drag the sliders while watching the **X-Ray** tab's next-token probability bars reshape in real time (or try via CLI `uv run python src/sample.py`):
- `temperature=0.0` — deterministic greedy (`argmax`), picks the single highest-probability token every step.
- `temperature=0.3, top_k=10` — focused, safe, slightly repetitive.
- `temperature=0.95, top_p=0.9` — natural nucleus-sampled balance.
- `temperature=1.8, top_k=0` — chaotic nonsense!
- *(Bonus: pass `--seed 42` or toggle **Lock seed** to compare decoding knobs on the exact same random draws!)*

### Experiment 3: Trigger Overfitting (and Catch It with Early Stopping)
In `TrainConfig.auto(...)`, set `dropout=0.0` and `weight_decay=0.0`, and train for a few thousand steps.
- **What to watch:** `train loss` plummets far below `1.0`, while `val loss` bottoms out and starts climbing back up. Now re-run with `dropout=0.2` (or add `early_stopping_patience=3` / `--early-stopping 3` to automatically stop on a validation plateau and restore the best weights) and compare!

### Experiment 4: Give the Model Goldfish Memory
Compare `TrainConfig.auto(block_size=16)` vs. `TrainConfig.auto(block_size=256)`.
- **What to watch:** With `block_size=16`, the model can only look 16 **tokens** backward (~35–40 characters with the default BPE tokenizer, or literally 16 characters with `tokenizer="char"`) — enough for short phrases, not enough to track who is speaking or sustain a coherent speech.

### Experiment 5: Open the Artifacts on Disk
After running once, inspect the plain JSON files created in `data/`:
- `data/tokens/bpe-1024/meta.json` and `tokenizer.json` — see the learned BPE vocabulary, corpus byte/token counts, and merges (or `data/tokens/<corpus_id>/...` when training with `--text-file`).
- `data/checkpoints/<run>/config.json` — see portable hyperparameters (no machine-local paths), cache fingerprint, final train/val losses + `val_bpb`, parameter count, and step-by-step `history`.

### Experiment 6: Fine-Tune Real Pretrained GPT-2 on Shakespeare
Instead of starting from random weights, start from OpenAI's 124M-parameter GPT-2 and fine-tune it on Shakespeare (Chat Shakespeare automatically switches to `arch="gpt2"` and the `tiktoken` GPT-2 tokenizer):
```bash
uv run python src/train.py --init-from gpt2 --lr 3e-4 --max-iters 200
```
- **What to watch:** Compare how quickly a pretrained model adapts to Shakespearean English compared to training from scratch! *(You can also compare classic GPT-2 vs. modern blocks from scratch using `--arch gpt2`, or keep fine-tuning any saved run with `--init-from data/checkpoints/<run>`.)*

### Experiment 7: Turn Your Autocomplete Engine into a Scene Partner (Stage 2 SFT)
The pretrained model knows Shakespeare's style, yet when given a cue like `"First Citizen:\n...\n\nAll:\n"`, it keeps rambling across multiple characters forever. Run Stage 2 SFT:
```bash
uv run python src/sft.py --max-iters 150
uv run python src/sample.py --interactive --stop-on-eot
```
- **What to watch:** Compare Step 0 (`clean_stop_rate` ~`0%`) vs. Step 149 (`clean_stop_rate` jumping dramatically while masked `val loss` drops), and select the `[sft]` checkpoint in [`main.py`](../main.py) to test single-turn dialogue live!

### Experiment 8: Teach Rhyming Couplets with RL — and Trigger Reward Hacking! (Stage 3 GRPO)
Next, run verifiable-reward RL starting from your SFT checkpoint so the model learns to answer in 2-line rhyming Shakespearean couplets:
```bash
# Regularized GRPO (kl_coef=0.05 keeps English fluent while raising couplet reward)
uv run python src/rl.py --max-iters 60

# Now disable the KL penalty to witness reward hacking firsthand:
uv run python src/rl.py --max-iters 60 --kl-coef 0.0
```
- **What to watch:** Open [`main.py`](../main.py) and inspect the RL reward/rubric chart (`Reward`, `Clean Stop`, `2-Line`, `Rhyme`). With `--kl-coef 0.0`, reward shoots up while `kl` explodes and outputs collapse into degenerate formatting tricks—demonstrating why every real RL run needs KL regularization!

---

## Code Reading Map

Want to read the entire implementation top to bottom? Here is the gentlest order through the codebase:

| Order | File | Lines | What You'll Learn |
| :---: | :--- | ---: | :--- |
| 1 | [`src/hyperparameters.py`](../src/hyperparameters.py) | 664 | Shared constants, presets, validation, atomic I/O, `corpus_id` hashing, and cache fingerprinting |
| 2 | [`src/tokenizer.py`](../src/tokenizer.py) | 399 | Tiny Shakespeare CSV & `--text-file` loading, BPE / char / GPT-2 encoding, BPB metric, and `safetensors` cache |
| 3 | [`src/model.py`](../src/model.py) | 755 | `modern` & `gpt2` blocks, `KVCache`, streaming/top-p/greedy generation, `inspect`, and `from_pretrained` |
| 4 | [`src/train.py`](../src/train.py) | 729 | Unified `TokenBatcher`, cosine LR, `Accelerate` loop, BPB & history logging, stage-aware leaderboard, and CLI |
| 5 | [`src/sft.py`](../src/sft.py) | 657 | Stage 2 dialogue-turn SFT with `-1` target masking, turn metrics, caching, and CLI |
| 6 | [`src/rl.py`](../src/rl.py) | 595 | Stage 3 mini-GRPO with verifiable couplet rubric, `k3` KL penalty, batched rollouts, and CLI |
| 7 | [`src/sample.py`](../src/sample.py) | 372 | Checkpoint loading, UTF-8-safe streaming, interactive REPL, leaderboard `--list`, and sampling CLI |
| 8 | [`src/visualize.py`](../src/visualize.py) | 315 | Altair loss & RL reward curves, next-token probability bars, attention heatmaps, leaderboard, and token chips |
| 9 | [`main.py`](../main.py) | 538 | Reactive marimo studio wiring training, stage-aware leaderboard/charts, playground, and X-Ray |
| 10 | [`tests/test_pipeline.py`](../tests/test_pipeline.py) | 1,188 | Unit and E2E tests covering tokenizers, pretraining, SFT, GRPO RL, streaming, inspection, charts, CLI, and MPS |

---

## Hyperparameter Cheat Sheet

Quick reference for the main fields in [`TrainConfig`](../src/hyperparameters.py#L337-L372) and [`SampleConfig`](../src/sample.py#L26-L35):

| Parameter | Plain-English Meaning | Effect of Increasing / Changing It |
| :--- | :--- | :--- |
| `arch` | Block design (`modern` default vs. `gpt2`) | `modern` uses RoPE, `RMSNorm`, QK-Norm, `ReLU²`; `gpt2` matches OpenAI GPT-2 |
| `init_from` | Where weights start (`scratch`, `gpt2`..`gpt2-xl`, or checkpoint path) | Pretrained GPT-2 auto-selects `arch="gpt2"` and `tokenizer="gpt2"` |
| `text_file` / `corpus_id` | Local UTF-8 `.txt` path & content-hashed ID (`TrainConfig`) | Trains on custom text under `data/tokens/<corpus_id>/` without touching Tiny Shakespeare |
| `tokenizer` / `bpe_vocab_size` | Tokenizer kind (`bpe`, `char`, `gpt2`) & BPE target vocab (`>= 257`) | Larger BPE vocab shortens sequences; `char` is great for inspecting letter-by-letter learning |
| `n_layer` | Number of stacked Transformer blocks | Deeper reasoning capacity; slower & uses more memory |
| `n_head` | Number of parallel attention heads per block | More specialized attention patterns (`n_embd % n_head == 0`; even `head_dim` required in `modern` for RoPE) |
| `n_embd` | Width of each token's feature vector (`C`) | Richer token representations; parameter count grows ~quadratically |
| `block_size` | Maximum context window length (`T`) | Longer memory; attention cost grows quadratically with `T` |
| `vocab_size` | Model embedding table size | Set from tokenizer & padded to a multiple of 64 (`1,024` default BPE, `65→128` char, `50,257→50,304` GPT-2) |
| `bias` | Include additive bias terms in linear / norm layers | `False` by default for scratch training; `True` for pretrained GPT-2 |
| `batch_size` | Number of chunks processed simultaneously (`B`) | Smoother gradients & faster throughput; uses more memory |
| `gradient_accumulation_steps` | Micro-batches summed before one weight update | Simulates a larger effective batch (`batch_size × accum`) without extra VRAM |
| `dropout` | Fraction of activations randomly zeroed in training | Reduces overfitting; too high makes learning slow/noisy |
| `learning_rate` / `min_lr` | Peak & final step sizes for AdamW | Too high → loss explodes (`NaN`); too low → learns painfully slowly |
| `warmup_iters` / `lr_decay_iters` | Warmup steps & cosine decay horizon | Warmup stabilizes early steps; `lr_decay_iters=0` keeps LR constant |
| `max_iters` | Total training micro-steps to run | More training time; watch `val loss` so you don't overfit |
| `early_stopping_patience` | Eval rounds without val improvement before stopping | Saves GPU time and restores best validation weights (`0` disables) |
| `weight_decay` | Shrinkage penalty on 2D weight matrices | Regularizes model against memorization |
| `grad_clip` | Maximum allowed gradient norm | Prevents sudden training spikes |
| `mixed_precision` | Number format (`no` for `fp32`, `bf16`, `fp16`) | `bf16`/`fp16` speeds up GPU/MPS training & halves activation memory (MPS supports `bf16` or `no`) |
| `compile` / `compile_mode` | `torch.compile` toggle & Inductor mode | CUDA defaults to `reduce-overhead` (CUDA Graphs) |
| `seed` | Random seed (`42` default, or `None`) | Makes weight init and `TokenBatcher` sampling reproducible |
| `start` / `num_samples` / `max_new_tokens` | Prompt, parallel batch count, & output length (`SampleConfig`) | Controls what prompt seeds generation, how many scenes run in parallel, and how long they run |
| `temperature` | Creativity dial during generation (`SampleConfig`) | `0.0` = deterministic greedy; lower = safer/repetitive; higher = diverse/chaotic |
| `top_k` | Keep only the top `k` most likely next tokens (`SampleConfig`) | Lower = fewer weird tokens; `None` (`0` in CLI/UI) = disable top-k filtering |
| `top_p` | Keep smallest token set summing to `top_p` (`SampleConfig`) | Nucleus sampling (`0 < top_p <= 1.0`, e.g. `0.9`); `None` = disabled |
| `seed` / `stop_on_eot` / `stream` | Generation RNG seed, EOT stop toggle, & live streaming (`SampleConfig`) | Makes generation reproducible, stops on `<\|endoftext\|>`, and prints tokens live |
