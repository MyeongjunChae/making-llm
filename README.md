# A GPT in pure C, trained from scratch

A 1.26 million parameter GPT that learns to write Shakespeare on a laptop CPU.
No PyTorch, no NumPy, no BLAS, no autograd, no GPU. Just C, a flat `float*`, and
an explicit backward pass for every kernel.

This follows [Bernardo Olisan's "Building an LLM From Scratch"][article] down to
the equations, the initialisation and the hyper-parameters. The article stops at
the forward pass and says so ("the backward pass would double the length of this
post"), so everything from `gpt_backward` onwards here is written from scratch
and verified against finite differences.

[article]: https://blog.bernardoolisan.com/posts/building-an-llm-from-scratch-in-c

```
$ llm sample --ckpt checkpoints/gpt-1.26m.bin --prompt "ROMEO:" --tokens 200
```

## Results

| | |
|---|---|
| Parameters | **1,258,240** (5,032,960 bytes as float32) |
| Corpus | tinyshakespeare, 1,115,394 bytes |
| Tokenizer | byte-level BPE, 1,792 merges, vocab 2,048 |
| Tokens | 359,259 (3.10x compression) |
| Untrained loss | 7.6473 (ln 2048 = 7.6246) |
| **Train loss, step 4000** | **2.93** (perplexity 18.7) |
| **Best val loss** | **5.0457** (perplexity 155.4) at step 1500 |
| Val loss, step 4000 | 5.7034 (perplexity 299.9) |
| Training | 4,000 steps, batch 32 x 64 tokens, AdamW |
| Hardware | i5-14400, 16 threads, no GPU |
| Speed | ~3,400 tokens/s (idle machine); 825-1,000 tok/s under CPU contention |
| Wall clock | 134 minutes for the 4,000 steps |
| Second run | 2,000 steps with `--dropout 0.1`: best val 5.0756, train 4.40 (see below) |

The article reports a trained loss of 3.9490 (perplexity 51.9). That number is
a *training* loss from a single logged step, so it is the right thing to compare
against the train loss here rather than the held-out one — and on that basis the
1.26M model here goes a little further: 2.93 at step 4000.

### Overfitting, honestly

4000 steps x 2048 tokens is 8.2M tokens through a 359k-token corpus: about 24
epochs. The train loss keeps falling (4.10 at step 1500 -> 2.93 at step 4000)
while held-out loss bottoms out at 5.0457 at step 1500 and then climbs to 5.70.
That is plain memorisation, and the `.best` checkpoint is the one to sample from
if you care about generalisation.

One caveat about the val number: the split is contiguous (the last 5% of the
corpus), not shuffled, so "val loss" measures generalisation to one particular
stretch of Shakespeare rather than to Shakespeare in general. The step-4000
checkpoint, despite the worse val loss, actually produces the more fluent text
below because it has memorised more of the training text.

```
ROMEO: pleader, Pisaular, you shall
be my newly rophant sight: pardon you have heard.
To whom my business bud my sons and young room,
Douts my brother Pomfreen?

ISABELLA:
I am for good musicions, and fet's news:
Petruchio that I must. Go the queen wed
```

(`llm sample --ckpt checkpoints/gpt-1.26m.bin --prompt "ROMEO:" --tokens 300 --temp 0.8 --top-k 40`)

The first fix to try is regularisation, not more steps: `--dropout 0.1` and/or
early stopping. Dropout is implemented and wired through every kernel; it is off
by default to keep the default run identical to the article's setup.

### So I ran it: dropout 0.1, 2000 steps

Same seed, same schedule, same batch, `--dropout 0.1`:

| step | no dropout | dropout 0.1 |
|---|---|---|
| 250 | **6.2787** | 6.7044 |
| 500 | **5.5101** | 5.7213 |
| 750 | **5.2579** | 5.4610 |
| 1000 | **5.1215** | 5.3060 |
| 1250 | **5.0622** | 5.1951 |
| 1500 | **5.0457** | 5.1201 |
| 1750 | 5.0764 | **5.0812** |
| 2000 | 5.0928 | **5.0756** |

The honest verdict: **dropout did not beat the early-stopped baseline.** Its best
val loss is 5.0756 against 5.0457 for the unregularised run at step 1500 — 0.03
worse, and it is still drifting down when the budget runs out rather than
crossing below. What dropout does buy is stability: it beats the unregularised
run at the same 2000-step budget (5.0756 vs 5.0928) and its curve is flat instead
of turning sharply upward. At 359k tokens and 1.26M parameters the model is not
over-parameterised enough for dropout to pay for itself; the dominating problem
is 24 epochs over one small corpus, which only more data fixes.

The 2000-step dropout checkpoint also writes less fluent text than the memorising
4000-step one — it has learned the shape of the dialogue without memorising lines:

```
ROMEO: baw him Must is thy friend,
And wilt thought your subjection to our, bird
My what, mistress it the bused the banus.
Pest lords, sir; whian in dise, if I surst my son.
```

(`checkpoints/gpt-1.26m-dropout.bin`, val 5.0756, train 4.40 — the lower train
loss of the 4000-step model is exactly the memorisation gap.)

## Architecture

Exactly the article's model:

```
tokens ──► wte[tok] + wpe[pos]                     [B,T,128]
       ──► 4 x TransformerBlock
             x = x + Wo(dropout(MHA(LN1(x))))      (Wo optional, see below)
             x = x + W2(dropout(GELU(W1(LN2(x))))) 
       ──► LN_final ──► wout                        [B,T,2048]
```

| | |
|---|---|
| vocab | 2048 |
| context | 64 |
| embedding | 128 |
| heads | 8 (d_head = 16) |
| layers | 4 |
| FFN hidden | 512 |
| activation | GELU (tanh approximation) |
| norm | LayerNorm, pre-norm, eps 1e-5 |
| init | N(0, 0.02) for matrices, 1/0 for norm gains/biases |
| biases | FFN only — no attention biases, no output-head bias |

### The missing `W_o`

The article builds multi-head attention by concatenating the heads and stopping
there. Its own comment says:

> `// In real GPT-2 there's a final W_o projection here ([d_out, d_out]) that`
> `// mixes information across heads. Skipping for now`

That is why its parameter count is 1,258,240: the block is 181,376 parameters
(`W_qkv` 49,152 + FFN 131,712 + two LayerNorms 512) with no output projection.

This repo is faithful by default (`--use-wo` is off), so `llm params` prints
exactly 1,258,240 and `llm export` writes exactly 5,032,960 bytes. Passing
`--use-wo` adds the real GPT-2 projection and gives 1,323,776 parameters; both
variants are gradient-checked.

## Build

Windows / MSVC:

```bat
build.bat
```

The script finds Visual Studio through `vswhere`, so it works from a plain
prompt. It compiles with `/O2 /arch:AVX2 /fp:fast /openmp`.

Linux / macOS / MinGW:

```sh
make            # cc -O3 -march=native -ffast-math -fopenmp
```

## Train it

```sh
# 1. corpus (1,115,394 bytes)
powershell -ExecutionPolicy Bypass -File scripts/download_data.ps1

# 2. learn the tokenizer: 1,792 merges -> 359,259 tokens, 3.10x
llm bpe --data data/tinyshakespeare.txt --merges 1792 --out data/tinyshakespeare

# 3. train (about 40 minutes on 10 cores)
llm train --tokens data/tinyshakespeare.tokens.bin \
          --merges data/tinyshakespeare.merges.bin \
          --out checkpoints/gpt-1.26m.bin \
          --steps 4000 --batch 32 --ctx 64 \
          --lr 1e-3 --min-lr 1e-4 --warmup 100 \
          --weight-decay 0.1 --grad-clip 1.0 --threads 16

# 4. generate
llm sample --ckpt checkpoints/gpt-1.26m.bin --prompt "ROMEO:" --tokens 200 --temp 0.8 --top-k 40

# 5. the article's raw weights file (5,032,960 bytes, no header)
llm export --ckpt checkpoints/gpt-1.26m.bin --out weights.bin
```

`--resume` continues from an existing checkpoint, including the AdamW moments.
`--dropout 0.1` turns on dropout in every place the architecture has it (embedding,
attention output, FFN output) — worth using here, see the overfitting note above.

## Verifying it, instead of trusting it

A from-scratch backward pass is exactly the kind of code that looks right and is
wrong. Four checks ship with the binary:

```
llm lncheck     # LayerNorm fwd/bwd against finite differences
llm attncheck   # causal multi-head attention fwd/bwd, in isolation
llm gradcheck   # the whole model, every parameter, both attention variants,
                # plus --dropout 0.1 for the dropout backward
llm roundtrip   # BPE encode -> decode is byte-identical
```

`gradcheck` does two things. First it probes individual coordinates with central
differences. Then — because a single coordinate with a gradient near zero is
drowned by float32 rounding — it checks **directional derivatives**: pick a
random sign vector `v` over all 1.26M parameters and compare

```
( L(w + h v) - L(w - h v) ) / 2h     against     sum_i g_i v_i
```

That aggregates the whole gradient into one number and resolves to ~1e-4. It is
what catches a residual connection that silently drops its gradient.

`gradcheck --dropout 0.1` checks the dropout path too. Dropout is stochastic, so
two forwards of the same weights would use different masks and finite differences
would measure mask noise. Reseeding the RNG immediately before every forward makes
the mask a fixed function of the weights, which is exactly the thing whose
derivative the analytic backward computes — including the `1/(1-p)` scaling.

Run everything:

```sh
powershell -ExecutionPolicy Bypass -File tests/run_checks.ps1
```

Three real bugs this found, for the record:

1. `layernorm_backward` accumulated `dgamma`/`dbeta` inside a `#pragma omp`
   row loop — a data race.
2. The forward pass overwrote `resid[l+1]` with the FFN output, destroying the
   snapshot that LN2's backward needed.
3. Both residual adds lost their gradient: `layernorm_backward` *overwrites* its
   input gradient, so the `+1` path of `x + f(x)` was being thrown away.

## Speed

The article is deliberately naive. Here only the matrix multiply is optimised —
loop order so the inner loop walks contiguous memory, plus OpenMP over rows.
Nothing else about the maths changes.

| threads | tokens/s |
|---|---|
| 1 | 947 |
| 4 | 2,514 |
| 8 | 3,372 |
| 16 | 3,444 |

A step is 32 windows x 64 tokens = 2,048 tokens, so ~0.6 s/step.

## Layout

```
src/tensor.c      matmul, layernorm, gelu, softmax, cross-entropy (+ backward)
src/tokenizer.c   byte-level BPE: training, encode/decode, serialisation
src/model.c       GPT: parameters, forward, backward, checkpoints
src/train.c       dataloader, AdamW, cosine LR, evaluation
src/sample.c      autoregressive sampling with temperature and top-k
src/main.c        CLI, and the lncheck / attncheck / gradcheck harnesses
```

## Checkpoint format

`GPTCLM01`, little-endian:

```
magic[8] = "GPTCLM01"
int      version = 1
int[8]   vocab, ctx, emb, heads, layers, hidden, num_merges, use_wo
float    eps
int64    step
int64    n_params
uint32[2 * num_merges]   merge table
float[n_params]          weights, in registry order
int      has_optimizer
float[n_params] x2       AdamW m and v (optional)
```

The tokenizer is inside the checkpoint, so `llm sample` needs nothing else.
`llm export` writes the bare float strip instead — no header, no names, exactly
the `weights.bin` the article ends up with.

## Notes and honest differences

- **Backward pass**: not in the article; written here and verified numerically.
- **Compression**: 359,259 tokens vs the article's 359,266. Same 3.10x; the
  seven-token difference is tie-breaking between equally frequent pairs.
- **Hyper-parameters**: the article never prints its optimiser settings, so the
  AdamW/cosine schedule here is my choice, not a reproduction.
- **`W_o`**: off by default to match the article's parameter count. `--use-wo`
  turns it on.
- **Korean**: the tokenizer and the training loop are corpus-agnostic. Point
  `--data` at Korean text and re-run `bpe` with a larger `--merges`; expect
  roughly 2-3x more tokens per character than English at the same vocabulary
  size, so the model will need more parameters to reach the same loss.

## License

MIT.
