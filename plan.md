# mellow — Mini-GPT: From Mathematics to Working Language Model

Master specification for building a small decoder-only GPT from scratch in PyTorch.
This file is the source of truth for every AI coding agent (Claude Code, Codex, etc.) working on this repo.

---

## 1. Goal and scope

**Goal:** Build, train and understand a miniature GPT language model from randomly initialized weights.

**In scope**
- Character-level tokenizer first, optional BPE tokenizer later
- Decoder-only Transformer written by hand (no `nn.Transformer`, no `nn.MultiheadAttention`)
- Training loop, checkpointing, loss tracking
- Autoregressive text generation with temperature and top-k
- Documentation of the architecture and the math

**Out of scope**
- Reproducing ChatGPT or any large foundation model
- RLHF, instruction tuning, multi-GPU or distributed training
- Using pretrained weights

**Budget:** 3–4 weeks · 1.5–2 hrs/day · 35–45 hrs total · moderate difficulty

**Hardware:** MacBook Pro (Apple Silicon, 32 GB unified memory) — train on the `mps` device, fall back to `cpu`.

---

## 2. Ground rules (for humans and agents)

1. **Never merge a component you cannot explain.** If it can't be explained in plain words plus the math, it isn't done.
2. **One component per task.** Don't ask an agent to "build the whole GPT" in one prompt.
3. **Every component ships with tests.** Shape tests at a minimum, plus behavioural tests where possible (e.g. causal mask leaks no future information).
4. **Get an independent review of the critical parts.** Attention, masking, loss and the training loop get a second-agent review before they count as done.
5. **Commit small and often.** Make one commit per component that passes its tests.
6. **Write down what you learned** in `docs/` after each component.
7. **Follow the engineering standards** in [CONTRIBUTING.md](CONTRIBUTING.md) (branching, commits, code style, testing, reviews), and use the workflow skills in `.claude/skills/` (listed in [CLAUDE.md](CLAUDE.md)).

### Per-component cycle

1. Understand the concept
2. Ask an AI to explain the math, then restate it yourself
3. Implement it (you or Claude Code)
4. Run the unit tests
5. Inspect real outputs: shapes, values, attention maps
6. Get an independent review (Codex or a second agent)
7. Document it in `docs/`

### Roles

| Activity | Owner |
|---|---|
| Define architecture and acceptance criteria | You (+ AI chat) |
| Explain the math | AI chat |
| Write the implementation | Claude Code |
| Independent code review | Codex |
| Run experiments | You + coding agent |
| Validate mathematical correctness | You (+ AI chat) |
| Documentation | You + AI |

---

## 3. Tech stack

- Python 3.11+
- PyTorch (MPS backend)
- `numpy`, `matplotlib` (loss plots), `pytest`
- `fastapi` + `uvicorn` for the visualiser's localhost server and WebSocket (section 8.6)
- Three.js + lil-gui (vendored ES modules, no Node/npm build) for the 3D scene
- Optional: `gradio` for a simple generation interface
- Optional: `tiktoken` (BPE comparison)
- Git for version control

---

## 4. Repository layout

```
mellow/
├── plan.md                 # this file
├── README.md               # quickstart: install, train, generate
├── pyproject.toml          # or requirements.txt
├── data/
│   ├── raw/                # downloaded corpora (gitignored)
│   └── processed/          # encoded train/val .bin files (gitignored)
├── mellow/
│   ├── __init__.py
│   ├── tokenizer.py        # CharTokenizer (+ optional BPE)
│   ├── data.py             # dataset prep, train/val split, batch sampling
│   ├── attention.py        # single-head + multi-head causal self-attention
│   ├── layers.py           # MLP, LayerNorm (hand-written), Block
│   ├── model.py            # GPT: embeddings + blocks + LM head
│   ├── config.py           # dataclass configs
│   ├── train.py            # training loop, eval, checkpointing
│   ├── generate.py         # sampling: greedy, temperature, top-k
│   ├── trace.py            # forward hooks → dict of intermediate tensors
│   ├── server.py           # FastAPI + WebSocket server for the 3D visualiser
│   ├── viz/                # one plotting module per stage (pure functions)
│   └── utils.py            # device selection, seeding, logging
├── scripts/
│   ├── prepare_data.py
│   ├── plot_loss.py
│   ├── chat.py             # CLI / Gradio text-generation interface
│   └── make_figures.py     # regenerate all docs/figures from a checkpoint
├── web/                    # realtime 3D visualiser (no build step)
│   ├── index.html
│   ├── main.js             # scene setup, WebSocket client, controls
│   ├── scene/              # tokens.js, embeddings.js, tower.js, attention.js, output.js, cloud.js
│   └── vendor/             # three.module.js, OrbitControls, lil-gui (vendored)
├── tests/
│   ├── test_tokenizer.py
│   ├── test_data.py
│   ├── test_attention.py
│   ├── test_layers.py
│   ├── test_model.py
│   └── test_generate.py
├── checkpoints/            # gitignored
├── runs/                   # loss logs, plots (gitignored)
└── docs/
    ├── figures/            # generated PNGs embedded in the docs
    ├── 01-tokenization.md
    ├── 02-embeddings.md
    ├── 03-attention.md
    ├── 04-transformer-block.md
    ├── 05-training.md
    └── 06-generation.md
```

---

## 5. Dataset

- **Primary:** Tiny Shakespeare (~1 MB, character-level). It's fast to iterate on and easy to judge by eye.
- **Stretch:** TinyStories (a subset) with a BPE tokenizer, to get more coherent English.
- **Split:** 90% train / 10% val, contiguous (no shuffling across the boundary).

---

## 6. Model configuration

Start tiny, confirm the model can overfit, then scale up.

| Config | `n_layer` | `n_head` | `n_embd` | `block_size` | `vocab` | Params (approx.) | Purpose |
|---|---|---|---|---|---|---|---|
| `debug` | 2 | 2 | 64 | 32 | ~65 | ~0.1M | Unit tests, overfit one batch |
| `small` | 4 | 4 | 128 | 128 | ~65 | ~0.8M | First real training run |
| `base` | 6 | 6 | 384 | 256 | ~65 | ~10M | Main Shakespeare model |

Default training hyperparameters (`base`):
- Optimizer: AdamW, lr `3e-4`, betas `(0.9, 0.95)`, weight decay `0.1`
- Warmup of 100 steps, then cosine decay
- Batch size 64, dropout 0.2, gradient clipping 1.0
- 5,000 steps, evaluating every 250 steps on 200 batches

**Sanity targets (char-level Shakespeare)**
- Initial loss ≈ `ln(65) ≈ 4.17`. If it's far off, initialization is wrong.
- `debug` config overfits a single batch to loss < 0.1
- `base` reaches val loss ≈ 1.5 or lower

---

## 7. Four-week roadmap

### Week 1 — Foundations and data (8–10 hrs)

**Concepts:** tokenization, vocabulary, token embeddings, positional embeddings, matrix operations, Q/K/V, attention scores, softmax.

**Tasks**
- [x] Set up the project: repo, `pyproject.toml`, `pytest`, device helper (`mps`/`cpu`), seeding
- [ ] `CharTokenizer` with `encode`/`decode`, where `decode(encode(s)) == s`
- [ ] `prepare_data.py`: download, encode, write `train.bin`/`val.bin`
- [ ] `get_batch(split)` returns `x, y` of shape `(B, T)`, with `y` being `x` shifted by one
- [ ] Token embedding + learned positional embedding producing `(B, T, C)`
- [ ] Standalone **single-head** self-attention in plain PyTorch, verified by hand on a 3×3 example
- [ ] Docs: `01-tokenization.md`, `02-embeddings.md`

**Deliverable:** working tokenizer, data pipeline and a single-head attention module.

### Week 2 — Transformer (10–12 hrs)

**Concepts:** scaled dot-product attention, causal masking, multi-head attention, feed-forward network, LayerNorm, residual connections, pre-norm blocks.

**Tasks**
- [ ] Scaled dot-product attention with a `1/sqrt(d_k)` scale
- [ ] Causal mask, with a test that changing token `t+1` does not change the output at position `t`
- [ ] Multi-head attention: split heads, attend, concatenate, output projection
- [ ] Cross-check against `F.scaled_dot_product_attention(is_causal=True)` (to within `1e-5`)
- [ ] Hand-written LayerNorm, cross-checked against `nn.LayerNorm`
- [ ] MLP: `Linear(C, 4C) → GELU → Linear(4C, C) → Dropout`
- [ ] Pre-norm `Block`: `x = x + attn(ln1(x)); x = x + mlp(ln2(x))`
- [ ] Independent review of attention and masking
- [ ] Docs: `03-attention.md`, `04-transformer-block.md`

**Deliverable:** a decoder-only Transformer stack that passes all shape and causality tests.

### Week 3 — GPT and training (10–12 hrs)

**Concepts:** next-token prediction, cross-entropy loss, backpropagation, AdamW, train/val split, learning-rate schedules, checkpointing.

**Tasks**
- [ ] `GPT` model: embeddings → N blocks → final LayerNorm → LM head (weights tied with the token embedding)
- [ ] Weight init: normal(0, 0.02), with residual projections scaled by `1/sqrt(2·n_layer)`
- [ ] `forward(idx, targets=None)` returns `(logits, loss)`
- [ ] Check initial loss ≈ `ln(vocab_size)`
- [ ] Overfit a single batch with the `debug` config
- [ ] Training loop: AdamW, warmup + cosine LR, gradient clipping, periodic eval
- [ ] Checkpoint save/resume (model, optimizer, step, config)
- [ ] Log train/val loss to `runs/*.csv`, plot with `plot_loss.py`
- [ ] Train `small`, then `base`
- [ ] Independent review of the loss and training loop
- [ ] Docs: `05-training.md`

**Deliverable:** a GPT trained from random init, with saved checkpoints and loss curves.

### Week 4 — Generation, evaluation, polish (8–11 hrs)

**Concepts:** autoregressive decoding, temperature, top-k (optionally top-p), overfitting, evaluation, inference optimization.

**Tasks**
- [ ] `generate(idx, max_new_tokens, temperature, top_k)` that crops context to `block_size`
- [ ] Tests: `temperature → 0` matches greedy; top-k never samples outside the top k
- [ ] Compare samples across temperatures (0.5 / 0.8 / 1.0 / 1.5) and top-k values
- [ ] Analyze train vs. val loss: spot overfitting, try dropout and model-size changes
- [ ] Optional: KV cache for faster inference and a benchmark (tokens/sec)
- [ ] `chat.py`: CLI or Gradio interface that loads a checkpoint and generates text
- [ ] README with quickstart; finish `06-generation.md`
- [ ] Final architecture diagram plus math summary in `docs/`

**Deliverable:** a working mini-GPT application with a text-generation interface and full docs.

---

## 8. Execution strategy (phased)

The roadmap in section 7 says *what* gets built each week. This section says *how* to carry it out: nine phases run in a strict order, and each one ends at a **gate**, a set of checks that must all pass before the next phase starts. A phase isn't done because the time ran out. It's done when its gate passes.

### 8.1 Strategy principles

1. **Bottom-up, test-first.** Build the smallest component, prove it works in isolation, then put it together with the others. Nothing is integrated until its unit tests are green.
2. **Debug config everywhere.** Every phase up to training runs on the `debug` config, on CPU and MPS. Only Phase 6 uses `small` and `base`.
3. **Reference cross-checks over trust.** Wherever PyTorch has an equivalent op (`F.scaled_dot_product_attention`, `nn.LayerNorm`, `F.cross_entropy`), compare the hand-written version against it numerically.
4. **Critical path first.** Attention → Block → GPT → training loop is the critical path. Docs and polish can slip; the critical path can't.
5. **Gates are binary.** If a gate fails, stop and follow the playbook in 8.4 instead of moving on.

### 8.2 Phase overview

| Phase | Name | Week | Est. hrs | Depends on | Review gate? |
|---|---|---|---|---|---|
| 0 | Environment and scaffolding | 1 | 2 | — | No |
| 1 | Tokenizer and data pipeline | 1 | 4 | 0 | No |
| 2 | Attention core | 1–2 | 6 | 1 | **Yes** |
| 3 | Transformer block | 2 | 4 | 2 | No |
| 4 | GPT assembly and sanity checks | 3 | 4 | 3 | **Yes** (loss) |
| 5 | Training infrastructure | 3 | 5 | 4 | **Yes** |
| 6 | Training runs and experiments | 3–4 | 6 | 5 | No |
| 7 | Generation and interface | 4 | 4 | 4 (code), 6 (good samples) | No |
| 8 | Documentation, polish, DoD audit | 4 | 4 | 6, 7 | No |
| 9 | Stretch goals (optional) | after DoD | — | 8 | Per item |
| | **Total** | | **≈39** | | |

That leaves about 6 hours of the 45-hour budget as buffer, mostly meant for Phases 2 and 5, the ones most likely to overrun.

---

### Phase 0 — Environment and scaffolding (≈2 hrs)

**Goal:** an empty but runnable project where `pytest` passes and the device helper picks `mps`.

**Steps**
1. `git init`; add `.gitignore` (`data/raw`, `data/processed`, `checkpoints/`, `runs/`, `__pycache__`, `.venv`).
2. Create a Python 3.11+ virtualenv; write `pyproject.toml` with `torch`, `numpy`, `matplotlib`, `pytest`.
3. Create the directory layout from section 4 with empty modules.
4. `mellow/utils.py`: `get_device()` (mps → cpu), `set_seed(seed)` (python, numpy, torch).
5. `mellow/config.py`: `GPTConfig` and `TrainConfig` dataclasses, plus `debug` / `small` / `base` presets from section 6.
6. A smoke test, `tests/test_utils.py`, that asserts the device is valid and seeding is reproducible.

**Gate**
- [x] `pytest -q` passes
- [x] `python -c "from mellow.utils import get_device; print(get_device())"` prints `mps`
- [x] First commit: `chore: project scaffolding`
- Deferred to Phase 1: the Phase 0 visuals (pipeline map and an empty 3D scene skeleton, §8.5/§8.6)

---

### Phase 1 — Tokenizer and data pipeline (≈4 hrs)

**Goal:** Tiny Shakespeare is encoded on disk, and `get_batch` returns correctly shifted `(x, y)` pairs.

**Steps**
1. `CharTokenizer`: build the vocabulary from text, `encode`, `decode`, `vocab_size`, save/load the vocabulary as JSON.
2. `tests/test_tokenizer.py`: round trip `decode(encode(s)) == s`, stable ids, unknown-character behaviour defined.
3. `scripts/prepare_data.py`: download to `data/raw/`, apply the 90/10 contiguous split, write `train.bin` / `val.bin` (`uint16`) plus `meta.json`.
4. `mellow/data.py`: `get_batch(split, B, T, device)` using random offsets into a memmap.
5. `tests/test_data.py`: shapes `(B, T)`, `y[:, :-1] == x[:, 1:]`, every index `< vocab_size`, no sample crosses the train/val boundary.
6. Write `docs/01-tokenization.md`.

**Gate**
- [ ] Tokenizer and data tests pass
- [ ] `vocab_size == 65` for Tiny Shakespeare
- [ ] Decoding a random batch by hand gives readable Shakespeare
- [ ] Commits: `feat: char tokenizer`, `feat: data pipeline`

---

### Phase 2 — Attention core (≈6 hrs) · critical path · review gate

**Goal:** correct, causal, multi-head self-attention written by hand.

**Steps** (one sub-component per agent task, in this order)
1. Token and positional embeddings (`(B, T) → (B, T, C)`), with a shape test. Write `docs/02-embeddings.md`.
2. **Single-head** attention with no mask. Verify it by hand on a 3×3 toy example (compute Q, K, V and the softmax on paper, then compare).
3. Add the `1/sqrt(d_k)` scale, and test that score variance stays about 1 for random inputs.
4. Add the causal mask (a `register_buffer` lower-triangular matrix, filled with `-inf` before the softmax).
5. **Causality test:** perturb token `t+1` and assert the outputs at positions `≤ t` don't change (`torch.allclose`).
6. Multi-head attention: project → reshape to `(B, nh, T, hs)` → attend → concatenate → output projection, with attention dropout and residual dropout.
7. Reference test: with identical weights and dropout set to 0, the output matches `F.scaled_dot_product_attention(is_causal=True)` to within `1e-5`.
8. Run every attention test on both `cpu` and `mps`.
9. **Independent review** using the review template in section 10. Fix the findings, then re-run the tests.
10. Write `docs/03-attention.md` and restate the math in your own words (Rule 1).

**Gate**
- [ ] All attention tests pass on CPU and MPS
- [ ] The causality and reference tests pass
- [ ] Review findings are resolved or explicitly accepted with a reason
- [ ] You can derive `softmax(QKᵀ/√d_k + M)V` and explain why the mask goes *before* the softmax
- [ ] Commits: one per sub-component (embeddings, single-head, causal, multi-head)

---

### Phase 3 — Transformer block (≈4 hrs)

**Goal:** a pre-norm `Block` that preserves shape and passes gradients.

**Steps**
1. Hand-written `LayerNorm` (learnable γ, β, `eps=1e-5`), cross-checked against `nn.LayerNorm` to within `1e-6`.
2. `MLP`: `Linear(C, 4C) → GELU → Linear(4C, C) → Dropout`, with a shape test.
3. `Block`: `x = x + attn(ln1(x)); x = x + mlp(ln2(x))`.
4. Tests: shape is preserved, the block is still causal (rerun the perturbation test on the block), and gradients reach every parameter (no `None` grads after `.backward()`).
5. Write `docs/04-transformer-block.md`, covering why pre-norm and why residual connections.

**Gate**
- [ ] Layer tests pass on CPU and MPS
- [ ] A stack of `n_layer` blocks on the `debug` config is still causal
- [ ] Commit: `feat: transformer block`

---

### Phase 4 — GPT assembly and sanity checks (≈4 hrs) · review gate (loss)

**Goal:** a complete model that starts at the right loss and can memorize one batch.

**Steps**
1. `GPT`: token and positional embeddings → N blocks → `ln_f` → `lm_head`, with the LM head's weights tied to the token embedding.
2. Initialization: `normal(0, 0.02)`, zero biases, residual projections scaled by `1/sqrt(2·n_layer)`.
3. `forward(idx, targets=None) → (logits, loss)`, using `F.cross_entropy` on flattened `(B·T, V)` logits.
4. A parameter-count helper. Check it against the approximate figures in section 6.
5. **Initial-loss check:** on the `debug` config at random init, the loss is about `4.17 ± 0.1`.
6. **Overfit one batch:** on the `debug` config, train about 500 steps on a single fixed batch until the loss is below 0.1.
7. **Independent review** of the loss computation and the target alignment (off-by-one errors).

**Gate**
- [ ] `tests/test_model.py` passes (shapes, weight tying, loss is `None` when no targets are given)
- [ ] Initial loss ≈ `ln(65)`
- [ ] Overfitting one batch reaches loss < 0.1
- [ ] Commit: `feat: GPT model`

---

### Phase 5 — Training infrastructure (≈5 hrs) · critical path · review gate

**Goal:** a training loop you can resume from a checkpoint, with logging.

**Steps**
1. AdamW with parameter groups: weight decay on 2-D weights, none on biases, LayerNorm or embeddings.
2. LR schedule: linear warmup, then cosine decay to `0.1 × lr`. Unit-test it at steps 0, warmup, the midpoint and the last step.
3. Loop: `get_batch` → forward → backward → clip grads (1.0) → step → zero grads.
4. `estimate_loss()`: switch to `model.eval()`, average over `eval_iters` batches for both splits under `torch.no_grad()`, then switch back to `model.train()`.
5. Logging: step, train loss, val loss, LR, gradient norm and tokens/sec, appended to `runs/<run>/log.csv`.
6. Checkpoints: save model, optimizer, step, config and best val loss; `--resume` continues from them.
7. **Resume test:** train 100 steps; train 50 steps, save, resume and train 50 more. The losses should match closely when the seed is fixed.
8. `scripts/plot_loss.py`: plot train and val curves from the CSV.
9. **Independent review** of the training loop: `eval`/`train` mode switching, `zero_grad` placement, clipping order, LR schedule.

**Gate**
- [ ] A `debug` config run of 500 steps finishes, and the loss falls well below 4.17
- [ ] Resume works, and the plot renders
- [ ] Review findings are resolved
- [ ] Commit: `feat: training loop`

---

### Phase 6 — Training runs and experiments (≈6 hrs of hands-on time; training wall-clock time on top)

**Goal:** a trained `base` model with val loss ≤ 1.5, and an understanding of how it behaves.

**Steps**
1. **`small` run:** this measures throughput on MPS and confirms the curves look healthy. Use the tokens/sec figure to estimate how long `base` will take.
2. **`base` run:** 5,000 steps with the section 6 hyperparameters. Run it in the background with checkpoints every eval.
3. Watch for problems: gradient-norm spikes, NaNs, or a val loss that diverges from train loss. If MPS misbehaves, reproduce on CPU with the `debug` config.
4. Experiments (one variable at a time; log each as its own run):
   - dropout 0.0 vs. 0.2, to see overfitting
   - model size `small` vs. `base`
   - optional: LR `1e-3` vs. `3e-4`
5. Write up the train/val analysis in `docs/05-training.md`, with the plots.

**Gate**
- [ ] `base` val loss ≤ 1.5 (or a documented explanation of the gap and what was tried)
- [ ] Loss plots are saved under `runs/` and referenced in the docs
- [ ] The best checkpoint is saved as `checkpoints/base_best.pt`

---

### Phase 7 — Generation and interface (≈4 hrs)

You can start the code in this phase on the `debug` model while the `base` model trains in Phase 6.

**Goal:** sampled Shakespeare-like text through a CLI.

**Steps**
1. `generate(idx, max_new_tokens, temperature=1.0, top_k=None)`: crop the context to `block_size`, take the last-position logits, divide by temperature, apply the top-k filter, softmax, then `multinomial`.
2. Tests: as temperature approaches 0 the output equals greedy (argmax); top-k never samples outside the top k; the output length is `T + max_new_tokens`; a fixed seed gives deterministic output.
3. `scripts/chat.py`: load a checkpoint and the tokenizer; flags for prompt, length, temperature and top-k.
4. A sample grid: temperatures 0.5 / 0.8 / 1.0 / 1.5 × top-k None / 10 / 40, saved to `runs/samples.md`.
5. Write `docs/06-generation.md`.

**Gate**
- [ ] Generation tests pass
- [ ] `python scripts/chat.py --ckpt checkpoints/base_best.pt --prompt "ROMEO:"` produces plausible text
- [ ] Commit: `feat: generation + CLI`

---

### Phase 8 — Documentation, polish, DoD audit (≈4 hrs)

**Steps**
1. README quickstart: install → prepare data → train → generate. Test it in a fresh clone.
2. Architecture diagram plus a one-page math summary in `docs/`.
3. Read `docs/01`–`06` through and fill in gaps; each one should be understandable on its own.
4. Tick off every item in section 9 (acceptance criteria) and link each to its test or artifact.
5. Final full test run on CPU and MPS; tag `v1.0`.

**Gate**
- [ ] Every acceptance criterion is ticked
- [ ] The README quickstart works from a clean checkout

---

### Phase 9 — Stretch goals (optional, after DoD)

Take these one at a time, each on its own branch, using the same component cycle and gates. Suggested order, by learning value per hour:
1. Attention-map visualization (cheap, and it makes Phase 2 easier to understand)
2. Top-p sampling
3. KV cache plus a tokens/sec benchmark (`torch.compile` if MPS supports it)
4. RoPE vs. learned positions (compare val loss)
5. BPE tokenizer → TinyStories subset

---

### 8.3 Working rhythm

- **Daily session (1.5–2 hrs):** about 10 min reviewing yesterday's notes and the open gate items → 60–90 min building one sub-component → 10 min running tests, committing and updating the checkboxes here.
- **One agent task = one sub-component**, using the prompt template in section 10. Never two at once.
- **Long training runs** go in the background (`nohup` or a separate terminal). Use that time for docs or Phase 7 code.
- **Weekly checkpoint (end of each week):** compare progress against the phase table. If you're more than one phase behind, cut from Phase 9 first, then trim experiments in Phase 6. Never cut a gate.

### 8.4 When a gate fails

| Symptom | First checks |
|---|---|
| Initial loss far from 4.17 | Init std, weight tying, logits shape `(B·T, V)` vs. targets `(B·T)` |
| Can't overfit one batch | LR too low or high, `zero_grad` missing, dropout not 0, targets misaligned |
| Causality test fails | Mask applied after the softmax, mask not cropped to `T`, wrong `tril` orientation |
| Reference mismatch > 1e-5 | Missing scale, softmax over the wrong dim, head reshape/transpose order |
| Loss NaN on MPS | Use `-inf` masking with `float32`; compare on CPU; `PYTORCH_ENABLE_MPS_FALLBACK=1` |
| Val loss rises early | Overfitting: raise dropout, shrink the model, or stop at the best checkpoint |

If you're still stuck after 45 minutes: shrink the problem (`debug` config, B=1, T=4), print every intermediate tensor, and ask a second agent to review only that function.

---

### 8.5 Parallel visualisation track

Alongside the build, each phase produces visuals that explain **its own stage of the GPT** to someone with no ML background. By the end, the visuals add up to an explainer that follows one prompt, such as `"ROMEO:"`, through every stage: text → tokens → embeddings → attention → blocks → probabilities → sampled text.

#### Principles

1. **Real tensors only.** Every visual is drawn from the actual model and data, never from made-up numbers. If a visual looks wrong, treat it as a possible bug.
2. **Built in the same phase.** The visual for a stage is built while that stage is fresh, not saved for the end. Each phase's gate includes its **Core** visuals.
3. **Plain-language caption.** Each visual has 2–3 sentences answering *"what am I looking at, and why does it matter?"* with no jargon left undefined.
4. **Same example throughout.** Every stage uses one short example string (e.g. `"To be or not"`), so a viewer can follow the same characters from start to finish.
5. **Keep the core code clean.** Intermediate values are captured with forward hooks in `mellow/trace.py`, so model code stays free of plotting logic.

#### Outputs

- **Static figures** (matplotlib, saved as PNG) go in `docs/figures/` and are embedded in `docs/01`–`06`, so they can be shared without running anything.
- **Realtime 3D visualiser** (`web/` and `mellow/server.py`, on `localhost`): a browser scene in Three.js, streamed live from the running model over a WebSocket. It shows the forward pass during generation and the model changing during training. See section 8.6.
- **Tracing helper** (`mellow/trace.py`): `trace(model, idx) → dict` of named intermediate values (embeddings, Q/K/V, attention weights per layer and head, residual stream per layer, logits, probabilities).
- **Plotting functions** (`mellow/viz/`): one module per stage, each a pure function from trace values to a figure, used for the static docs figures. The 3D visualiser uses the same `trace()` output but renders it in the browser.

#### Visuals per phase

| Phase | Stage explained | Core (required for the gate) | Extra (if time allows) |
|---|---|---|---|
| 0 | The big picture | End-to-end pipeline diagram ("the map") that every later visual refers back to; a 3D visualiser skeleton (section 8.6) | — |
| 1 | Text → numbers | Character → id lookup table for the example string; the vocabulary as a frequency bar chart; a picture of one `(x, y)` pair showing the shift-by-one | Train/val split shown as a timeline of the corpus |
| 2 | Embeddings and attention | Embedding vectors as a heatmap (tokens × dims); 3×3 toy attention worked step by step (scores → mask → softmax → weighted sum); a real attention-weight heatmap with the causal triangle visible; per-head maps side by side | Embedding PCA scatter (vowels vs. consonants vs. punctuation); hover over a token to see what it attends to |
| 3 | Transformer block | Activations before and after LayerNorm as histograms; a block flow diagram with the residual "highway" drawn; residual-stream norm per layer | MLP neuron activation histogram; which tokens fire the strongest neurons |
| 4 | Predicting the next token | Bar chart of next-character probabilities at random init (flat, which is why the loss is ln 65 ≈ 4.17) vs. after overfitting one batch (peaked) | Animation of the overfit run, with the probabilities sharpening step by step |
| 5 | Learning | LR schedule curve; live train and val loss curves; gradient-norm plot | A picture of one optimizer step: loss → gradients → weight update |
| 6 | Watching it learn | Text sampled from the same prompt at steps 0 / 500 / 2,000 / 5,000 (noise → word-like → Shakespeare-like); attention maps at init vs. trained | Embedding PCA at several checkpoints, showing clusters forming; a train vs. val overfitting plot from the dropout experiment |
| 7 | Generating text | Temperature slider that reshapes the probability bars; top-k cutoff shown on the same bars; token-by-token generation showing each chosen character and its probability | Visualising the context window sliding when the prompt is longer than `block_size` |
| 8 | Putting it together | The 3D visualiser finished end to end: "follow one prompt through GPT", with a guided tour that steps through each stage and links to its doc | Recorded screen capture of the tour for sharing |

#### Time and budget

- Core static visuals take about 30–45 min per phase, about **5 hrs** in total.
- The 3D visualiser takes about **9 hrs** (section 8.6). That replaces the 2 hrs planned for the Gradio explainer.
- That brings the total to about **53 hrs**, roughly 8 hrs over the 45-hour budget. Options, in order: (a) stop the 3D visualiser at its MVP (about 5 hrs, total about 49 hrs); (b) drop the Extra column; (c) add a fifth week.
- When a phase involves waiting, such as a training run in Phase 6, build its visuals during the wait.
- When a phase involves waiting, such as a training run in Phase 6, build its visuals during the wait.

#### Gate addition (applies to every phase)

- [ ] The phase's Core visuals are generated from real tensors by a script, not by hand
- [ ] Each has a plain-language caption and is embedded in the matching `docs/` page
- [ ] **"Explain it to a friend" test:** someone without ML background can say back what the visual shows, with only the caption to go on

---

### 8.6 Realtime 3D visualiser (localhost)

A browser page at `http://127.0.0.1:8000` that renders the GPT as a 3D scene and updates it **live** from the running model. It has two modes:

- **Inference mode:** type a prompt and watch the forward pass flow up through the model, one generated token at a time.
- **Training mode:** watch the model change as it trains. Loss falls, embeddings cluster, attention sharpens.

#### Architecture

```
┌──────────────── Python (MPS) ────────────────┐        ┌────────── Browser ──────────┐
│ model + trace.py hooks                       │        │ web/index.html              │
│   │                                          │        │  Three.js scene             │
│   ▼                                          │  WS    │  lil-gui controls           │
│ mellow/server.py (FastAPI + uvicorn)         │◀──────▶│  (prompt, temperature,      │
│   • /           → serves web/ static files   │  JSON  │   top-k, layer/head select, │
│   • /ws         → streams trace frames       │ frames │   play/pause, step)         │
│   • train hook  → publishes snapshots queue  │        │                             │
└──────────────────────────────────────────────┘        └─────────────────────────────┘
```

- **Backend:** FastAPI and uvicorn bound to `127.0.0.1` only. One WebSocket carries the frames. The model runs in a worker thread so it never blocks the event loop.
- **Frontend:** plain HTML and ES modules with no build step. Three.js and lil-gui are **vendored into `web/vendor/`**, so it works offline.
- **Training integration:** `train.py` gets an optional `--viz` flag. Every N steps it pushes a snapshot (loss, the embedding PCA, attention for a fixed probe sentence) to a queue that the server broadcasts. With the flag off, training pays no cost.

#### The 3D scene (bottom to top = data flow)

| Layer of the scene | What it shows | 3D encoding |
|---|---|---|
| **Token row** (floor) | The input characters | A row of labelled cubes along the x-axis (x = position) |
| **Embedding columns** | Each token's vector | A column of `C` small voxels above each token; colour = value (diverging blue–red) |
| **Transformer tower** | `n_layer` blocks | Stacked translucent slabs (y = layer). Token columns rise through them as the residual stream, and column brightness = residual norm |
| **Attention arcs** | Who attends to whom | Inside each slab, curved arcs from each token to earlier tokens. Opacity and thickness = attention weight, colour = head. Arcs only go **backwards**, which makes the causal mask visible |
| **Output crown** (top) | Next-token probabilities | A ring of 3D bars, one per vocab character, with height = probability. Moving the temperature or top-k sliders reshapes the bars live |
| **Sample flight** | Generation | The chosen character's bar lights up, a cube flies down to the end of the token row, and the next forward pass starts |
| **Embedding cloud** (side panel, training mode) | The vocabulary's embeddings | All 65 characters as labelled points in 3D (PCA of `wte`). In training mode they drift from random noise into clusters (vowels, consonants, punctuation) |
| **HUD** | Training progress | Live loss curve, step, LR and tokens/sec |

Controls: orbit, zoom and pan the camera; focus on one layer or head (dimming the others); a **step mode** that advances one stage per click, used for the guided tour; play/pause.

#### Frame protocol (server → browser)

```json
{ "type": "trace", "step": 42, "tokens": ["T","o"," ","b"],
  "emb": [[...]], "resid_norm": [[...]],            // per layer × T
  "attn": {"layer": 2, "head": 1, "w": [[...]]},     // T × T, selected only
  "probs": [...], "sampled": "e" }
{ "type": "train", "step": 1250, "loss": {"train": 1.71, "val": 1.80},
  "lr": 2.6e-4, "emb_pca": [[x,y,z], ...] }
```

#### Performance rules

- **Send only what's on screen.** Full attention is `n_layer × n_head × T × T`, which for `base` at T=256 is about 2.4M floats. Send all heads only for the last 32 tokens; otherwise send just the selected layer and head.
- Round values to 3 decimals, or send `Float32Array` binary frames if JSON gets slow. Throttle training snapshots to at most about 5 per second.
- Three.js: use `InstancedMesh` for the voxels, arcs and bars, and update the buffer attributes in place instead of rebuilding the meshes. Aim for 60 fps on the `base` config.
- Compute the PCA on the server (`torch.pca_lowrank`) and keep axis signs consistent between frames so the cloud doesn't flip.

#### Build order (merged into the phases)

| Phase | 3D work | Est. hrs |
|---|---|---|
| 0 | Server skeleton (static files, `/ws` echo) plus an empty scene with camera controls and the "map" labels | 1 |
| 1 | Token row from real tokenizer output | 0.5 |
| 2 | Embedding columns; attention arcs for one layer and head (**MVP core**) | 2 |
| 3 | Transformer tower slabs with residual-norm brightness, all layers and heads | 1.5 |
| 4 | Output crown with real probabilities (**MVP core**) | 1 |
| 5 | `--viz` training hook, HUD loss curve, live embedding cloud | 1.5 |
| 7 | Live temperature and top-k sliders; sample-flight animation (**MVP core**) | 1 |
| 8 | Guided step-mode tour, polish, and a `make viz` / `python -m mellow.server` one-liner in the README | 0.5 |
| | **Total** | **≈9** |

**MVP (about 5 hrs):** Phase 0 server, token row, embedding columns, attention arcs for one layer and head, output crown, and sliders, in inference mode only.

#### Tests and gate

- [ ] `tests/test_trace.py`: `trace()` returns the expected keys and shapes, and the attention rows sum to 1
- [ ] `tests/test_server.py`: a WebSocket round trip returns a valid frame for a short prompt (FastAPI `TestClient`)
- [ ] The values drawn in the scene match `trace()` output for the same prompt (spot-check one attention weight and one probability)
- [ ] Runs at ≥ 30 fps on the `base` config in Chrome or Safari on the MacBook
- [ ] The server only listens on `127.0.0.1`

---

## 9. Acceptance criteria (definition of done)

- [ ] Tokenizer implemented and tested
- [ ] Token and positional embeddings implemented
- [ ] Self-attention implemented from scratch
- [ ] Causal masking verified by test
- [ ] Multi-head attention implemented
- [ ] Transformer block implemented
- [ ] Decoder-only GPT architecture completed
- [ ] Model trained from random initialization
- [ ] Training and validation loss plotted
- [ ] Text generation working
- [ ] Temperature and top-k sampling tested
- [ ] Architecture and math documented
- [ ] Every stage has a captioned visual built from real tensors (section 8.5)
- [ ] The realtime 3D visualiser runs on localhost and follows one prompt through every stage of the model (section 8.6)

---

## 10. Prompting guide for coding agents

Template for each component task:

```
Context: mellow project. Read plan.md. We are on Week <N>, component <X>.
Task: Implement <X> in mellow/<file>.py.
Constraints: plain PyTorch; do not use nn.Transformer / nn.MultiheadAttention;
             follow shapes (B, T, C); add docstrings with tensor shapes.
Tests: add tests/test_<file>.py covering <shape / behaviour / reference check>.
Explain: after the code, explain the math in <10 lines and list any assumptions.
```

Template for a review task (second agent):

```
Review mellow/<file>.py against plan.md section <N>.
Check: mathematical correctness, tensor shapes, masking/causality,
numerical stability, off-by-one errors in targets, and test coverage.
Report issues only; do not rewrite the file.
```

---

## 11. Risks and mitigations

| Risk | Mitigation |
|---|---|
| Agent writes code you don't understand | Rule 1, plus restating the math in `docs/` before moving on |
| Silent future-token leakage | Explicit causality test (Week 2) |
| Loss doesn't decrease | Check initial loss, overfit one batch, check LR and gradient norms |
| MPS op unsupported or numerically odd | Set `PYTORCH_ENABLE_MPS_FALLBACK=1`; compare against CPU on `debug` |
| Scope creep (BPE, RLHF, big models) | Stretch goals only after all acceptance criteria pass |

---

## 12. Stretch goals (after DoD)

- BPE tokenizer (own implementation, compared with `tiktoken`)
- Train on TinyStories
- KV cache and `torch.compile`
- Top-p (nucleus) sampling
- Attention-map visualization
- Rotary positional embeddings (RoPE) vs. learned positions
