# mellow

[![CI](https://github.com/nik2code/mellow/actions/workflows/ci.yml/badge.svg?branch=develop)](https://github.com/nik2code/mellow/actions/workflows/ci.yml)

A miniature GPT built from scratch in PyTorch, from raw math to working text generation, with a real-time 3D visualiser that shows every stage of the model as it runs.

**mellow** is a small decoder-only GPT written by hand and trained from random weights on Tiny Shakespeare. It doesn't use `nn.Transformer`, `nn.MultiheadAttention` or any pretrained weights. Each component (tokenizer, embeddings, causal self-attention, transformer blocks, training loop and sampling) is built step by step, tested, and explained in plain language with the maths alongside.

> 🚧 **Work in progress.** The roadmap below shows exactly what works today.

## Quickstart

Requires macOS on Apple Silicon (training uses the `mps` device; it falls back to CPU elsewhere) and [uv](https://docs.astral.sh/uv/).

```bash
git clone https://github.com/nik2code/mellow.git && cd mellow
uv sync                                   # Python 3.12 + dependencies
uv run python -m scripts.prepare_data     # download Tiny Shakespeare -> data/processed/
make check                                # lint + tests
```

Training (Phase 5), text generation (Phase 7) and the 3D visualiser (§8.6 of the plan) will be added here as they land.

## Project docs

| File | What it covers |
|---|---|
| [plan.md](plan.md) | What gets built and in what order: phases, gates, visualisation track |
| [CONTRIBUTING.md](CONTRIBUTING.md) | How it gets built: branching, commits, code and testing standards |
| [CLAUDE.md](CLAUDE.md) | Rules and skills for AI coding agents |
| [docs/](docs/) | Per-stage explanations: intuition, maths, code map, visual |

## Scripts

Run everything from the repo root. `make help` lists every `make` target. Each Python script also takes `--help`.

### Setup

| Command | What it does |
|---|---|
| `make install` (= `uv sync`) | Create `.venv` with Python 3.12 and the locked dependencies from `uv.lock` |
| `uv add <pkg>` / `uv add --dev <pkg>` | Add a dependency. Never use `pip install` |

### Data

| Command | What it does |
|---|---|
| `make data` (= `uv run python -m scripts.prepare_data`) | Download Tiny Shakespeare to `data/raw/`, encode it, split 90/10, write `train.bin`, `val.bin` and `meta.json` to `data/processed/`. Skips the download if the file is cached |
| `… prepare_data --val-fraction 0.2` | Use a different validation share |
| `… prepare_data --url <url> --raw <file> --out-dir <dir>` | Prepare a different text corpus or write elsewhere |

Script: [scripts/prepare_data.py](scripts/prepare_data.py)

### Quality checks

| Command | What it does |
|---|---|
| `make check` | Lint + fast tests. **Run before every commit**; CI runs the same |
| `make fmt` | Auto-format and auto-fix lint issues (ruff) |
| `make lint` | Check lint and formatting without changing files |
| `make test` | Fast tests (skips tests marked `slow`) |
| `make test-all` | Every test, including `slow` and MPS-only ones |
| `uv run pytest tests/test_data.py` | One test file; add `-k <name>` for one test |
| `MELLOW_DEVICE=cpu uv run pytest` | Force CPU, to cross-check MPS results |

### Visualisation

| Command | What it does |
|---|---|
| `make figures` (= `uv run python -m scripts.make_figures`) | Regenerate every docs figure in `docs/figures/` from real data |
| `… make_figures --stage 1` | Only one stage's figures (stage 1: tokenization) |

Script: [scripts/make_figures.py](scripts/make_figures.py) · plotting functions: [mellow/viz/](mellow/viz/) · to view one, open `docs/0N-*.md` in VS Code and press **Cmd+Shift+V**

### Progress tracking

| Command | What it does |
|---|---|
| `uv run python scripts/check_gate.py --all` | One-line status for every phase |
| `make gate PHASE=1` (= `check_gate.py --phase 1`) | Every gate check for one phase: ✅ pass, ❌ fail, ⏳ pending, 🙋 needs a human |
| `make roadmap` | Rebuild the **Roadmap** section below from `plan.md` and the live checks |
| `uv run python scripts/update_roadmap.py --check` | Exit 1 if the README roadmap is out of date |

Scripts: [scripts/check_gate.py](scripts/check_gate.py), [scripts/update_roadmap.py](scripts/update_roadmap.py)

### AI agent workflow (Claude Code slash commands)

| Command | What it does |
|---|---|
| `/next` | Do the next single step of the plan, then stop for you to review and commit |
| `/explain-concept <topic>` | Explain a concept before building it: intuition, maths, a worked example, check questions |
| `/implement-component <name>` | Build one component: tests first, then code and docs |
| `/review-component <file>` | Independent, report-only review (required for critical components) |
| `/add-visual <stage>` | Add a docs figure or a 3D scene layer from real tensors |
| `/phase-gate <N>` | Verify a phase's gate and tick only what passed |
| `/run-experiment <desc>` | Start, monitor and record a training run |
| `/debug-training <symptom>` | Work through loss, NaN or test failures systematically |

Definitions: [.claude/skills/](.claude/skills/). Agents never commit; they propose a message for you.

### Coming in later phases

| Command | Phase |
|---|---|
| `uv run python -m mellow.train --config {debug,small,base}` | 5: training loop, checkpoints, resume |
| `uv run python scripts/plot_loss.py runs/<run>` | 5: loss curves |
| `uv run python scripts/chat.py --ckpt checkpoints/base_best.pt --prompt "ROMEO:"` | 7: text generation |
| `uv run python -m mellow.server` → http://127.0.0.1:8000 | 8.6: real-time 3D visualiser |

### Environment variables and troubleshooting

| Variable / fix | Effect |
|---|---|
| `MELLOW_DEVICE=cpu` (or `mps`) | Override automatic device selection |
| `PYTORCH_ENABLE_MPS_FALLBACK=1` | Let unsupported MPS ops fall back to CPU |
| `ModuleNotFoundError: No module named 'mellow'` | macOS hid the `.venv` files; run `chflags -R nohidden .venv` |

## Roadmap

The roadmap is generated from [plan.md](plan.md) and the automated gate checks in [scripts/check_gate.py](scripts/check_gate.py). Refresh it with `make roadmap`.

<!-- ROADMAP:START (generated by scripts/update_roadmap.py; do not edit by hand) -->

**Progress:** 1/9 phases done · 1/14 acceptance criteria met · **current: Phase 1 — Tokenizer and data pipeline**

| Phase | | Status | Progress | Est. |
|---|---|---|---|---|
| 0 | Environment and scaffolding | ✅ Done | 3/3 checks · 3/3 gate | 2 h |
| 1 | **Tokenizer and data pipeline** | 🚧 In progress | 6/6 checks · 0/4 gate | 4 h |
| 2 | Attention core <sub>critical path, review gate</sub> | ⏳ Not started | 0/3 checks · 0/5 gate | 6 h |
| 3 | Transformer block | ⏳ Not started | 0/2 checks · 0/3 gate | 4 h |
| 4 | GPT assembly and sanity checks | ⏳ Not started | 0/2 checks · 0/4 gate | 4 h |
| 5 | Training infrastructure <sub>critical path, review gate</sub> | ⏳ Not started | 0/2 checks · 0/4 gate | 5 h |
| 6 | Training runs and experiments | ⏳ Not started | 0/2 checks · 0/3 gate | 6 h |
| 7 | Generation and interface | ⏳ Not started | 0/3 checks · 0/3 gate | 4 h |
| 8 | Documentation, polish, DoD audit | ⏳ Not started | 3/8 checks · 0/2 gate | 4 h |
| 9 | Stretch goals | 💤 Optional | after v1.0 | — |

### Current phase: 1 — Tokenizer and data pipeline

**Goal:** Tiny Shakespeare is encoded on disk, and `get_batch` returns correctly shifted `(x, y)` pairs.

| Check | Status | Detail |
|---|---|---|
| tests pass: tests/test_tokenizer.py | ✅ pass | 13 passed |
| tests pass: tests/test_data.py | ✅ pass | 12 passed |
| exists: scripts/prepare_data.py | ✅ pass |  |
| exists: data/processed/train.bin, data/processed/val.bin | ✅ pass |  |
| vocab_size == 65 | ✅ pass | vocab_size=65 |
| doc complete: docs/01-tokenization.md | ✅ pass |  |
| Decoded random batch reads as Shakespeare | 🙋 human |  |
| ruff lint clean | ✅ pass | All checks passed! |

### All phases

<details><summary><b>Phase 0 — Environment and scaffolding</b> · ✅ Done</summary>

**Goal:** an empty but runnable project where `pytest` passes and the device helper picks `mps`.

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

</details>

<details><summary><b>Phase 1 — Tokenizer and data pipeline</b> · 🚧 In progress</summary>

**Goal:** Tiny Shakespeare is encoded on disk, and `get_batch` returns correctly shifted `(x, y)` pairs.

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

</details>

<details><summary><b>Phase 2 — Attention core</b> · ⏳ Not started</summary>

**Goal:** correct, causal, multi-head self-attention written by hand.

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

</details>

<details><summary><b>Phase 3 — Transformer block</b> · ⏳ Not started</summary>

**Goal:** a pre-norm `Block` that preserves shape and passes gradients.

1. Hand-written `LayerNorm` (learnable γ, β, `eps=1e-5`), cross-checked against `nn.LayerNorm` to within `1e-6`.
2. `MLP`: `Linear(C, 4C) → GELU → Linear(4C, C) → Dropout`, with a shape test.
3. `Block`: `x = x + attn(ln1(x)); x = x + mlp(ln2(x))`.
4. Tests: shape is preserved, the block is still causal (rerun the perturbation test on the block), and gradients reach every parameter (no `None` grads after `.backward()`).
5. Write `docs/04-transformer-block.md`, covering why pre-norm and why residual connections.

**Gate**

- [ ] Layer tests pass on CPU and MPS
- [ ] A stack of `n_layer` blocks on the `debug` config is still causal
- [ ] Commit: `feat: transformer block`

</details>

<details><summary><b>Phase 4 — GPT assembly and sanity checks</b> · ⏳ Not started</summary>

**Goal:** a complete model that starts at the right loss and can memorize one batch.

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

</details>

<details><summary><b>Phase 5 — Training infrastructure</b> · ⏳ Not started</summary>

**Goal:** a training loop you can resume from a checkpoint, with logging.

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

</details>

<details><summary><b>Phase 6 — Training runs and experiments</b> · ⏳ Not started</summary>

**Goal:** a trained `base` model with val loss ≤ 1.5, and an understanding of how it behaves.

1. **`small` run:** this measures throughput on MPS and confirms the curves look healthy. Use the tokens/sec figure to estimate how long `base` will take.
2. **`base` run:** 5,000 steps with the section 6 hyperparameters. Run it in the background with checkpoints every eval.
3. Watch for problems: gradient-norm spikes, NaNs, or a val loss that diverges from train loss. If MPS misbehaves, reproduce on CPU with the `debug` config.
4. Experiments (one variable at a time; log each as its own run):
5. Write up the train/val analysis in `docs/05-training.md`, with the plots.

**Gate**

- [ ] `base` val loss ≤ 1.5 (or a documented explanation of the gap and what was tried)
- [ ] Loss plots are saved under `runs/` and referenced in the docs
- [ ] The best checkpoint is saved as `checkpoints/base_best.pt`

</details>

<details><summary><b>Phase 7 — Generation and interface</b> · ⏳ Not started</summary>

**Goal:** sampled Shakespeare-like text through a CLI.

1. `generate(idx, max_new_tokens, temperature=1.0, top_k=None)`: crop the context to `block_size`, take the last-position logits, divide by temperature, apply the top-k filter, softmax, then `multinomial`.
2. Tests: as temperature approaches 0 the output equals greedy (argmax); top-k never samples outside the top k; the output length is `T + max_new_tokens`; a fixed seed gives deterministic output.
3. `scripts/chat.py`: load a checkpoint and the tokenizer; flags for prompt, length, temperature and top-k.
4. A sample grid: temperatures 0.5 / 0.8 / 1.0 / 1.5 × top-k None / 10 / 40, saved to `runs/samples.md`.
5. Write `docs/06-generation.md`.

**Gate**

- [ ] Generation tests pass
- [ ] `python scripts/chat.py --ckpt checkpoints/base_best.pt --prompt "ROMEO:"` produces plausible text
- [ ] Commit: `feat: generation + CLI`

</details>

<details><summary><b>Phase 8 — Documentation, polish, DoD audit</b> · ⏳ Not started</summary>

1. README quickstart: install → prepare data → train → generate. Test it in a fresh clone.
2. Architecture diagram plus a one-page math summary in `docs/`.
3. Read `docs/01`–`06` through and fill in gaps; each one should be understandable on its own.
4. Tick off every item in section 9 (acceptance criteria) and link each to its test or artifact.
5. Final full test run on CPU and MPS; tag `v1.0`.

**Gate**

- [ ] Every acceptance criterion is ticked
- [ ] The README quickstart works from a clean checkout

</details>

<details><summary><b>Phase 9 — Stretch goals</b> · 💤 Optional</summary>

</details>

### Definition of done

- [x] Tokenizer implemented and tested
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

<!-- ROADMAP:END -->

## License

Not yet chosen.
