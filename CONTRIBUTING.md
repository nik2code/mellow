# Engineering guidelines

The engineering standards for **mellow**. They apply to anyone writing code here, whether a person or an AI agent.
[plan.md](plan.md) says *what* to build; this file says *how* to build it.

If a rule here conflicts with a direct instruction for a specific task, follow the instruction, then update this file in the same PR so the two agree again.

---

## 1. Workflow

### Branches

| Branch | Purpose | Who writes to it |
|---|---|---|
| `main` | Stable releases only. Every commit is tagged (`v0.1`, `v1.0`). | Merges from `develop` at the end of a phase |
| `develop` | Integration. It must always pass `make check`. | Merged PRs only |
| `<type>/<short-name>` | One component or fix, e.g. `feat/p2-causal-mask` | You or an agent |

- Branch off `develop`, open a PR back into `develop`, then **squash-merge**.
- One component per branch. If a branch touches more than one component in `plan.md`, split it.
- Delete the branch after it's merged.

### Commits — [Conventional Commits](https://www.conventionalcommits.org/)

```
<type>(<scope>): <imperative summary, ≤ 72 chars>

<why, not what — wrap at 72>
```

- Types: `feat`, `fix`, `test`, `docs`, `refactor`, `perf`, `chore`, `exp` (an experiment run or result).
- Scopes: `tokenizer`, `data`, `attention`, `layers`, `model`, `train`, `generate`, `trace`, `server`, `web`, `viz`, `docs`.
- Example: `feat(attention): add causal mask via registered tril buffer`.
- Every commit on `develop` passes the tests. Don't commit "WIP".
- **The human commits.** AI agents never stage, commit, push, merge or tag. They finish with `make check` passing, show `git status`, and propose a commit message.

### Pull requests

- Use the template in [.github/pull_request_template.md](.github/pull_request_template.md) and fill in every section.
- Keep PRs small, ideally under about 300 changed lines, not counting lockfiles and generated figures.
- CI must be green before merging.
- **Critical components** need an independent review before merge (see §6): attention, masking, loss, the training loop and sampling.

---

## 2. Code standards

### Style and tooling

- Python 3.12, formatted and linted with **ruff** (configured in `pyproject.toml`). Run `make fmt` before committing.
- Line length 100. Use type hints on every public function. Use `from __future__ import annotations` in each module.
- Manage dependencies **only** with `uv add` / `uv add --dev`, and commit `uv.lock`. Never `pip install` into `.venv`.

### Tensor code

1. **Document shapes.** Every function that takes or returns tensors states their shapes in the docstring, using the letters below. Inline shape comments are encouraged on reshapes.

   | Symbol | Meaning |
   |---|---|
   | `B` | batch size |
   | `T` | sequence length (≤ `block_size`) |
   | `C` | embedding size (`n_embd`) |
   | `nh` | number of heads |
   | `hs` | head size (`C // nh`) |
   | `V` | vocabulary size |

   ```python
   def forward(self, x: Tensor) -> Tensor:
       """Causal self-attention.

       Args:
           x: (B, T, C) input activations.
       Returns:
           (B, T, C) attended activations.
       """
       q = q.view(B, T, nh, hs).transpose(1, 2)  # (B, nh, T, hs)
   ```

2. **Write the core pieces by hand.** No `nn.Transformer`, `nn.MultiheadAttention`, `nn.LayerNorm` or `F.scaled_dot_product_attention` in `mellow/`. They're allowed **in tests only**, as reference implementations.
3. **Don't hard-code the device.** Never write `"mps"` or `.cuda()` in library code. Take a `device` argument, or follow the input tensor's device. Only `utils.get_device()` picks one.
4. **No magic numbers.** Hyperparameters live in `config.py` dataclasses. Mathematical constants (e.g. `1/sqrt(hs)`) are derived in the code, never typed in as literals.
5. **Use buffers for non-learned state.** The causal mask goes in `register_buffer(..., persistent=False)`, so it moves with `.to(device)`.
6. **Numerics:** train in `float32`. Mask with `masked_fill(mask == 0, float("-inf"))` **before** the softmax. Never take the log of a softmax by hand; use `F.cross_entropy` on the logits.
7. **Keep side effects out.** Modules in `mellow/` don't print, plot, read files or parse CLI arguments. That belongs in `scripts/` or `train.py`'s `main()`.
8. **Keep visualisation separate from the model.** Intermediate values are captured with forward hooks in `trace.py`. Model code never imports `viz`, `server` or `matplotlib`.

### Structure

- One concept per module, as laid out in `plan.md` §4. `nn.Module`s are small and composable.
- Prefer pure functions for maths (`attention_weights(q, k, mask)`), with thin `nn.Module` wrappers around them. That makes them easy to test and visualise.
- Public API: anything without a leading underscore. Keep it small.

---

## 3. Testing

`make test` runs the full fast suite. It must finish in **under 60 seconds** on the MacBook.

### What every component needs

| Kind | Purpose | Example |
|---|---|---|
| **Shape** | Inputs and outputs have the documented shapes | `(B, T) → (B, T, C)` |
| **Behaviour** | The property the component exists for | Changing token `t+1` leaves output `≤ t` unchanged |
| **Reference** | Agrees with PyTorch's own version, where one exists | Matches `F.scaled_dot_product_attention` to within `1e-5` |
| **Gradient** | Every parameter gets a gradient | No `p.grad is None` after `.backward()` |
| **Edge cases** | Boundaries | `T = 1`, `T = block_size`, `B = 1` |

### Conventions

- Files are named `tests/test_<module>.py`, and test names say *what* is checked: `test_mask_blocks_future_tokens`.
- Use the `debug` config and tiny tensors. Seed with the `seed` fixture. Never download data in a test.
- Use `torch.testing.assert_close` with **explicit** `atol`/`rtol` for floating-point comparisons.
- Mark tests that need MPS with `@pytest.mark.mps`; they are skipped where MPS isn't available, including in CI. Use the `device` fixture to run a test on both CPU and MPS.
- Mark tests over about 2 seconds with `@pytest.mark.slow`. `make test` skips them and `make test-all` runs them.
- A bug fix comes with a test that fails without the fix.

---

## 4. Experiments and reproducibility

- Every training run writes to `runs/<YYYYMMDD-HHMM>-<config>-<tag>/`:
  - `config.json`: the full model and training config, the seed, the git SHA and whether the tree had uncommitted changes
  - `log.csv`: step, train_loss, val_loss, lr, grad_norm, tokens_per_sec
  - `samples.txt`: generated samples at each eval
- Never overwrite a run directory. Change **one variable per experiment**.
- Each checkpoint stores `model`, `optimizer`, `step`, `config`, `best_val_loss` and `git_sha`.
- Record results that matter in `docs/05-training.md`, using a commit of type `exp`.
- Run `scripts/` only with `uv run python -m scripts.<name>` or `uv run python scripts/<name>.py`.

---

## 5. Documentation

- Each component updates its `docs/0N-*.md` page **in the same PR**, using this structure:
  1. **Intuition:** plain language, with no undefined jargon
  2. **Math:** the equations, with shapes
  3. **Code map:** which functions implement which equation
  4. **Visual:** a figure from `docs/figures/` with a 2–3 sentence caption (plan.md §8.5)
  5. **Gotchas:** what went wrong or what was surprising
- Docstrings explain *why*. The code shows *what*.
- Update the README whenever a user-facing command changes. Every `scripts/*.py` and every `make` target must be listed in the README **Scripts** section, under its category. `tests/test_readme.py` enforces this in CI.
- The README **Roadmap** section is generated. Run `make roadmap` after each step and never edit it by hand; it's rebuilt from `plan.md` and `scripts/check_gate.py`.

---

## 6. Review

### Who reviews

- **Every PR:** self-review the diff, and confirm CI is green.
- **Critical components** (attention, masking, loss, training loop, sampling): an independent review using the `review-component` skill, or Codex with the template in plan.md §10. Reviewers report findings and don't rewrite the code.
- Each finding gets an explicit response: fixed, or accepted with a reason.

### Review checklist

- [ ] Maths matches the doc page; shapes match the docstrings
- [ ] Causality holds (no access to future tokens)
- [ ] Targets aligned (`y = x` shifted by one; no off-by-one in loss or generation)
- [ ] Numerically stable (`-inf` masking before softmax, `cross_entropy` on logits)
- [ ] `train()` / `eval()` and `no_grad()` used correctly
- [ ] Device-agnostic; no hard-coded devices or magic numbers
- [ ] Tests cover shape, behaviour, reference and gradient
- [ ] Docs and visual updated

---

## 7. Definition of done (per component)

A component is done when **all** of these hold:

1. The code follows §2, and `make check` (lint + tests) passes.
2. Its tests cover the rows of the §3 table that apply.
3. It passes on CPU and on MPS.
4. Critical components have been independently reviewed and every finding resolved.
5. The doc page and Core visual are updated (plan.md §8.5).
6. You can explain it in plain words and in maths (plan.md ground rule 1).
7. Its checkbox in `plan.md` is ticked in the same PR.

---

## 8. Security and hygiene

- Never commit secrets, `.env` files, datasets, checkpoints or `runs/`; `.gitignore` covers them.
- The visualiser server binds to `127.0.0.1` only.
- Load checkpoints with `torch.load(..., weights_only=True)`.
- Pin dependencies through `uv.lock`, and review dependency changes in the PR.
