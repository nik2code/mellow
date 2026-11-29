# mellow — guidance for coding agents

A miniature decoder-only GPT written from scratch in PyTorch, with a real-time 3D visualiser.

- **What to build and in what order:** [plan.md](plan.md). Section 8 has the phases and their gates.
- **How to build it:** [CONTRIBUTING.md](CONTRIBUTING.md). These standards are binding.

## Non-negotiables

1. Work on **one component per task**, on a feature branch off `develop` (`feat/p<phase>-<name>`).
2. No `nn.Transformer`, `nn.MultiheadAttention`, `nn.LayerNorm` or `F.scaled_dot_product_attention` in `mellow/`. They're allowed only as references in tests.
3. Every tensor function documents its shapes using `B, T, C, nh, hs, V`.
4. Library code never hard-codes a device; only `mellow.utils.get_device()` chooses one.
5. Tests ship with the code: shape, behaviour, reference and gradient. `make check` must pass before you commit.
6. Use Conventional Commits, with `Co-Authored-By` attribution when an agent wrote the code.
7. After the code, explain the maths in fewer than 10 lines, and list any assumptions you made.

## Commands

```bash
make check      # lint + fast tests (run before every commit)
make fmt        # format + autofix lint
make test       # fast tests
make test-all   # including slow + MPS tests
uv add <pkg>    # add a dependency (never pip install)
```

If `import mellow` fails with `ModuleNotFoundError`, macOS has hidden the `.venv` files. Run `chflags -R nohidden .venv`.

## Skills

Use the project skills in `.claude/skills/`:

| Skill | Use when |
|---|---|
| `explain-concept` | Before implementing a new concept: explain the maths and draft the doc page |
| `implement-component` | Building one component from plan.md |
| `review-component` | Independent review of a critical component (report only) |
| `add-visual` | Making a stage's Core visual or a 3D scene layer |
| `phase-gate` | Checking whether a phase's gate passes |
| `run-experiment` | Starting a training run or experiment |
| `debug-training` | Loss wrong, NaNs, a failed overfit, or a failed gate |
