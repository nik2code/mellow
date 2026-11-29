# mellow — guidance for coding agents

A miniature decoder-only GPT written from scratch in PyTorch, with a real-time 3D visualiser.

- **What to build and in what order:** [plan.md](plan.md). Section 8 has the phases and their gates.
- **How to build it:** [CONTRIBUTING.md](CONTRIBUTING.md). These standards are binding.

## Non-negotiables

0. **Never commit.** No `git add`, `git commit`, `git push`, `git merge`, `git tag`, `git reset` or `git rebase`. The user commits. When the work is ready, show `git status` and **propose** a Conventional Commit message for the user to use.
1. Work on **one component per task**, on a feature branch off `develop` (`feat/p<phase>-<name>`).
2. No `nn.Transformer`, `nn.MultiheadAttention`, `nn.LayerNorm` or `F.scaled_dot_product_attention` in `mellow/`. They're allowed only as references in tests.
3. Every tensor function documents its shapes using `B, T, C, nh, hs, V`.
4. Library code never hard-codes a device; only `mellow.utils.get_device()` chooses one.
5. Tests ship with the code: shape, behaviour, reference and gradient. `make check` must pass before you hand the work back.
6. Proposed commit messages follow Conventional Commits, and include a `Co-Authored-By` trailer when an agent wrote the code.
7. After the code, explain the maths in fewer than 10 lines, and list any assumptions you made.

## Commands

```bash
make check      # lint + fast tests (run before handing work back)
make fmt        # format + autofix lint
make test       # fast tests
make test-all   # including slow + MPS tests
uv add <pkg>    # add a dependency (never pip install)
uv run python scripts/check_gate.py --phase N   # automated gate checks (--all for an overview)
make roadmap    # refresh the README roadmap; run after every step
```

If `import mellow` fails with `ModuleNotFoundError`, macOS has hidden the `.venv` files. Run `chflags -R nohidden .venv`.

## Skills

Use the project skills in `.claude/skills/`:

| Skill | Use when |
|---|---|
| `next` | **Default entry point.** Do the next single step of the plan, then stop |
| `explain-concept` | Before implementing a new concept: explain the maths and draft the doc page |
| `implement-component` | Building one component from plan.md |
| `review-component` | Independent review of a critical component (report only) |
| `add-visual` | Making a stage's Core visual or a 3D scene layer |
| `phase-gate` | Checking whether a phase's gate passes |
| `run-experiment` | Starting a training run or experiment |
| `debug-training` | Loss wrong, NaNs, a failed overfit, or a failed gate |
