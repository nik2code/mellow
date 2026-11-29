---
name: implement-component
description: Implement one mellow component from plan.md (e.g. tokenizer, causal mask, LayerNorm, training loop) end to end — branch, tests, code, docs, visual, proposed commit message — following CONTRIBUTING.md. Use whenever asked to build, add or implement a piece of the GPT.
---

# Implement a component

Build **one** component. If the request covers more than one, list them, do the first, and stop.

## 0. Orient

1. Read the component's step and gate in `plan.md` §8 (the phase section), and the rules in `CONTRIBUTING.md` §2–3.
2. Confirm the components it depends on are done: their checkboxes are ticked and their tests pass. If not, stop and say which.
3. `git switch develop && git pull` (skip the pull if there's no network), then `git switch -c feat/p<phase>-<component>`.

## 1. Pin down the contract before writing any code

Write down, and show the user:
- the public API: signatures with type hints
- input and output shapes (`B, T, C, nh, hs, V`)
- the maths in one or two equations
- the acceptance checks from the plan's gate

If the concept is new to the user, run the `explain-concept` skill first.

## 2. Write the tests first

Create or extend `tests/test_<module>.py` with the rows of CONTRIBUTING §3 that apply:
- **Shape**: every output shape
- **Behaviour**: the property the component exists for (causality, round trip, shift-by-one, …)
- **Reference**: compare with PyTorch's own version, if one exists, using explicit `atol`/`rtol`
- **Gradient**: every parameter gets a `.grad`
- **Edge cases**: `T=1`, `T=block_size`, `B=1`

Use the `debug` config and the `seed` and `device` fixtures from `tests/conftest.py`. Run `uv run pytest tests/test_<module>.py` and confirm the new tests **fail** for the right reason.

## 3. Implement

- Follow CONTRIBUTING §2 exactly: shape docstrings, no forbidden modules, no hard-coded device, no magic numbers, no side effects.
- Use pure functions for the maths and thin `nn.Module` wrappers around them.
- Implement the smallest thing that passes the tests.

## 4. Verify

```bash
make check                                 # lint + fast tests
MELLOW_DEVICE=cpu uv run pytest tests/test_<module>.py
uv run pytest -m mps tests/test_<module>.py  # MPS
```

Then **inspect real outputs**: print shapes and a few values on a tiny input, and make sure they match what you expect. Don't stop at "the tests pass".

## 5. Docs and visual

- Update `docs/0N-*.md` using the five-part structure in CONTRIBUTING §5.
- If you added a script, `make` target or command, add it to the README **Scripts** section under the right category (`tests/test_readme.py` fails otherwise). Move commands out of "Coming in later phases" once they exist.
- Make the component's Core visual from plan.md §8.5 with the `add-visual` skill. If it belongs in a later step, note that in the PR.

## 6. Finish

1. Tick the component's checkbox in `plan.md`, then run `make roadmap` to refresh the README roadmap.
2. **Don't commit or stage anything.** Show `git status --short`, and propose a Conventional Commit message ending with the attribution trailer, e.g. `feat(attention): add causal mask`. The user commits.
3. Report to the user:
   - what was built, as links to the files
   - test results (number passed; CPU and MPS)
   - the maths in fewer than 10 lines, plus any assumptions
   - whether this is a **critical component** (attention, masking, loss, training loop or sampling). If it is, say it needs `review-component` before it's merged.
   - the next component in the plan

Don't push or open a PR unless the user asks.
