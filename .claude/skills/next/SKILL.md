---
name: next
description: Advance the mellow project by exactly ONE step — find where we are in plan.md §8, do the next step (explain, implement, visual or gate check) via the matching skill, then stop for the user to review and commit. Use when the user types /next, or says "what's next", "continue", "next step", "carry on with the plan".
---

# Next step

Do **one** step, then stop. Never chain steps, never commit (CLAUDE.md rule 0).

## 1. Preflight (stop if any of these fail)

1. `git status --short`. If there are **uncommitted changes**, don't start new work. List the changes, propose a Conventional Commit message for them, and ask the user to commit. Then stop.
2. `git branch --show-current`:
   - on `main`: stop, and ask the user to switch to `develop`.
   - on a branch whose work is already merged (`git branch -r --merged origin/develop` lists it), or on `develop` itself: plan to create a fresh branch for the step (`feat/p<phase>-<component>`, or `docs/…`/`chore/…`) from `origin/develop`. `git switch --no-track -c <name> origin/develop` is allowed (`--no-track` so a push never lands on `develop`); merging and pulling are not.
3. Run `make check` and confirm it passes. If it fails, the next step is fixing that: use `debug-training` or fix the lint.

## 2. Find the position

1. Run `uv run python scripts/check_gate.py --all` for the overview.
2. The **current phase** is the lowest phase in plan.md §8 whose **Gate** has unticked boxes.
3. Run `uv run python scripts/check_gate.py --phase <N>`.
4. The **next step** is the first numbered step in that phase's **Steps** list that isn't done yet. Judge by the code and tests that exist, not only by the checkboxes. Steps the plan marks as deferred count as not done.

## 3. Announce, then do exactly one thing

Tell the user, in about 3 lines: **"Phase N, step M: <step>"**, why it's next, and which skill you're running.

| The step is… | Do |
|---|---|
| a concept the user hasn't learned yet (check whether its `docs/0N` page has an Intuition section, and ask if unsure) | Run `explain-concept`. Stop after the check-your-understanding questions. |
| code for a component | Run `implement-component` for that one component |
| a Core visual or 3D layer | Run `add-visual` |
| a training run | Run `run-experiment` |
| every step is done but the gate isn't ticked | Run `phase-gate N` |
| something is failing | Run `debug-training` |

## 4. Stop and hand back

First run `make roadmap` (it refreshes the README roadmap; include README.md in the files to commit). Then end with:
- what was done, with file links
- `make check` result
- `git status --short`, plus a **proposed commit message**
- for a critical component (attention, masking, loss, training loop, sampling): "run `/review-component` before merging"
- **"Next up: Phase N, step M+1: <step>. Commit, then type `/next`."**
