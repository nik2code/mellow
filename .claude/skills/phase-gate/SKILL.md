---
name: phase-gate
description: Check whether a mellow phase's gate (plan.md §8) passes — run every check, report pass/fail per item, and tick only verified boxes. Use when asked "is phase N done?", "check the gate", "can we move on?", or at the end of a phase.
---

# Check a phase gate

A gate is binary. Tick a box only after verifying it in this session.

## Steps

1. **Find the phase.** Use the phase the user named; otherwise use the lowest-numbered phase in `plan.md` §8 that still has unticked gate boxes.
2. **Collect the checks.** These are:
   - that phase's **Gate** list
   - the Core visuals for that phase in §8.5, plus the §8.5 "Gate addition" items
   - the phase's 3D build-order row in §8.6, if the user is building the visualiser
   - the general checks: `make check` passes, the working tree is clean, and the work is committed (by the user; if it isn't, report it as ❌ and ask them to commit)
3. **Run the automated checks first:** `uv run python scripts/check_gate.py --phase N` (PASS, FAIL, PENDING or HUMAN for each check). Then **verify the remaining checks by running them**: tests on CPU (`MELLOW_DEVICE=cpu`) and MPS, scripts, loss values, and the files that should exist. For items that need a human (e.g. "you can explain…" or "explain it to a friend"), mark them **needs human** and ask the user directly. Don't tick them yourself.
4. **Report** a table:

   | Check | Status | Evidence |
   |---|---|---|
   | Causality test passes | ✅ | `tests/test_attention.py::test_mask_blocks_future_tokens` passed |
   | Review findings resolved | ❌ | No review yet; run `review-component` |
   | Can derive softmax(QKᵀ/√d)V | 🙋 needs human | — |

5. **Update plan.md:** tick only the ✅ boxes, then run `make roadmap` so README.md shows the new status. Don't commit; propose `docs(plan): phase N gate progress` for the user to commit.
6. **Verdict:**
   - **Pass:** suggest merging `develop` into `main` and tagging it (`v0.<N>`), but don't do it without asking. Then name the first step of the next phase.
   - **Fail:** list the blockers in order. For a technical failure, point to the `debug-training` skill or the plan's §8.4 table.
