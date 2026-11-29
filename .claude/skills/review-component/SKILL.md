---
name: review-component
description: Independent, report-only review of a mellow component or branch against plan.md and CONTRIBUTING.md — maths, shapes, causality, target alignment, numerics, tests. Required for critical components (attention, masking, loss, training loop, sampling). Use when asked to review, audit or double-check GPT code.
---

# Review a component

You are the **independent reviewer**. Report issues and **don't edit the code under review**. You may write throwaway scripts in the scratchpad to check claims.

## 1. Scope

- Find the diff: `git diff develop...HEAD`, or the files the user names.
- Read the component's section in `plan.md`, CONTRIBUTING.md §2–3 and §6, and the matching `docs/0N-*.md`.

## 2. Check every item, and **verify by running code**, not by reading alone

| Area | What to check | How to verify |
|---|---|---|
| Maths | The equations in the docs match the code | Recompute one small example by hand or in NumPy |
| Shapes | The docstring shapes are what actually comes out | Run it on `B=2, T=5` with the `debug` config |
| Causality | The output at position `t` doesn't depend on tokens after `t` | Perturb `x[:, t+1:]` and check `out[:, :t+1]` with `assert_close` |
| Targets | `y` is `x` shifted by one, the loss uses logits `(B·T, V)` against targets `(B·T)`, and generation uses the **last** position | Inspect a decoded batch |
| Numerics | `-inf` masking happens **before** the softmax; no log of a softmax by hand; no overflow in fp32 | Feed large inputs (×100) and check for NaN/inf |
| Mode | `train()`/`eval()` switch around eval; `no_grad` during eval and generation; dropout off in reference tests | Read the code; compare eval output to itself for determinism |
| Training loop | Order is `zero_grad` → forward → backward → clip → step → schedule; LR correct at warmup and the end | Print the LR at key steps |
| Init | Initial loss ≈ `ln(V)`; the residual projections are scaled | Run one forward pass at init |
| Device | No hard-coded device; works on CPU and MPS | `MELLOW_DEVICE=cpu` vs. the default |
| Standards | Forbidden modules unused in `mellow/`; shape docstrings; no magic numbers; no side effects | `grep -nE "nn\.(Transformer|MultiheadAttention|LayerNorm)\|scaled_dot_product" mellow/` |
| Tests | Shape, behaviour, reference, gradient and edge cases are covered; the tests would catch a real bug | Mentally mutate the code (drop the mask, drop the scale). Would a test fail? |

## 3. Report

For each finding:

```
[severity] file:line — one-line summary
  Failure: concrete input/state → wrong result
  Evidence: what you ran and what it printed
  Suggested fix: one or two lines (don't apply it)
```

Severity is one of:
- **blocker**: a wrong result or causality leak
- **major**: missing test coverage or a numerical risk
- **minor**: a standards or style problem
- **question**: something you're unsure about

End with a verdict: **approve**, **approve with minor issues** or **changes required**. Also list the checks you ran that passed, so the author knows what was covered.
