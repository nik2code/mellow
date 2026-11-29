---
name: debug-training
description: Systematically debug a mellow model or training problem — initial loss far from ln(V), cannot overfit one batch, NaN/inf, loss not decreasing, causality or reference test failing, MPS vs CPU mismatch, val loss diverging. Use when a gate fails or training misbehaves.
---

# Debug the model or training

Work from the smallest reproduction upward. Change **one thing at a time**, and write down each hypothesis and its result.

## 1. Reproduce it small

- Use the `debug` config with `B=1–2`, `T=4–8`, a fixed seed and dropout set to 0.
- Run it on **CPU** first (`MELLOW_DEVICE=cpu`). If CPU works and MPS doesn't, go to step 4.

## 2. Work down the ladder (stop at the first rung that fails)

1. **Data:** decode one `(x, y)` batch. Is it readable text? Is `y[:, :-1] == x[:, 1:]`?
2. **Initial loss:** is it ≈ `ln(V)`? If it's much higher, check:
   - the init std
   - that the LM head isn't scaled up
   - the `(B·T, V)` vs. `(B·T)` reshape of logits and targets
3. **Forward shapes:** print every intermediate shape from `trace()` and compare each against the docstrings.
4. **Causality:** run the perturbation test on the block and on the full model.
5. **Gradients:** after one backward pass, make sure there are no `None` grads and print grad norms per parameter group. Look for any that are zero, or that explode (> 1e3).
6. **Overfit one batch:** repeat the same batch for 300–500 steps. It should reach a loss < 0.1. If it doesn't, check:
   - that the LR is between 1e-4 and 3e-3
   - that `zero_grad` is called
   - that `optimizer.step()` is called
   - that the parameters are registered: `sum(p.numel() for p in model.parameters())` should match the expected count
7. **Full training:** check the LR schedule values, eval mode switching, data split leakage and the grad clip value.

## 3. Common causes

| Symptom | Likely cause |
|---|---|
| Loss ≈ 4.17 forever | No `optimizer.step()`, LR = 0 during warmup, or the graph detached |
| Loss goes to ~0 on val too | Train/val overlap, or causal mask missing (the model is seeing the answer) |
| NaN after some steps | The LR is too high, there's no grad clip, a whole row is masked with `-inf`, or a manual log of a softmax |
| Reference mismatch | The scale is missing, the softmax is over the wrong dim, or the transpose/view order in head splitting is wrong |
| Causality fails | The mask is applied after the softmax, the mask isn't cropped to `T`, or the `tril` is the wrong way round |
| Val ≫ train early | Overfitting. Raise dropout or shrink the model |

## 4. MPS vs. CPU

- Set `PYTORCH_ENABLE_MPS_FALLBACK=1`.
- Compare the same seeded forward pass on both devices with `assert_close(atol=1e-4)` and find the first diverging tensor using `trace()`.
- Check dtype: everything should be `float32`, with no float64 sent to MPS.

## 5. Close out

Once the cause is found:
1. Write a **regression test** that fails without the fix.
2. Fix the problem.
3. Run `make check`.
4. Don't commit. Propose `fix(<scope>): …` as the commit message for the user to use.
5. Add the cause to the Gotchas section of the component's doc page.
