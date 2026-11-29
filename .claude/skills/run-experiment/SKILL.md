---
name: run-experiment
description: Start, monitor and record a mellow training run or experiment (debug overfit, small, base, dropout/size/LR comparisons) reproducibly, per CONTRIBUTING.md §4. Use when asked to train, run an experiment, compare settings or try a hyperparameter.
---

# Run an experiment

## 1. Before you start

- **Hypothesis.** Write one sentence: "Changing X from a to b will make Y go up/down because …"
- **One variable.** Pick a baseline run and change exactly one thing from it.
- **Clean tree.** `git status` should be clean, so the recorded git SHA identifies the exact code that ran. If it isn't clean, ask the user to commit first, or record the run as `dirty`. Never commit for them.
- `make check` passes.

## 2. Launch

1. Choose a run directory: `runs/<YYYYMMDD-HHMM>-<config>-<tag>/`.
2. Confirm the training script writes `config.json` (with the seed, git SHA and dirty flag), `log.csv` and `samples.txt` there.
3. For anything over about 2 minutes, run it in the background and check on it occasionally:
   ```bash
   uv run python -m mellow.train --config small --tag dropout0 > runs/<dir>/stdout.log 2>&1
   ```
4. First sanity check, in the first ~50 steps:
   - step-0 loss ≈ `ln(V)` (≈ 4.17)
   - the loss is going down
   - no NaN
   - tokens/sec has been recorded

   If any of these fail, stop the run and use `debug-training`.

## 3. While it runs

Check `log.csv` occasionally, and watch for:
- a spiking grad norm
- val loss rising while train loss falls (overfitting)
- the loss flatlining

Never edit code that a running job imports.

## 4. Record

1. Plot it with `uv run python scripts/plot_loss.py runs/<dir>` and save the figure to `docs/figures/` if it's going in the docs.
2. Add a row to the experiment table in `docs/05-training.md`:

   | Run | Change | Final train | Final val | Best val @ step | Verdict |
   |---|---|---|---|---|---|

3. Paste the most telling sample.
4. Don't commit. Propose a commit message for the user to use on the doc change (not `runs/`), e.g. `exp(train): dropout 0.0 vs 0.2 on small`.

## 5. Conclusion

Tell the user whether the hypothesis held, what the numbers were, and which experiment comes next. Don't overclaim: a single seed is only evidence, not proof.
