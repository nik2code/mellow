---
name: add-visual
description: Create a mellow visualisation for a GPT stage — a static matplotlib figure for docs (plan.md §8.5) or a layer of the real-time Three.js scene (plan.md §8.6) — built from real tensors via mellow/trace.py. Use when asked to visualise, plot, draw or animate any part of the model, data or training.
---

# Add a visual

## Rules (plan.md §8.5)

1. **Real tensors only.** Get values from `mellow.trace.trace(model, idx)`, from data batches or from run logs. Never use made-up numbers.
2. **Use the same example throughout:** the example string `"To be or not"`, unless the visual needs something else.
3. **Write for a non-expert.** Every visual gets a 2–3 sentence caption answering "what am I looking at, and why does it matter?"
4. **Keep it separate from the model.** Plotting code lives in `mellow/viz/` or `web/`. Model code never imports it.

## Static figure (docs)

1. Add a pure function to `mellow/viz/<stage>.py`: `def plot_<thing>(trace: dict, ...) -> matplotlib.figure.Figure`. It must not touch the filesystem or call `plt.show()`.
2. Register it in `scripts/make_figures.py`, which saves `docs/figures/<NN>-<thing>.png` at 150 dpi.
3. Style:
   - a diverging colormap (`RdBu_r`) centred on 0 for signed values
   - a sequential colormap (`viridis`) for probabilities and weights
   - every axis labelled, with token characters as tick labels where it makes sense
   - readable in both light and dark docs: use a white figure background
4. Embed the figure in `docs/0N-*.md` with its caption.
5. Add a smoke test in `tests/test_viz.py` that the function returns a `Figure` for the `debug` config. Use the `Agg` backend.

## 3D scene layer (`web/`)

1. If `trace()` doesn't capture the values yet, add them there, and extend `tests/test_trace.py`.
2. Add the fields to the frame format in plan.md §8.6, and send them from `mellow/server.py`. Send only what's on screen.
3. Create `web/scene/<layer>.js`, which exports `create(scene)` and `update(frame)`.
   - Use `InstancedMesh` for repeated objects, and update attributes in place rather than rebuilding meshes.
   - Colours should match the static figures (blue–red for signed values, viridis-like for weights).
4. Wire it into `web/main.js`, with any controls in lil-gui.
5. Check it: open `http://127.0.0.1:8000`, check it runs at ≥30 fps on the `base` config, and spot-check one drawn value against `trace()`.

## Done when

The figure or layer exists, the caption is written, it's embedded in its doc page, the tests pass, and the plan.md §8.5/§8.6 box is ticked.
