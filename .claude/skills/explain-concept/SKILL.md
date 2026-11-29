---
name: explain-concept
description: Teach a GPT concept (tokenization, embeddings, attention, causal mask, LayerNorm, residuals, cross-entropy, AdamW, LR schedules, sampling…) before it is implemented — intuition, maths with shapes, a tiny worked example, and a draft doc page. Use when the user asks "what is X / how does X work / explain X", or before implementing a concept they haven't learned yet.
---

# Explain a concept

Plan.md ground rule 1 says: never merge a component you can't explain. This skill gets the user to the point where they can explain it.

## Structure the explanation in this order

1. **Why it exists.** One or two sentences on the problem it solves in the GPT. Say what would go wrong without it.
2. **Intuition.** Plain language, an analogy if it helps, and no undefined jargon.
3. **Maths.** The equations, with every tensor's shape written out using `B, T, C, nh, hs, V`.
4. **Tiny worked example.** Small enough to check by hand (e.g. 3 tokens, `C=2`). Compute it with a short PyTorch snippet in the scratchpad and show the **real** numbers, not invented ones.
5. **How it maps to code.** The function names and signatures it will have in `mellow/`, with nothing implemented yet.
6. **Common mistakes.** Two or three bugs people make with it, and the test that would catch each one.
7. **Check your understanding.** Two questions for the user to answer in their own words. Wait for their answers, and correct any misconceptions.

## Afterwards

- Offer to save the explanation as the Intuition, Math and Gotchas sections of `docs/0N-*.md`, following CONTRIBUTING §5.
- Keep it short: someone should be able to read it in about 5 minutes. Link to the paper or a reference only after the explanation, never instead of it.
