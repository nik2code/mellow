# 01 · Tokenization and the data pipeline

**Stage:** text → token ids → training batches · **Code:** `mellow/tokenizer.py`, `mellow/data.py`, `scripts/prepare_data.py` · **Phase:** 1

---

## Intuition

A neural network can only do arithmetic on numbers, not on text. The tokenizer is the bridge: a fixed, **reversible** mapping from text to a list of whole numbers (token ids) and back.

Picture a numbered seating chart. Every distinct character in the training text gets one seat: letters, digits, punctuation, the space and the newline. Tiny Shakespeare uses **65** distinct characters, so there are 65 seats, numbered 0–64.
- **Encoding** turns each character into its seat number.
- **Decoding** turns each number back into the character in that seat.

Ids are **labels, not amounts**. `'t'` is 58 and `'s'` is 57, but that doesn't make them similar. They're neighbours only because the vocabulary is sorted alphabetically. Scaling the ids into [0, 1] wouldn't help: the made-up distances stay, just squeezed together. So the model never does arithmetic on an id. In the next stage, each id is used only to **look up its own row** in a learned table, the embedding.

Once the text is numbers, we make training examples by sliding a window over it. Within a window, the model learns to predict, at every position, **the character that comes next**. One window of `T` characters gives `T` prediction examples at once.

## Math

**Vocabulary.** `𝒱 = sorted(set(corpus))`, with `V = |𝒱| = 65`, and a lookup `stoi : 𝒱 → {0, …, V−1}` whose inverse is `itos`.

**Encode / decode.**
`encode(s) = [stoi(s₁), …, stoi(s_T)]`, with shape `(T,)`. Decoding does the reverse. The round trip `decode(encode(s)) = s` must hold for every string written with characters from `𝒱`.

**Split.** The corpus has `N = 1,115,394` tokens. `n_train = ⌊0.9·N⌋ = 1,003,854`, `train = ids[0 : n_train]` and `val = ids[n_train : N]`, so val has 111,540 tokens. The split is contiguous, with no shuffling.

**Batches.** Choose `B` random starting positions `i ~ U{0, …, N_split − T − 1}`, then:

```
x[b] = data[i_b     : i_b + T]        # (B, T) inputs
y[b] = data[i_b + 1 : i_b + T + 1]    # (B, T) targets:  y[b, t] = x[b, t + 1]
```

**Why the starting loss should be about 4.17.** The model's output is a probability for each of the `V` possible next characters, each between 0 and 1 and summing to 1. An untrained model knows nothing, so it spreads the probability evenly: `1/V` each. The loss is `−ln(probability given to the correct character) = −ln(1/65) = ln 65 ≈ 4.174`. Phase 4 checks this.

## Code map

| Maths | Code |
|---|---|
| `𝒱 = sorted(set(corpus))` | `CharTokenizer.from_text(text)` |
| `V` | `CharTokenizer.vocab_size` |
| `encode`, `decode` | `CharTokenizer.encode(s) -> list[int]`, `CharTokenizer.decode(ids) -> str` |
| Save and reload `𝒱` | `CharTokenizer.save(path)` / `CharTokenizer.load(path)`; `meta.json` loads directly |
| 90/10 contiguous split | `mellow.data.train_val_split(ids, val_fraction)` |
| Writing `train.bin` / `val.bin` (`uint16`) and `meta.json` | `scripts/prepare_data.py` → `prepare(text, out_dir)` |
| Sampling `(x, y)` | `mellow.data.get_batch(data, batch_size, block_size, device, generator)` |

Regenerate the data with `uv run python -m scripts.prepare_data`.

## Visual

![Each character of "To be or not" above its token id](figures/01-char-to-id.png)

**Text becomes numbers.** Each character of the example `"To be or not"` is replaced by its seat number in the 65-character vocabulary. Every space becomes `1` and every `o` becomes `53`, wherever it appears. Capital `T` (32) and lowercase `t` (58) are completely unrelated tokens.

![Frequency of all 65 characters in Tiny Shakespeare, log scale](figures/01-vocab-frequency.png)

**The whole vocabulary.** These are the 65 characters, from most to least common, out of 1,115,394 in total. The space alone appears 169,892 times, followed by `e`, `t`, `o` and `a`. At the far end, `&` appears 3 times and `$` just once. The vertical axis is logarithmic, so each gridline is 10× the one below. The model will see rare characters very rarely, so it will learn them least well.

![One training window: input x above target y, where y is x shifted by one](figures/01-shift-pair.png)

**What the model is asked to learn.** This is a real 16-character window from the training data. The top row is the input and the bottom row is the answer: the same text moved one place to the left. At position 0 the model sees `l` and should predict `i`. At position 3 it has seen `like` and should predict `,`. A single window gives 16 of these questions at once.

Regenerate the figures with `uv run python -m scripts.make_figures --stage 1`.

## Gotchas

- **The vocabulary must be sorted.** Python's `set` doesn't keep a stable order between runs. Without `sorted`, ids could change between runs, and a saved model would decode to gibberish. Tested by `test_ids_are_stable_across_rebuilds`.
- **Build the vocabulary from the full corpus**, not just the train split. Otherwise a character that only appears in val has no id. Tested by `test_vocab_covers_val_split`.
- **Never drop unknown characters silently.** `encode("€")` raises an error that names the character and its position.
- **The split must be contiguous.** Training samples are overlapping windows. If the split were shuffled, validation text would also appear inside training windows, and the validation loss would look better than it really is.
- **`uint16` is enough** because `V = 65 < 65,536`. A BPE tokenizer with a larger vocabulary would still fit up to 65,536. `int64` is used only after sampling, because embedding lookups need it.
- **The edges of `get_batch`.** The last valid starting position is `N − T − 1`, because `y` needs one extra token. `torch.randint(N − T, …)` excludes its upper bound, so this comes out right. `test_never_reads_past_end_and_reaches_last_offset` checks that both ends are reachable.
- **Real mistake we made:** the first version of a test assumed a 3-token corpus would leave val empty. In fact `int(3 × 0.9) = 2`, so val gets 1 token. The smallest corpus that really fails is 1 token. When reasoning about splits, compute the floor; don't guess.
