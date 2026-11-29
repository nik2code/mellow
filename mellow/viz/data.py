"""Stage 1 visuals: text → token ids, the vocabulary, and the shift-by-one targets.

Pure functions: each takes real values and returns a matplotlib ``Figure``.
They never touch the filesystem or call ``plt.show()`` (see CONTRIBUTING.md §2).
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from matplotlib.figure import Figure
from matplotlib.patches import FancyArrowPatch, Rectangle

from mellow.tokenizer import CharTokenizer

CHAR_FILL, CHAR_EDGE = "#e8eef7", "#3b5b92"
ID_FILL, ID_EDGE = "#fdf1e3", "#b5702a"
TARGET_FILL, TARGET_EDGE = "#e7f4ea", "#2f7d46"


def _show(ch: str) -> str:
    """Make whitespace visible in a figure."""
    return {"\n": "\\n", " ": "␣", "\t": "\\t"}.get(ch, ch)


def _cell(ax, x: float, y: float, text: str, fill: str, edge: str, size: int = 14) -> None:
    ax.add_patch(Rectangle((x, y), 0.9, 0.9, facecolor=fill, edgecolor=edge, linewidth=1.2))
    ax.text(x + 0.45, y + 0.45, text, ha="center", va="center", fontsize=size, family="monospace")


def plot_char_to_id(text: str, tok: CharTokenizer) -> Figure:
    """Each character of ``text`` above the id the tokenizer gives it.

    Args:
        text: a short string, length ``T`` (about 10-20 reads best).
        tok: the tokenizer whose ids are shown.
    """
    ids = tok.encode(text)  # (T,)
    T = len(text)
    fig = Figure(figsize=(max(6.0, 0.62 * T + 1.5), 2.3), facecolor="white")
    ax = fig.add_subplot()
    for t, (ch, i) in enumerate(zip(text, ids, strict=True)):
        _cell(ax, t, 1.3, _show(ch), CHAR_FILL, CHAR_EDGE)
        _cell(ax, t, 0.0, str(i), ID_FILL, ID_EDGE, size=12)
        ax.add_patch(
            FancyArrowPatch((t + 0.45, 1.27), (t + 0.45, 0.93), arrowstyle="-|>", mutation_scale=9)
        )
    ax.text(-0.25, 1.75, "character", ha="right", va="center", fontsize=11)
    ax.text(-0.25, 0.45, "token id", ha="right", va="center", fontsize=11)
    ax.set_title(f"encode({text!r})", fontsize=12, family="monospace", loc="left")
    ax.set_xlim(-2.2, T + 0.1)
    ax.set_ylim(-0.15, 2.35)
    ax.set_aspect("equal")
    ax.axis("off")
    fig.tight_layout()
    return fig


def plot_vocab_frequency(counts: np.ndarray, chars: Sequence[str]) -> Figure:
    """How often each of the ``V`` characters occurs, most common first (log scale).

    Args:
        counts: (V,) occurrence count per token id.
        chars: (V,) the character for each id.
    """
    order = np.argsort(counts)[::-1]
    V = len(chars)
    fig = Figure(figsize=(13, 3.6), facecolor="white")
    ax = fig.add_subplot()
    ax.bar(range(V), counts[order], color=CHAR_EDGE, width=0.8)
    ax.set_yscale("log")
    ax.set_xticks(range(V), [_show(chars[i]) for i in order], family="monospace", fontsize=9)
    ax.set_xlim(-0.7, V - 0.3)
    ax.set_xlabel(f"character (all V = {V}, sorted by frequency)")
    ax.set_ylabel("occurrences (log scale)")
    ax.set_title(f"Vocabulary of Tiny Shakespeare: {int(counts.sum()):,} characters", loc="left")
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    return fig


def plot_shift_pair(x: Sequence[int], y: Sequence[int], tok: CharTokenizer) -> Figure:
    """One training window: inputs ``x`` and targets ``y``, where ``y[t] = x[t+1]``.

    Args:
        x: (T,) input ids of one window.
        y: (T,) target ids of the same window.
        tok: tokenizer used to show the characters.
    """
    x, y = list(x), list(y)
    T = len(x)
    fig = Figure(figsize=(max(6.0, 0.62 * T + 2.0), 2.9), facecolor="white")
    ax = fig.add_subplot()
    for t in range(T):
        _cell(ax, t, 1.6, _show(tok.decode([x[t]])), CHAR_FILL, CHAR_EDGE)
        _cell(ax, t, 0.0, _show(tok.decode([y[t]])), TARGET_FILL, TARGET_EDGE)
        ax.add_patch(
            FancyArrowPatch(
                (t + 0.45, 1.57),
                (t + 0.45, 0.93),
                arrowstyle="-|>",
                mutation_scale=9,
                color="#555555",
            )
        )
        ax.text(t + 0.45, 2.62, str(t), ha="center", fontsize=8, color="#777777")
    ax.text(-0.25, 2.05, "input x", ha="right", va="center", fontsize=11)
    ax.text(-0.25, 1.25, "predict", ha="right", va="center", fontsize=9, color="#555555")
    ax.text(-0.25, 0.45, "target y", ha="right", va="center", fontsize=11)
    ax.set_title(
        "y is x shifted left by one: at every position, the target is the next character",
        loc="left",
        fontsize=11,
    )
    ax.set_xlim(-2.2, T + 0.1)
    ax.set_ylim(-0.15, 2.85)
    ax.set_aspect("equal")
    ax.axis("off")
    fig.tight_layout()
    return fig
