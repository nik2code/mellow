"""Regenerate the docs figures from real data (and, in later phases, checkpoints).

Usage:
    uv run python -m scripts.make_figures            # every stage available
    uv run python -m scripts.make_figures --stage 1

Figures are written to docs/figures/<NN>-<name>.png at 150 dpi.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch

from mellow.data import get_batch
from mellow.tokenizer import CharTokenizer
from mellow.viz.data import plot_char_to_id, plot_shift_pair, plot_vocab_frequency

ROOT = Path(__file__).resolve().parent.parent
PROCESSED = ROOT / "data/processed"
FIGURES = ROOT / "docs/figures"
EXAMPLE = "To be or not"  # the running example used across every stage (plan.md §8.5)
SEED = 0


def save(fig, name: str) -> Path:
    FIGURES.mkdir(parents=True, exist_ok=True)
    path = FIGURES / f"{name}.png"
    fig.savefig(path, dpi=150, facecolor="white")
    print(f"wrote {path.relative_to(ROOT)}")
    return path


def stage_1() -> None:
    if not (PROCESSED / "meta.json").exists():
        raise SystemExit("data/processed is missing: run `uv run python -m scripts.prepare_data`")
    tok = CharTokenizer.load(PROCESSED / "meta.json")
    train = np.memmap(PROCESSED / "train.bin", dtype=np.uint16, mode="r")
    val = np.memmap(PROCESSED / "val.bin", dtype=np.uint16, mode="r")

    save(plot_char_to_id(EXAMPLE, tok), "01-char-to-id")

    counts = np.bincount(np.concatenate([train, val]), minlength=tok.vocab_size)
    save(plot_vocab_frequency(counts, tok.chars), "01-vocab-frequency")

    x, y = get_batch(
        train, batch_size=1, block_size=16, generator=torch.Generator().manual_seed(SEED)
    )
    save(plot_shift_pair(x[0].tolist(), y[0].tolist(), tok), "01-shift-pair")


STAGES = {1: stage_1}


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawTextHelpFormatter
    )
    parser.add_argument("--stage", type=int, choices=sorted(STAGES))
    args = parser.parse_args()
    for n, fn in STAGES.items():
        if args.stage in (None, n):
            fn()


if __name__ == "__main__":
    main()
