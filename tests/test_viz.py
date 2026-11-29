"""Smoke tests: every plotting function returns a Figure for tiny real-shaped inputs."""

import matplotlib

matplotlib.use("Agg")

import numpy as np
from matplotlib.figure import Figure

from mellow.tokenizer import CharTokenizer
from mellow.viz.data import plot_char_to_id, plot_shift_pair, plot_vocab_frequency

TOK = CharTokenizer.from_text("To be or not\n")


def test_plot_char_to_id():
    fig = plot_char_to_id("To be\nor", TOK)
    assert isinstance(fig, Figure)


def test_plot_vocab_frequency():
    counts = np.arange(1, TOK.vocab_size + 1)
    fig = plot_vocab_frequency(counts, TOK.chars)
    assert isinstance(fig, Figure)
    assert len(fig.axes[0].patches) == TOK.vocab_size  # one bar per character


def test_plot_shift_pair():
    ids = TOK.encode("to be or")
    fig = plot_shift_pair(ids[:-1], ids[1:], TOK)
    assert isinstance(fig, Figure)


def test_figures_render_to_png(tmp_path):
    fig = plot_char_to_id("To be", TOK)
    out = tmp_path / "f.png"
    fig.savefig(out)
    assert out.stat().st_size > 1000
