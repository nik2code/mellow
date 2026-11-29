"""Download Tiny Shakespeare, encode it character-level, and write train/val binaries.

Usage:
    uv run python -m scripts.prepare_data            # defaults below
    uv run python -m scripts.prepare_data --help

Outputs (in --out-dir, default data/processed/):
    train.bin  uint16 token ids, first 90% of the corpus
    val.bin    uint16 token ids, last 10%
    meta.json  vocab_size, chars (loadable by CharTokenizer.load), token counts,
               dtype and the corpus sha256
"""

from __future__ import annotations

import argparse
import hashlib
import json
import urllib.request
from pathlib import Path

import numpy as np

from mellow.data import train_val_split
from mellow.tokenizer import CharTokenizer

ROOT = Path(__file__).resolve().parent.parent
TINY_SHAKESPEARE_URL = (
    "https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt"
)
DTYPE = np.uint16  # holds ids up to 65535; char-level vocab is ~65


def download(url: str, dest: Path) -> Path:
    """Download ``url`` to ``dest`` unless it is already there."""
    if dest.exists():
        print(f"using cached {dest.relative_to(ROOT) if dest.is_relative_to(ROOT) else dest}")
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    print(f"downloading {url}")
    tmp = dest.with_suffix(dest.suffix + ".part")
    with urllib.request.urlopen(url, timeout=60) as resp:
        tmp.write_bytes(resp.read())
    tmp.rename(dest)  # only a complete download gets the real name
    return dest


def prepare(text: str, out_dir: Path, val_fraction: float = 0.1) -> dict:
    """Encode ``text`` and write ``train.bin``, ``val.bin`` and ``meta.json`` to ``out_dir``.

    The vocabulary is built from the *full* corpus so every val character is known.
    Returns the metadata dict that was written.
    """
    tok = CharTokenizer.from_text(text)
    if tok.vocab_size > np.iinfo(DTYPE).max + 1:
        raise ValueError(f"vocab_size {tok.vocab_size} does not fit in {DTYPE.__name__}")

    ids = np.array(tok.encode(text), dtype=DTYPE)  # (N,)
    train, val = train_val_split(ids, val_fraction)

    out_dir.mkdir(parents=True, exist_ok=True)
    train.tofile(out_dir / "train.bin")
    val.tofile(out_dir / "val.bin")
    meta = {
        "vocab_size": tok.vocab_size,
        "chars": list(tok.chars),
        "n_train": len(train),
        "n_val": len(val),
        "val_fraction": val_fraction,
        "dtype": np.dtype(DTYPE).name,
        "sha256": hashlib.sha256(text.encode("utf-8")).hexdigest(),
    }
    (out_dir / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2))
    return meta


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawTextHelpFormatter
    )
    parser.add_argument("--url", default=TINY_SHAKESPEARE_URL)
    parser.add_argument("--raw", type=Path, default=ROOT / "data/raw/tinyshakespeare.txt")
    parser.add_argument("--out-dir", type=Path, default=ROOT / "data/processed")
    parser.add_argument("--val-fraction", type=float, default=0.1)
    args = parser.parse_args()

    text = download(args.url, args.raw).read_text(encoding="utf-8")
    meta = prepare(text, args.out_dir, args.val_fraction)
    print(
        f"{len(text):,} chars | vocab_size={meta['vocab_size']} | "
        f"train={meta['n_train']:,} val={meta['n_val']:,} tokens -> {args.out_dir}"
    )


if __name__ == "__main__":
    main()
