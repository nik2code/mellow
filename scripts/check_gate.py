"""Run the automatable gate checks for a plan.md phase and print a pass/fail table.

Usage:
    uv run python scripts/check_gate.py --phase 1
    uv run python scripts/check_gate.py --all          # summary of every phase

Status meanings:
    PASS     verified now
    FAIL     exists but the check failed
    PENDING  the thing to check does not exist yet (not started)
    HUMAN    needs a person — cannot be automated (listed, never auto-passed)

Exit code is 0 only if every automatable check passes.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import subprocess
import sys
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

PASS, FAIL, PENDING, HUMAN = "PASS", "FAIL", "PENDING", "HUMAN"
# Checks that pass trivially before any code exists; excluded from progress counts.
GENERIC_CHECKS = {"ruff lint clean", "no forbidden modules in mellow/"}
ICON = {PASS: "✅", FAIL: "❌", PENDING: "⏳", HUMAN: "🙋"}


@dataclass
class Result:
    name: str
    status: str
    detail: str = ""


Check = Callable[[], Result]


# ---------------------------------------------------------------- check builders


def pytest_check(*test_files: str, all_marks: bool = True) -> Check:
    """Run the given test files (CPU + MPS via the device fixture)."""

    def run() -> Result:
        name = f"tests pass: {', '.join(test_files)}"
        missing = [f for f in test_files if not (ROOT / f).exists()]
        if missing:
            return Result(name, PENDING, f"missing {', '.join(missing)}")
        cmd = [sys.executable, "-m", "pytest", "-p", "no:cacheprovider", *test_files]
        if all_marks:
            cmd += ["-m", "slow or not slow"]
        proc = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True)
        summary = [
            ln for ln in proc.stdout.splitlines() if re.search(r"\d+ (passed|failed|error)", ln)
        ]
        detail = summary[-1].strip(" =") if summary else "no summary"
        return Result(name, PASS if proc.returncode == 0 else FAIL, detail)

    return run


def exists_check(*paths: str) -> Check:
    def run() -> Result:
        name = f"exists: {', '.join(paths)}"
        missing = [p for p in paths if not (ROOT / p).exists()]
        return Result(name, PENDING if missing else PASS, f"missing {missing}" if missing else "")

    return run


def doc_check(path: str) -> Check:
    """Doc page exists and has the five CONTRIBUTING §5 sections."""

    def run() -> Result:
        name = f"doc complete: {path}"
        p = ROOT / path
        if not p.exists():
            return Result(name, PENDING, "not written")
        text = p.read_text().lower()
        need = ["intuition", "math", "code map", "visual", "gotchas"]
        missing = [s for s in need if s not in text]
        return Result(
            name, FAIL if missing else PASS, f"missing sections {missing}" if missing else ""
        )

    return run


def lint_check() -> Result:
    proc = subprocess.run(
        [sys.executable, "-m", "ruff", "check", "."], cwd=ROOT, capture_output=True, text=True
    )
    last = (proc.stdout.strip().splitlines() or ["ok"])[-1]
    return Result("ruff lint clean", PASS if proc.returncode == 0 else FAIL, last)


FORBIDDEN = re.compile(
    r"nn\.Transformer|nn\.MultiheadAttention|nn\.LayerNorm|scaled_dot_product_attention"
)


def forbidden_check() -> Result:
    hits = []
    for f in (ROOT / "mellow").rglob("*.py"):
        for i, line in enumerate(f.read_text().splitlines(), 1):
            if FORBIDDEN.search(line):
                hits.append(f"{f.relative_to(ROOT)}:{i}")
    return Result("no forbidden modules in mellow/", FAIL if hits else PASS, ", ".join(hits))


def human(text: str) -> Check:
    return lambda: Result(text, HUMAN)


# ---------------------------------------------------------------- custom checks


def device_is_mps() -> Result:
    from mellow.utils import get_device

    dev = get_device().type
    return Result("get_device() is mps", PASS if dev == "mps" else FAIL, dev)


def has_commits() -> Result:
    proc = subprocess.run(
        ["git", "log", "--oneline", "-1"], cwd=ROOT, capture_output=True, text=True
    )
    ok = proc.returncode == 0 and proc.stdout.strip()
    return Result("git history exists", PASS if ok else FAIL, proc.stdout.strip())


def vocab_is_65() -> Result:
    meta = ROOT / "data/processed/meta.json"
    if not meta.exists():
        return Result("vocab_size == 65", PENDING, "run scripts/prepare_data.py")
    v = json.loads(meta.read_text()).get("vocab_size")
    return Result("vocab_size == 65", PASS if v == 65 else FAIL, f"vocab_size={v}")


def initial_loss_ok() -> Result:
    name = "initial loss ≈ ln(V) on debug config"
    try:
        import torch

        from mellow.config import get_model_config
        from mellow.model import GPT  # type: ignore[attr-defined]
    except ImportError as err:
        return Result(name, PENDING, str(err))
    torch.manual_seed(0)
    cfg = get_model_config("debug")
    model = GPT(cfg).eval()
    idx = torch.randint(0, cfg.vocab_size, (8, cfg.block_size))
    with torch.no_grad():
        _, loss = model(idx, idx)
    target = math.log(cfg.vocab_size)
    ok = abs(loss.item() - target) < 0.15
    return Result(name, PASS if ok else FAIL, f"{loss.item():.3f} vs {target:.3f}")


def base_val_loss_ok() -> Result:
    name = "base best val loss ≤ 1.5"
    ckpt = ROOT / "checkpoints/base_best.pt"
    if not ckpt.exists():
        return Result(name, PENDING, "no checkpoints/base_best.pt")
    import torch

    state = torch.load(ckpt, map_location="cpu", weights_only=True)
    v = state.get("best_val_loss")
    if v is None:
        return Result(name, FAIL, "checkpoint has no best_val_loss")
    return Result(name, PASS if float(v) <= 1.5 else FAIL, f"{float(v):.3f}")


def readme_quickstart() -> Result:
    text = (ROOT / "README.md").read_text().lower()
    return Result("README has a quickstart", PASS if "quickstart" in text else PENDING)


# ---------------------------------------------------------------- phases


PHASES: dict[int, tuple[str, list[Check]]] = {
    0: (
        "Environment and scaffolding",
        [pytest_check("tests/test_utils.py"), device_is_mps, has_commits, lint_check],
    ),
    1: (
        "Tokenizer and data pipeline",
        [
            pytest_check("tests/test_tokenizer.py"),
            pytest_check("tests/test_data.py"),
            exists_check("scripts/prepare_data.py"),
            exists_check("data/processed/train.bin", "data/processed/val.bin"),
            vocab_is_65,
            doc_check("docs/01-tokenization.md"),
            human("Decoded random batch reads as Shakespeare"),
            lint_check,
        ],
    ),
    2: (
        "Attention core",
        [
            pytest_check("tests/test_attention.py"),
            forbidden_check,
            doc_check("docs/02-embeddings.md"),
            doc_check("docs/03-attention.md"),
            human("Independent review done, findings resolved"),
            human("You can derive softmax(QKᵀ/√d_k + M)V and why mask precedes softmax"),
            lint_check,
        ],
    ),
    3: (
        "Transformer block",
        [
            pytest_check("tests/test_layers.py"),
            forbidden_check,
            doc_check("docs/04-transformer-block.md"),
            lint_check,
        ],
    ),
    4: (
        "GPT assembly and sanity checks",
        [
            pytest_check("tests/test_model.py"),
            initial_loss_ok,
            forbidden_check,
            human("Independent review of loss / target alignment done"),
            lint_check,
        ],
    ),
    5: (
        "Training infrastructure",
        [
            pytest_check("tests/test_train.py"),
            exists_check("scripts/plot_loss.py"),
            human("Independent review of training loop done"),
            lint_check,
        ],
    ),
    6: (
        "Training runs and experiments",
        [
            base_val_loss_ok,
            doc_check("docs/05-training.md"),
            lint_check,
        ],
    ),
    7: (
        "Generation and interface",
        [
            pytest_check("tests/test_generate.py"),
            exists_check("scripts/chat.py"),
            doc_check("docs/06-generation.md"),
            human("chat.py output for 'ROMEO:' looks plausible"),
            lint_check,
        ],
    ),
    8: (
        "Docs, polish, DoD audit",
        [
            readme_quickstart,
            *[
                doc_check(f"docs/{d}")
                for d in [
                    "01-tokenization.md",
                    "02-embeddings.md",
                    "03-attention.md",
                    "04-transformer-block.md",
                    "05-training.md",
                    "06-generation.md",
                ]
            ],
            pytest_check(
                *[f"tests/{t}" for t in sorted(os.listdir(ROOT / "tests")) if t.startswith("test_")]
            ),
            human("README quickstart works from a fresh clone"),
            lint_check,
        ],
    ),
}


def run_phase(phase: int, quiet: bool = False) -> list[Result]:
    title, checks = PHASES[phase]
    results = []
    for check in checks:
        try:
            results.append(check())
        except Exception as err:  # a crashing check is a failing check
            results.append(Result(getattr(check, "__name__", "check"), FAIL, repr(err)))
    if not quiet:
        print(f"\nPhase {phase} — {title}\n")
        width = max(len(r.name) for r in results)
        for r in results:
            print(f"  {ICON[r.status]} {r.status:<7} {r.name:<{width}}  {r.detail}")
    return results


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawTextHelpFormatter
    )
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--phase", type=int, choices=sorted(PHASES))
    group.add_argument("--all", action="store_true", help="one-line summary per phase")
    args = parser.parse_args()

    if args.all:
        print()
        for p, (title, _) in PHASES.items():
            res = run_phase(p, quiet=True)
            auto = [r for r in res if r.status != HUMAN and r.name not in GENERIC_CHECKS]
            n_pass = sum(r.status == PASS for r in auto)
            if n_pass == len(auto):
                icon = ICON[PASS]
            elif any(r.status == FAIL for r in auto):
                icon = ICON[FAIL]
            else:
                icon = ICON[PENDING]
            print(f"  {icon} Phase {p}: {title:<32} {n_pass}/{len(auto)} automated checks")
        return 0

    results = run_phase(args.phase)
    auto_ok = all(r.status == PASS for r in results if r.status != HUMAN)
    n_human = sum(r.status == HUMAN for r in results)
    verdict = "automated checks PASS" if auto_ok else "automated checks NOT passing"
    print(f"\n  → {verdict}; {n_human} item(s) need a human.\n")
    return 0 if auto_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
