"""Keep the README "Scripts" section in sync with the repo (CONTRIBUTING.md §5)."""

import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
README = (ROOT / "README.md").read_text()


def scripts_section() -> str:
    match = re.search(r"^## Scripts\n(.*?)^## ", README, flags=re.S | re.M)
    assert match, "README.md must have a '## Scripts' section"
    return match.group(1)


SCRIPTS = sorted(p.stem for p in (ROOT / "scripts").glob("*.py") if p.stem != "__init__")
TARGETS = re.findall(r"^([a-z][a-z-]*):", (ROOT / "Makefile").read_text(), flags=re.M)


@pytest.mark.parametrize("script", SCRIPTS)
def test_every_script_is_documented(script):
    assert (
        f"scripts/{script}.py" in scripts_section() or f"scripts.{script}" in scripts_section()
    ), f"scripts/{script}.py is missing from the README Scripts section"


@pytest.mark.parametrize("target", TARGETS)
def test_every_make_target_is_documented(target):
    assert f"make {target}" in scripts_section(), (
        f"`make {target}` is missing from the README Scripts section"
    )
