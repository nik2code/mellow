SHELL := /bin/bash
.PHONY: install fmt lint test test-all check roadmap

install:   ## install deps into .venv
	uv sync

fmt:       ## format and autofix lint
	uv run ruff format .
	uv run ruff check --fix .

lint:      ## lint and format check (no changes)
	uv run ruff check .
	uv run ruff format --check .

test:      ## fast tests
	uv run pytest

test-all:  ## all tests incl. slow and MPS
	uv run pytest -m "slow or not slow"

check: lint test  ## run before every commit

roadmap:   ## regenerate the README roadmap from plan.md + gate checks
	uv run python scripts/update_roadmap.py
