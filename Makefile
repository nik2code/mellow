SHELL := /bin/bash
.DEFAULT_GOAL := help
.PHONY: help install fmt lint test test-all check data figures gate roadmap

PHASE ?= 1

help:      ## list every make target
	@grep -E '^[a-z-]+:.*## ' $(MAKEFILE_LIST) | sed -E 's/:.*## /\t/' | expand -t 12

# --- setup ---------------------------------------------------------------------
install:   ## install deps into .venv
	uv sync

# --- quality -------------------------------------------------------------------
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

# --- data and figures ----------------------------------------------------------
data:      ## download + encode Tiny Shakespeare into data/processed/
	uv run python -m scripts.prepare_data

figures:   ## regenerate every docs figure into docs/figures/
	uv run python -m scripts.make_figures

# --- progress ------------------------------------------------------------------
gate:      ## gate checks for one phase (make gate PHASE=2)
	uv run python scripts/check_gate.py --phase $(PHASE)

roadmap:   ## regenerate the README roadmap from plan.md + gate checks
	uv run python scripts/update_roadmap.py
