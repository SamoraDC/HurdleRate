# Common tasks for ORPFlow. Run from the repository root. `make help` lists the targets.

PYTHON ?= python3.12
VENV   ?= .venv
PY     := $(VENV)/bin/python
ABS_VENV := $(abspath $(VENV))

.DEFAULT_GOAL := help
.PHONY: help setup test lint data study run bench docker

help:
	@echo "setup   create $(VENV), build the Rust extension into it (maturin develop)"
	@echo "test    cargo test --workspace, then pytest"
	@echo "lint    cargo fmt --check, clippy -D warnings, ruff check and ruff format --check"
	@echo "data    download, verify and convert the research sample (orpflow ingest)"
	@echo "study   run the development-split studies (orpflow study --split dev)"
	@echo "run     run the paper-trading service locally (orpflow-live)"
	@echo "bench   Criterion benchmarks of orpflow-core"
	@echo "docker  build the orpflow-live image"

setup:
	$(PYTHON) -m venv $(VENV)
	$(PY) -m pip install --upgrade pip "maturin>=1.7,<2"
	VIRTUAL_ENV=$(ABS_VENV) $(VENV)/bin/maturin develop --release --extras dev

test:
	cargo test --workspace --locked
	$(PY) -m pytest

lint:
	cargo fmt --all --check
	cargo clippy --workspace --all-targets --locked -- -D warnings
	$(PY) -m ruff check .
	$(PY) -m ruff format --check python tests reports

data:
	$(PY) -m orpflow.cli ingest

study:
	$(PY) -m orpflow.cli study --split dev

run:
	cargo run --release --locked -p orpflow-live

bench:
	cargo bench --locked -p orpflow-core

docker:
	docker build -t orpflow-live .
