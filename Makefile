# Every target runs inside the locked uv environment. `make all` reproduces every output.
UV ?= uv
RUN = $(UV) run --frozen ledgeraudit

.PHONY: setup baseline all check test lint typecheck clean-outputs

setup:
	$(UV) sync --frozen

baseline:
	$(RUN) baseline

all:
	$(RUN) all

lint:
	$(UV) run --frozen ruff check src tests
	$(UV) run --frozen ruff format --check src tests

typecheck:
	$(UV) run --frozen mypy

test:
	$(UV) run --frozen pytest

check: lint typecheck test

clean-outputs:
	rm -rf outputs .cache
