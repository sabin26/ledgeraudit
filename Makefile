# Every target runs inside the locked uv environment. `make all` reproduces every output.
UV ?= uv
# A fixed hash seed keeps every set iteration order identical between runs.
RUN = PYTHONHASHSEED=0 $(UV) run --frozen ledgeraudit

.PHONY: setup baseline eda rules analytics inject features train evaluate explain tableau report all check test lint typecheck clean-outputs

setup:
	$(UV) sync --frozen

baseline:
	$(RUN) baseline

eda:
	$(RUN) eda

rules:
	$(RUN) rules

analytics:
	$(RUN) analytics

inject:
	$(RUN) inject

features:
	$(RUN) features

train:
	$(RUN) train

evaluate:
	$(RUN) evaluate

explain:
	$(RUN) explain

tableau:
	$(RUN) tableau

report:
	$(RUN) report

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
