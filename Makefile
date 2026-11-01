# Every target runs inside the locked uv environment. `make all` reproduces every output.
UV ?= uv
# The test-ledger metrics were identical under two different hash seeds; fixing the seed is a safeguard so that
# any set iteration order stays identical between runs.
RUN = PYTHONHASHSEED=0 $(UV) run --frozen ledgeraudit
# A second, independent run for `make reproduce-check`, compared file by file with outputs/.
RERUN ?= .cache/rerun-outputs

.PHONY: setup baseline eda rules analytics inject features train evaluate alternatives replicate explain tableau dashboard report all smoke reproduce-check check test lint typecheck clean-outputs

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

alternatives:
	$(RUN) alternatives

replicate:
	$(RUN) replicate

explain:
	$(RUN) explain

tableau:
	$(RUN) tableau

# The Tableau workbook and a packaged copy holding its extracts (outputs/dashboards/), generated from the extracts
# of `make tableau`.
dashboard:
	$(UV) run --frozen python scripts/build_tableau_workbook.py

report:
	$(RUN) report

all:
	$(RUN) all

# The whole pipeline with reduced settings (config/fast.yaml) into .cache/fast-outputs: checks that it runs.
smoke:
	$(RUN) all --config config/fast.yaml

# Re-run everything into $(RERUN) and require identical results to outputs/ (as long as `make all`).
reproduce-check:
	rm -rf $(RERUN)
	$(RUN) all --outputs $(RERUN)
	$(UV) run --frozen python scripts/compare_runs.py outputs $(RERUN)

lint:
	$(UV) run --frozen ruff check src tests scripts
	$(UV) run --frozen ruff format --check src tests scripts

typecheck:
	$(UV) run --frozen mypy
	$(UV) run --frozen mypy scripts

test:
	$(UV) run --frozen pytest

check: lint typecheck test

clean-outputs:
	rm -rf outputs .cache
