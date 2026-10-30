# Every target runs inside the locked uv environment. `make all` reproduces every output.
UV ?= uv
# The test-ledger metrics were identical under two different hash seeds; fixing the seed is a safeguard so that
# any set iteration order stays identical between runs.
RUN = PYTHONHASHSEED=0 $(UV) run --frozen ledgeraudit
# A second, independent run for `make reproduce-check`, compared file by file with outputs/.
RERUN ?= .cache/rerun-outputs

.PHONY: setup baseline eda rules analytics inject features train evaluate explain blind blind-check tableau report all smoke reproduce-check check test lint typecheck clean-outputs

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

# The blind-injection test (docs/blind_test_protocol.md); part of `all`, and does nothing until blind types are
# registered in src/ledgeraudit/inject/catalogue.py.
blind:
	$(RUN) blind

# For the designer of the blind types: inject them into one test-split world and report what each injector did,
# without running any rule, analytic or model.
blind-check:
	PYTHONHASHSEED=0 $(UV) run --frozen python scripts/blind_check.py

tableau:
	$(RUN) tableau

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
