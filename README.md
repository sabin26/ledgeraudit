# ledgeraudit

A three-layer verification framework for SME ledger data: a deterministic NFRS / IRD compliance engine,
NSA 2024-aligned audit analytics, and Isolation Forest / XGBoost anomaly detection with SHAP.

## Requirements

- [uv](https://docs.astral.sh/uv/) (Python 3.14 is installed by uv from `.python-version`).
- The read-only dataset at `../dataset/data/` with `../dataset/MANIFEST.sha256` (paths are set in
  `config/default.yaml`). The pipeline verifies the manifest before every run and refuses to run on a
  mismatch. The dataset is never copied into this repository.

## Run

```sh
make setup      # create the locked environment (uv sync --frozen)
make all        # reproduce every output from the CSV files
make check      # ruff, ruff format --check, mypy, pytest
```

Single steps run with `make <step>` or `uv run ledgeraudit <step>`:

| step | what it writes |
|---|---|
| `baseline` | the 39 baseline checks, screening facts, cleaning log, split sizes |
| `eda` | exploratory figures and tables of the clean population and the cleaning |
| `rules` | the rule registry table and Layer 1 on the recorded export (natural findings) |
| `analytics` | Layer 2 on the recorded export (natural findings) and NSA 320 materiality |
| `inject` | train, validation and 10 test-replicate worlds with injected violations, Layers 1-2 on each, the injection log and the distinguishability test |
| `features` | point-in-time entry features for every world |
| `train` | Isolation Forest, ECOD, logistic regression and XGBoost on train; calibration and thresholds on validation |
| `evaluate` | test-replicate metrics with CIs, the sampling baseline and H1 verdict, ablations, robustness, error analysis |
| `explain` | SHAP, stability and fidelity, transparent vs opaque outputs and the H2 rubric, false-positive analysis |
| `tableau` | tidy CSV extracts for the dashboard in `outputs/tableau/` (`docs/tableau_dashboard_spec.md`) |
| `report` | `outputs/findings/findings.*`, `violation_report.html`, ablation and runtime tables, `outputs/results_summary.md` |

Notebooks in `notebooks/` are thin wrappers around the same package functions.

Outputs go to `outputs/` (git-ignored): `tables/` (CSV, LaTeX, Markdown), `figures/` (PNG 300 dpi and
SVG), and one record per invocation in `outputs/runs/<timestamp>_<git-short-hash>/` with the resolved
config, package versions, seeds, the dataset manifest hash, metrics JSON and figures. Derived caches go to
`.cache/` (git-ignored).

To use another config: `uv run ledgeraudit <step> --config path/to/config.yaml`.
