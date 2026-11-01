# ledgeraudit

A three-layer verification framework for SME ledger data: a deterministic NFRS / IRD compliance engine,
NSA 2024-aligned audit analytics, and Isolation Forest / XGBoost anomaly detection with SHAP.

## Requirements

- [uv](https://docs.astral.sh/uv/) (Python 3.14 is installed by uv from `.python-version`).
- The read-only dataset at `../dataset/data/` with `../dataset/MANIFEST.sha256` (paths are set in
  `config/default.yaml`). The pipeline verifies the manifest before every run and refuses to run on a
  mismatch. The dataset is never copied into this repository.
- For the `replicate` step, the second simulated ledger at `../dataset-replication/data/` with
  `../dataset-replication/MANIFEST.sha256` (config `replication`), verified the same way.

## Run

```sh
make setup            # create the locked environment (uv sync --frozen)
make all              # reproduce every output from the CSV files
make check            # ruff, ruff format --check, mypy, pytest
make smoke            # the whole pipeline with reduced settings (config/fast.yaml) into .cache/fast-outputs
make reproduce-check  # re-run everything into .cache/rerun-outputs and require identical results to outputs/
```

`make smoke` only checks that the code runs end to end; its numbers are not results. `make reproduce-check`
takes as long as `make all`; `scripts/compare_runs.py <outputs_a> <outputs_b>` compares any two output
directories (every table, metrics file, finding, injection log, Tableau extract and figure must be identical
apart from runtimes and run ids).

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
| `alternatives` | exploratory alternatives: random / genetic / Bayesian hyperparameter search vs the grid, a genetic fuzzy system and naive Bayes as Layer 3, conformal false-positive control and prediction sets, fuzzy linguistic risk grades, search-space sizes |
| `replicate` | exploratory replication: the frozen framework on a second simulated business (its baseline checks, clean world and 10 test replicates; nothing fitted on it), compared with the first ledger |
| `explain` | SHAP, stability and fidelity, transparent vs opaque outputs and the H2 rubric, false-positive analysis |
| `tableau` | tidy CSV extracts for the dashboard in `outputs/tableau/` (`docs/tableau_dashboard_spec.md`) |
| `report` | `outputs/findings/findings.*`, `violation_report.html`, ablation and runtime tables, `outputs/results_summary.md` |

`make dashboard` then writes the Tableau workbook `outputs/dashboards/ledgeraudit_dashboards.twb` (three
dashboards, eight sheets) from those extracts with `scripts/build_tableau_workbook.py`, and a packaged copy,
`ledgeraudit_dashboards.twbx`, that holds the extracts it reads, for Tableau Cloud or another computer; neither is
part of `make all` or `make reproduce-check`.

Notebooks in `notebooks/` are thin wrappers around the same package functions.

`inject` and the robustness analyses in `evaluate` build worlds in `n_jobs` worker processes
(`config/default.yaml`), and `evaluate` runs its bootstrap CIs the same way. Every world and bootstrap has its
own derived seed, so the results do not depend on `n_jobs`.

Code layout (`src/ledgeraudit/`):
- `steps/`: one module per stage.
- `layer1/`, `layer2/`: rules and analytics.
- `inject/`: the violation catalogue and the worlds.
- `features/` and `models/`, the latter including the typed model bundle (`models/bundle.py`).
- `evaluate/`: metrics, loading of scored worlds, exploratory analyses, robustness and the replication.
- `alternatives/`: search strategies, the genetic fuzzy system, conformal prediction and the complexity counts.
- `explain/`: SHAP and the H2 outputs.
- `report/`: tables, figures, Tableau extracts, the findings report and the results summary.
- `paths.py`: where intermediate artefacts live under `outputs/work/`.

Outputs go to `outputs/` (git-ignored):
- `tables/`: CSV, LaTeX and Markdown.
- `figures/`: PNG at 300 dpi and SVG.
- `runs/<timestamp>_<git-short-hash>/`: one record per invocation, with the resolved config, package versions,
  seeds, the dataset manifest hash, metrics JSON and figures.
- `work/`: intermediate artefacts. These include `models/`, the trained model bundle with a record of its SHA-256
  and package versions, checked before it is loaded, and every XGBoost booster as JSON.

Derived caches go to `.cache/` (git-ignored).

Several steps can run in one invocation (`uv run ledgeraudit evaluate explain tableau report`); they share
one run record. The results summary refuses to combine runs of different commits, or several runs when any had
uncommitted changes.

To use another config: `uv run ledgeraudit <step> --config path/to/config.yaml` (a config may start with
`extends: default.yaml` and list only what it changes, as `config/fast.yaml` does). To write outputs elsewhere:
`--outputs <dir>`.
