"""`outputs/results_summary.md`: the computed numbers, each with the table or figure it comes from and the run
that produced it. Facts only; every value is read from the step outputs."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd

from ledgeraudit.inject.catalogue import SUBTLE


class MixedRunsError(RuntimeError):
    """The summary would combine outputs of different code versions."""


def latest_run(outputs: Path, metric: str) -> str:
    """The most recent run directory that recorded `metric` (run ids sort by UTC timestamp)."""
    runs = sorted(p.parent.parent.name for p in (outputs / "runs").glob(f"*/metrics/{metric}.json"))
    return runs[-1] if runs else "not run"


def run_provenance(outputs: Path, runs: dict[str, str]) -> pd.DataFrame:
    """Commit and uncommitted-changes status of the run behind each output. Fails when the outputs come from
    different commits, or from more than one run while any of them had uncommitted changes (its code is then
    unknown), so the summary never mixes code versions."""
    rows = []
    for output, run_id in runs.items():
        record = outputs / "runs" / run_id / "run.json"
        git = json.loads(record.read_text(encoding="utf-8")).get("git", {}) if record.exists() else {}
        rows.append(
            {
                "output": output,
                "run_id": run_id,
                "commit": str(git.get("short_hash", "unknown")),
                "uncommitted_changes": bool(git.get("dirty", True)),
            }
        )
    table = pd.DataFrame(rows, columns=["output", "run_id", "commit", "uncommitted_changes"])
    used = table[table["run_id"] != "not run"]
    if used["commit"].nunique() > 1:
        raise MixedRunsError(f"outputs come from different commits: {sorted(set(used['commit']))}; run `make all`")
    if used["uncommitted_changes"].any() and used["run_id"].nunique() > 1:
        raise MixedRunsError(
            "outputs come from several runs, at least one with uncommitted changes; run `make all` in one invocation"
        )
    return table


STEPS = (
    "baseline",
    "eda",
    "rules",
    "analytics",
    "inject",
    "features",
    "train",
    "evaluate",
    "alternatives",
    "replicate",
    "explain",
    "tableau",
)


def step_timings(outputs: Path, current: dict[str, float]) -> dict[str, float]:
    """Seconds per step: from this invocation when it ran the step, otherwise from the latest run that did."""
    out: dict[str, float] = {}
    for step in STEPS:
        if step in current:
            out[step] = current[step]
            continue
        for path in sorted((outputs / "runs").glob("*/metrics/runtime.json"), reverse=True):
            seconds = json.loads(path.read_text(encoding="utf-8"))["seconds"]
            if step in seconds:
                out[step] = float(seconds[step])
                break
    return out


def _metrics(outputs: Path, metric: str) -> dict[str, Any]:
    run = latest_run(outputs, metric)
    path = outputs / "runs" / run / "metrics" / f"{metric}.json"
    return dict(json.loads(path.read_text(encoding="utf-8"))) if path.exists() else {}


def _md(frame: pd.DataFrame, digits: int = 3) -> str:
    def cell(v: object) -> str:
        if isinstance(v, bool):
            return "yes" if v else "no"
        if isinstance(v, float):
            if pd.isna(v):
                return "n/a"
            return f"{v:,.0f}" if v.is_integer() and abs(v) >= 10 else f"{v:,.{digits}f}"
        if isinstance(v, int):
            return f"{v:,}"
        return str(v).replace("|", "/")

    head = "| " + " | ".join(frame.columns) + " |"
    rule = "|" + "|".join("---" for _ in frame.columns) + "|"
    body = ["| " + " | ".join(cell(v) for v in row) + " |" for row in frame.itertuples(index=False)]
    return "\n".join([head, rule, *body])


def _ci(row: Any, value: str, low: str, high: str, digits: int = 3) -> str:
    # A dash after a negative lower bound reads as a minus sign.
    sep = " to " if row[low] < 0 else "-"
    return f"{row[value]:.{digits}f} (95 % CI {row[low]:.{digits}f}{sep}{row[high]:.{digits}f})"


def _source(*paths: str) -> str:
    return "Source: " + ", ".join(f"`{p}`" for p in paths) + "."


def _exploratory(t: Path, table: Any) -> list[str]:
    """The analyses added after the test evaluation, each from its table (docs/analysis_plan.md §12)."""
    sections = [
        (
            "je_testing_comparison",
            "Risk-based journal-entry testing (NSA 240) at equal effort: a stronger baseline than periodic sampling, "
            "which estimates deviation rates rather than hunting violations. L2-JE-01 is itself part of Layer 2.",
        ),
        (
            "cluster_bootstrap_ci",
            "Uncertainty: the 10 replicates share one base ledger, one period and one trained model, so the "
            "pre-registered CIs reflect injection variability only. Resampling business days as well widens them; "
            "neither interval covers other businesses or periods.",
        ),
        (
            "ranking_ties",
            "Ranking ties: isotonic calibration (a step function fitted on the validation world) gives coarse "
            "probabilities; the pre-registered review order breaks ties by entry order.",
        ),
        (
            "model_variants",
            "Variants of the framework model (main hyperparameters; calibration and tau on validation). The first row "
            "recomputes the reported framework through the same code.",
        ),
        (
            "mechanism_recovery",
            "Explanations against the known injection mechanism (subtle types caught by Layer 3).",
        ),
        ("rule_attribution", "Rule-targeted violations: does the transparent output cite the violated rule?"),
        ("rubric_conditions", "H2 criteria for intermediate output conditions (what sources and SHAP add)."),
    ]
    present = [(name, text) for name, text in sections if (t / f"{name}.csv").exists()]
    if not present:
        return []
    lines = [
        "## Exploratory analyses (post hoc, not pre-registered)",
        "",
        "Added after the test evaluation in response to a review (`docs/analysis_plan.md` §12); none changes a "
        "pre-registered model, rule, threshold or number above, and none was used to choose anything.",
        "",
    ]
    for name, text in present:
        lines += [f"- {text}", "", _md(table(name)), "", _source(f"outputs/tables/{name}.csv"), ""]
    return lines


def _alternatives(t: Path, table: Any) -> list[str]:
    """Alternatives to the design (docs/analysis_plan.md §12 item 9), each from its table."""
    if not (t / "alternatives_test.csv").exists():
        return []
    search = table("search_comparison")[
        [
            "model",
            "method",
            "proposals",
            "best_cv_average_precision",
            "grid_best_cv_average_precision",
            "difference_to_grid",
            "proposals_to_reach_grid_best",
            "validation_average_precision",
        ]
    ]
    validation = table("alternatives_validation")[
        ["candidate", "tuning", "validation_average_precision", "validation_brier", "framework_tau"]
    ]
    test = table("alternatives_test")
    test_view = test[["candidate"]].copy()
    test_view["framework recall (95 % CI)"] = [
        _ci(r, "framework_recall", "recall_ci_low", "recall_ci_high") for _, r in test.iterrows()
    ]
    for column in (
        "layer3_incremental_recall",
        "subtle_type_recall",
        "entry_precision",
        "fp_per_1000_negatives",
        "clean_world_flags",
        "test_average_precision",
    ):
        test_view[column] = test[column]
    rules = table("fuzzy_rule_base").sort_values("weight", ascending=False, kind="stable")
    outlier = table("conformal_outlier")[
        [
            "procedure",
            "level",
            "test_false_positive_rate",
            "test_false_discovery_rate",
            "flags_per_replicate",
            "layer3_violation_recall",
            "framework_violation_recall",
            "clean_world_false_positive_rate",
        ]
    ]
    return [
        "## Alternatives to the design (exploratory, post hoc)",
        "",
        "Added after supervisor feedback (`docs/analysis_plan.md` §12 item 9). Every alternative was chosen, "
        "calibrated and thresholded on train and validation as the pre-registered models were; the test replicates "
        "were used once. Nothing here changes a pre-registered number or the H1 verdict.",
        "",
        "- Hyperparameter search at an equal budget (cross-validation inside train):",
        "",
        _md(search, 4),
        "",
        _source("outputs/tables/search_comparison.csv", "outputs/figures/search_convergence.png"),
        "",
        "- Layer 3 candidates on the validation world (where every choice was made):",
        "",
        _md(validation, 4),
        "",
        _source("outputs/tables/alternatives_validation.csv"),
        "",
        "- The framework with each candidate as Layer 3, on the test replicates and the clean world:",
        "",
        _md(test_view, 3),
        "",
        _source("outputs/tables/alternatives_test.csv", "outputs/figures/alternatives_comparison.png"),
        "",
        "- Rule base learned by the genetic fuzzy system (inputs as train percentiles):",
        "",
        _md(rules, 3),
        "",
        _source(
            "outputs/tables/fuzzy_rule_base.csv",
            "outputs/tables/fuzzy_membership_functions.csv",
            "outputs/figures/fuzzy_ga_convergence.png",
        ),
        "",
        "- Conformal false-positive and false-discovery control on the framework model's score (reference: clean "
        "validation entries):",
        "",
        _md(outlier, 4),
        "",
        _source("outputs/tables/conformal_outlier.csv", "outputs/figures/conformal_fpr.png"),
        "",
        "- Label-conditional conformal prediction sets:",
        "",
        _md(table("conformal_prediction_sets"), 4),
        "",
        _source("outputs/tables/conformal_prediction_sets.csv"),
        "",
        "- Fuzzy linguistic grades of the calibrated probability:",
        "",
        _md(table("linguistic_grades"), 4),
        "",
        _source("outputs/tables/linguistic_grades.csv"),
        "",
        "- Sizes of the search spaces behind the design choices (exact counts):",
        "",
        _md(table("search_space_complexity"), 1),
        "",
        _source("outputs/tables/search_space_complexity.csv"),
        "",
    ]


def _replication(t: Path, table: Any) -> list[str]:
    """The frozen framework on a second simulated business (docs/analysis_plan.md §12 item 10)."""
    if not (t / "replication_comparison.csv").exists():
        return []

    def interval(row: Any, value: str, prefix: str) -> str:
        if pd.isna(row[value]):
            return "n/a"
        if pd.isna(row[f"{prefix}_ci_low"]):
            return f"{row[value]:.3f}"
        return _ci(row, value, f"{prefix}_ci_low", f"{prefix}_ci_high")

    comp = table("replication_comparison")
    gaps = table("replication_neighbour_gaps")
    slots = table("slot_check")
    view = comp[["measure"]].copy()
    for column, value, prefix in (
        ("first ledger", "first_ledger", "first"),
        ("second ledger", "second_ledger", "second"),
        ("second minus first", "difference", "difference"),
    ):
        view[column] = [interval(r, value, prefix) for _, r in comp.iterrows()]
    types = table("replication_per_type")
    types = types[(types["second_ledger_recall"] - types["first_ledger_recall"]).abs() >= 0.05]
    h1 = table("replication_h1")
    return [
        "## Replication on a second simulated business (exploratory, post hoc)",
        "",
        "Specified before the second ledger was extracted (`docs/analysis_plan.md` §12 item 10, `docs/decisions.md` "
        "D-72). A second fictitious hardware trader, traded through the same accounting system by the same simulation "
        "client with another seed, catalogue and customer base, is scored by the frozen framework: no model, "
        "calibration, threshold or rule was fitted or changed on it. Its reference statistics come from its own "
        "train months. Both ledgers share the simulation client's design, so this is not evidence about real SMEs.",
        "",
        _md(table("replication_data"), 0),
        "",
        _md(view),
        "",
        _source("outputs/tables/replication_comparison.csv", "outputs/tables/replication_data.csv"),
        "",
        "- H1's conditions read on the second ledger:",
        "",
        _md(h1),
        "",
        _md(
            table("replication_sampling_comparison")[
                [
                    "design",
                    "effort",
                    "framework_recall",
                    "sampling_recall",
                    "difference",
                    "difference_ci_low",
                    "difference_ci_high",
                ]
            ],
            3,
        ),
        "",
        _source("outputs/tables/replication_h1.csv", "outputs/tables/replication_sampling_comparison.csv"),
        "",
        "- Violation types whose framework recall differs by 0.05 or more between the ledgers:",
        "",
        _md(types, 3) if len(types) else "None.",
        "",
        _source("outputs/tables/replication_per_type.csv", "outputs/figures/replication_per_type.png"),
        "",
        "- Distinguishability of injected entries in the second ledger's first test replicate:",
        "",
        _md(
            table("replication_distinguishability")[
                ["comparison", "delta_auc", "delta_ci_low", "delta_ci_high", "auc_artefacts_only"]
            ],
            3,
        ),
        "",
        "- Neighbour-gap columns that alone separate new injected entries from recorded ones of the same kind "
        "(ROC-AUC below 0.3 or above 0.7), in either ledger:",
        "",
        _md(gaps[(gaps["auc_new_vs_recorded"] < 0.3) | (gaps["auc_new_vs_recorded"] > 0.7)], 3),
        "",
        _source("outputs/tables/replication_distinguishability.csv", "outputs/tables/replication_neighbour_gaps.csv"),
        "",
        "- Slot-rule check (D-75): the ten test replicates of each ledger rebuilt with new entries matched to recorded "
        "gaps, the same injector draws, scored by the frozen framework:",
        "",
        _md(
            slots[
                [
                    "ledger",
                    "slot_rule",
                    "framework_recall",
                    "subtle_recall",
                    "new_entries",
                    "new_entries_entered_next_day",
                    "distinguish_delta_auc",
                    "distinguish_delta_ci_low",
                    "distinguish_delta_ci_high",
                ]
            ],
            3,
        ),
        "",
        _md(
            slots.loc[
                slots["slot_rule"] != slots["slot_rule"].iloc[0],
                [
                    "ledger",
                    "framework_recall_difference",
                    "framework_recall_difference_ci_low",
                    "framework_recall_difference_ci_high",
                    "subtle_recall_difference",
                    "subtle_recall_difference_ci_low",
                    "subtle_recall_difference_ci_high",
                ],
            ],
            3,
        ),
        "",
        _source("outputs/tables/slot_check.csv", "outputs/tables/slot_check_gaps.csv"),
        "",
    ]


def build(outputs: Path, timings: dict[str, float]) -> str:
    t = outputs / "tables"

    def table(name: str) -> pd.DataFrame:
        return pd.read_csv(t / f"{name}.csv")

    runs = {
        step: latest_run(outputs, step)
        for step in (
            "baseline",
            "eda",
            "layer1_natural",
            "layer2_natural",
            "inject",
            "train",
            "evaluate",
            "alternatives",
            "replication",
            "explain",
        )
    }
    ev = _metrics(outputs, "evaluate")
    main = table("main_metrics").set_index("detector")
    fw = main.loc["framework"]
    lines: list[str] = [
        "# Results summary",
        "",
        "All numbers below are computed on a hybrid dataset: a system-generated simulated SME ledger (FY 2083/84, "
        "a fictitious hardware trader with three branches) with researcher-injected violations. They are not "
        "results on real SME data. Test metrics are means over 10 independent injection replicates of the test "
        "split (BS months 1-3) with 95 % replicate-stratified bootstrap CIs; models, calibration and thresholds "
        "were fixed on train and validation before the test evaluation (`docs/analysis_plan.md`).",
        "",
        "## Runs",
        "",
        _md(run_provenance(outputs, runs)),
        "",
        "Run directories are under `outputs/runs/<run_id>/` (config, package versions, seeds, metrics, git commit). "
        "The summary refuses to combine runs of different commits.",
        "",
    ]

    # Data
    split = table("split_summary")
    base = _metrics(outputs, "baseline")
    lines += [
        "## Data",
        "",
        f"- Baseline integrity checks passed: {base.get('baseline_passed', 'n/a')} of "
        f"{base.get('baseline_checks', 'n/a')}. " + _source("outputs/tables/baseline_checks.csv"),
        "- Clean population by split: "
        + "; ".join(
            f"{r['split']} {int(r['entries']):,} entries ({r['first']} to {r['last']})"
            for r in split.to_dict("records")
        )
        + ". "
        + _source("outputs/tables/split_summary.csv", "outputs/tables/cleaning_log.csv"),
        "",
    ]

    # H1
    h1 = ev.get("h1", {})
    comp = table("sampling_comparison")
    comp_view = comp[["design", "effort", "review_items_per_replicate", "framework_recall", "sampling_recall"]].copy()
    comp_view["difference (95 % CI)"] = [
        f"{r.difference:.3f} ({r.difference_ci_low:.3f}-{r.difference_ci_high:.3f})" for r in comp.itertuples()
    ]
    lines += [
        "## H1: framework vs periodic sampling (RQ1)",
        "",
        f"- **(i) Recall on injected violations:** {_ci(fw, 'violation_recall', 'recall_ci_low', 'recall_ci_high')}; "
        f"across-replicate SD {fw['recall_replicate_sd']:.3f}. Threshold 0.70: "
        f"{'met' if h1.get('condition_i_recall_above_0.70') else 'not met'}. "
        + _source("outputs/tables/main_metrics.csv"),
        "- **(ii) Equal review effort** (NSA 530 sampling: n = 59 per BS month; every sampled violation counted as "
        "found):",
        "",
        _md(comp_view),
        "",
        f"  Condition (ii) {'met' if h1.get('condition_ii_beats_sampling_at_equal_effort') else 'not met'} "
        "(every difference CI above 0 required). "
        + _source(
            "outputs/tables/sampling_comparison.csv",
            "outputs/figures/framework_vs_sampling.png",
            "outputs/figures/recall_at_k.png",
        ),
        f"- **Verdict:** H1 {h1.get('verdict', 'not evaluated')}.",
    ]
    per_type_s = table("per_type_sampling")
    lines.append(
        "- Per type, framework at its operating point vs attribute sampling at the same effort (one-sided bootstrap "
        f"p, Holm over {len(per_type_s)} types): framework recall significantly higher for "
        f"{int(per_type_s['significant_after_holm'].sum())} of {len(per_type_s)} types; smallest difference "
        f"{per_type_s['difference'].min():.3f} "
        f"({per_type_s['violation_type'].iloc[int(per_type_s['difference'].to_numpy().argmin())]}). "
        + _source("outputs/tables/per_type_sampling.csv")
    )
    lines.append("")

    # Layers
    rows = [
        "L1",
        "L2",
        "L1+L2",
        "L3 (framework model at tau)",
        "framework",
        "framework, secondary rules downgraded",
        "isolation_forest",
        "ecod",
        "logistic_regression",
        "xgboost",
        "if_xgboost",
        "xgboost_integrated",
        "xgboost_no_kind",
    ]
    view = pd.DataFrame(
        {
            "detector": rows,
            "violation recall (95 % CI)": [
                _ci(main.loc[r], "violation_recall", "recall_ci_low", "recall_ci_high") for r in rows
            ],
            "entry precision": [main.loc[r, "entry_precision"] for r in rows],
            "entry F1": [main.loc[r, "entry_f1"] for r in rows],
            "FP per 1,000 negatives": [main.loc[r, "fp_per_1000_negatives"] for r in rows],
            "PR-AUC": [main.loc[r, "pr_auc"] if "pr_auc" in main.columns else float("nan") for r in rows],
        }
    )
    layer = table("per_layer_recall")
    types = table("per_type_recall")
    subtle = types[types["violation_type"].isin(SUBTLE)]
    subtle_view = subtle[["violation_type", "instances", "L1+L2", "xgboost", "xgboost_integrated", "framework"]].copy()
    subtle_view["framework 95 % CI"] = [
        f"{r.framework_ci_low:.3f}-{r.framework_ci_high:.3f}" for r in subtle.itertuples()
    ]
    lines += ["## Per-layer contributions and ablations", ""]
    if (t / "layer3_increment.csv").exists():
        inc = table("layer3_increment").set_index("measure")
        key = "Layer 3 incremental recall: violations Layers 1 + 2 miss"
        lines += [
            "**What Layer 3 adds** (exploratory presentation of the pre-registered detections). The integrated model "
            "takes the Layer 1 / Layer 2 findings as inputs, so its stand-alone recall (the row "
            '"L3 (framework model at tau)" below) re-counts violations the rules already catch. The evidence for '
            "Layer 3 is its recall on the violations the rules miss: "
            + _ci(inc.loc[key], "value", "ci_low", "ci_high")
            + ", and on the subtle types: "
            + _ci(inc.loc["framework recall, subtle types V24-V30"], "value", "ci_low", "ci_high")
            + ".",
            "",
            _md(table("layer3_increment").drop(columns="note")),
            "",
            _source("outputs/tables/layer3_increment.csv"),
            "",
        ]
    lines += [
        _md(view),
        "",
        _source("outputs/tables/main_metrics.csv", "outputs/figures/ablations.png", "outputs/figures/pr_curves.png"),
        "",
        "Recall by the layer each violation type targets:",
        "",
        _md(layer),
        "",
        _source("outputs/tables/per_layer_recall.csv", "outputs/figures/per_type_recall_by_layer.png"),
        "",
        "Subtle types (V24-V30, no deterministic rule by design):",
        "",
        _md(subtle_view),
        "",
        f"Mean framework recall over the subtle types: {subtle['framework'].mean():.3f}. "
        + _source("outputs/tables/per_type_recall.csv"),
        "",
    ]
    calib = table("calibration_test")
    lines += [
        "## Calibration (test replicates)",
        "",
        _md(calib, 5),
        "",
        _source("outputs/tables/calibration_test.csv", "outputs/figures/calibration.png"),
        "",
    ]

    # False positives
    clean = ev.get("clean_world", {})
    fp_cases = table("clean_fp_cases")
    drivers = fp_cases.groupby(["document_kind", "other_findings"]).size().reset_index(name="entries")
    drivers = drivers.sort_values("entries", ascending=False, kind="stable")
    artefacts = table("clean_fp_shap_features")
    lines += [
        "## False-positive burden",
        "",
        f"- Uninjected clean world, test split ({clean.get('entries', 0):,} entries): "
        f"{clean.get('framework_flags', 0)} framework flags = "
        f"{clean.get('framework_fp_per_1000', float('nan')):.2f} per 1,000 entries; decision "
        f"rules {clean.get('rule_flags', 0)}, Layer 3 {clean.get('l3_flags', 0)}. "
        + _source("outputs/tables/clean_false_positives.csv"),
        "- Injected test replicates: "
        + _ci(fw, "fp_per_1000_negatives", "fp_per_1000_negatives_ci_low", "fp_per_1000_negatives_ci_high", 2)
        + " "
        "false positives per 1,000 negative entries. " + _source("outputs/tables/main_metrics.csv"),
        "- Clean-world false positives by document kind and the non-flagging findings on the same entry:",
        "",
        _md(drivers),
        "",
        "- Features most often among the five largest positive SHAP contributions of those false positives:",
        "",
        _md(artefacts.head(8), 3),
        "",
        _source(
            "outputs/tables/clean_fp_cases.csv",
            "outputs/tables/clean_fp_shap_features.csv",
            "outputs/tables/error_false_positives.csv",
        ),
        "",
        *(
            [
                "- Pre-registered sensitivity (`docs/analysis_plan.md` §3; run after the first evaluation): each "
                "flagged checkpoint day counted as flagging every entry in it.",
                "",
                _md(
                    table("checkpoint_day_sensitivity")[
                        ["detector", "counting", "entry_precision", "entry_recall", "fp_per_1000_negatives"]
                    ]
                ),
                "",
                _source("outputs/tables/checkpoint_day_sensitivity.csv"),
                "",
            ]
            if (t / "checkpoint_day_sensitivity.csv").exists()
            else []
        ),
        "Natural findings on the recorded export (case studies; findings, never labels):",
        "",
        _md(table("natural_case_studies")),
        "",
        _source("outputs/tables/natural_case_studies.csv", "outputs/tables/tds03_interpretation_sensitivity.csv"),
        "",
    ]

    # Robustness
    if (t / "robustness.csv").exists():
        lines += [
            "## Robustness",
            "",
            _md(table("robustness")),
            "",
            _source("outputs/tables/robustness.csv", "outputs/figures/robustness.png"),
            "",
        ]
    if (t / "leave_one_type_out.csv").exists():
        loto = table("leave_one_type_out")
        lines += [
            "Leave-one-type-out (framework model trained without the type):",
            "",
            _md(loto),
            "",
            _source("outputs/tables/leave_one_type_out.csv"),
            "",
        ]

    # H2
    ex = _metrics(outputs, "explain")
    lines += [
        "## H2: transparent vs opaque outputs (RQ2)",
        "",
        "H2 is assessed on the artefact: no human participants took part. Both conditions are built from the "
        "same predictions on the 10 test replicates. Traceability, source coverage, explanation availability and "
        "uncertainty language are absent from the opaque output by its definition (entity and score only).",
        "",
        _md(table("rubric_scores")),
        "",
        f"- TreeSHAP check: largest |pred_contribs - shap.TreeExplainer| = "
        f"{ex.get('pred_contribs_vs_shap_max_abs_diff', float('nan')):.2e}.",
        _source(
            "outputs/tables/rubric_scores.csv",
            "outputs/tables/shap_stability.csv",
            "outputs/tables/shap_fidelity.csv",
            "outputs/figures/shap_beeswarm.png",
            "outputs/figures/shap_stability_heatmap.png",
            "outputs/figures/shap_fidelity.png",
        ),
        "",
    ]

    lines += _exploratory(t, table)
    lines += _alternatives(t, table)
    lines += _replication(t, table)

    # Leakage check
    lines += [
        "## Injection distinguishability",
        "",
        _md(table("distinguishability")),
        "",
        _source("outputs/tables/distinguishability.csv"),
        "",
    ]

    # Rules
    reg = table("rule_registry")
    current = reg.sort_values("version").drop_duplicates("rule_id", keep="last")
    not_testable = reg[~reg["testable_on_dataset"].astype(bool)][["rule_id", "version", "title", "testable_reason"]]
    status = current[current["verification"] != "verified"][["rule_id", "title", "verification", "severity"]]
    status = status.sort_values(["verification", "rule_id"], kind="stable")
    natural = table("layer1_natural_findings")
    decision = natural[
        natural["severity"].isin(["critical", "high"]) & natural["testable_on_dataset"].astype(bool)
    ].drop_duplicates("rule_id")
    silent = decision[decision["findings_full_export"] == 0]
    lines += [
        "## External validity of the rule results",
        "",
        f"- {len(silent)} of {len(decision)} testable Layer 1 decision rules have no finding on the recorded export "
        f"({', '.join(silent['rule_id'])}): the source system kept those invariants on every entry, so their recall "
        "measures injected breaks that a ledger from this system does not produce on its own. "
        + _source("outputs/tables/layer1_natural_findings.csv"),
        "",
    ]
    lines += [
        "## Rules not testable on the dataset",
        "",
        _md(not_testable),
        "",
        "## Rules with secondary, interpretive or unverified sources",
        "",
        _md(status),
        "",
        "Interpretive rules are low severity and never flag on their own; `secondary` identity checks keep their "
        'severity (`docs/decisions.md` D-12); the sensitivity row "framework, secondary rules downgraded" is above. '
        + _source("outputs/tables/rule_registry.csv", "docs/rule_sources.md"),
        "",
    ]

    # Runtime
    if timings:
        rt = pd.DataFrame({"step": list(timings), "seconds": list(timings.values())})
        lines += [
            "## Runtime",
            "",
            _md(rt, 1),
            "",
            _source("outputs/tables/runtime.csv", "outputs/figures/runtime.png"),
            "",
        ]
    return "\n".join(lines).rstrip() + "\n"
