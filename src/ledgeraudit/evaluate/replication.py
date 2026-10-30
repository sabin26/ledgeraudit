"""The `replicate` step (docs/analysis_plan.md §12 item 10; exploratory): the frozen framework on a second simulated
business. Its clean world and test replicates are built, featured and scored exactly as the first ledger's; only the
reference statistics come from the second ledger's own train months, and nothing is fitted on it.
"""

from __future__ import annotations

import logging
from collections.abc import Sequence
from typing import Any

import numpy as np
import pandas as pd
from matplotlib.ticker import PercentFormatter
from sklearn.metrics import roc_auc_score

from ledgeraudit import baseline as base
from ledgeraudit.baseline_sampling import sampling
from ledgeraudit.clean import burst_days
from ledgeraudit.config import derive_seed, with_overrides
from ledgeraudit.context import Context
from ledgeraudit.evaluate import exploratory as ex
from ledgeraudit.evaluate import slot_check
from ledgeraudit.evaluate.detectors import EvalWorld, violation_detected
from ledgeraudit.evaluate.errors import clean_burden
from ledgeraudit.evaluate.loading import load_clean_world, load_test_worlds
from ledgeraudit.evaluate.main import TYPE_DETECTORS
from ledgeraudit.evaluate.run import (
    Settings,
    calibration_table,
    detection_table,
    h1_verdict,
    per_type,
    sampling_comparison,
)
from ledgeraudit.inject import worlds
from ledgeraudit.inject.catalogue import SUBTLE
from ledgeraudit.inject.distinguish import artefact_features
from ledgeraudit.inject.pipeline import world_specs
from ledgeraudit.models.bundle import load_bundle
from ledgeraudit.parallel import Pool
from ledgeraudit.paths import models_dir, worlds_dir
from ledgeraudit.registry import load_registry
from ledgeraudit.report.figures import CATEGORICAL, INK_SECONDARY, new_figure, save_figure
from ledgeraudit.report.tables import write_table
from ledgeraudit.steps.injection import build_worlds, inject_inputs
from ledgeraudit.steps.modelling import world_features

log = logging.getLogger(__name__)
LABEL = "Exploratory replication (post hoc, not pre-registered): "
LEDGERS = ("first ledger", "second ledger")


def replication_context(ctx: Context) -> Context:
    """The second ledger: its own data, manifest and expected counts (config `replication`), a global seed derived
    under the key `replication`, and its intermediate files under outputs/work/replication/. Everything else,
    including every rule and injection setting, is the main configuration."""
    extra = ctx.cfg["replication"]
    overrides = {
        **extra,
        "seed": derive_seed(ctx.cfg.seed, "replication"),
        "paths": {**extra["paths"], "outputs_dir": str(ctx.work_dir / "replication")},
    }
    return Context(cfg=with_overrides(ctx.cfg, overrides), run=ctx.run)


def ledger_difference(
    first: Sequence[np.ndarray], second: Sequence[np.ndarray], resamples: int, seed: int, level: float = 0.95
) -> dict[str, float]:
    """Each ledger's mean over replicates of the unit mean, and the difference (second minus first), with
    percentile CIs from resampling the units within every replicate of both ledgers."""
    rng = np.random.default_rng(seed)
    a_groups, b_groups = [g for g in first if len(g)], [g for g in second if len(g)]

    def draw(groups: list[np.ndarray]) -> float:
        return float(np.mean([g[rng.integers(0, len(g), len(g))].mean() for g in groups]))

    a, b = np.empty(resamples), np.empty(resamples)
    for i in range(resamples):
        a[i], b[i] = draw(a_groups), draw(b_groups)
    q = [100 * (1 - level) / 2, 100 * (1 + level) / 2]
    point_a = float(np.mean([g.mean() for g in a_groups]))
    point_b = float(np.mean([g.mean() for g in b_groups]))
    (a_low, a_high), (b_low, b_high), (d_low, d_high) = (np.percentile(x, q) for x in (a, b, b - a))
    return {
        "first_ledger": point_a,
        "first_ci_low": float(a_low),
        "first_ci_high": float(a_high),
        "second_ledger": point_b,
        "second_ci_low": float(b_low),
        "second_ci_high": float(b_high),
        "difference": point_b - point_a,
        "difference_ci_low": float(d_low),
        "difference_ci_high": float(d_high),
    }


def _recall_groups(worlds: list[EvalWorld]) -> dict[str, list[np.ndarray]]:
    """Per replicate, the violation-level hit indicators behind each compared recall."""
    fw = [violation_detected(w, w.flags["framework"], uses_layer2=True) for w in worlds]
    rules = [violation_detected(w, w.flags["L1+L2"], uses_layer2=True) for w in worlds]
    subtle = [w.log["violation_type"].isin(SUBTLE).to_numpy() for w in worlds]
    pairs = list(zip(fw, rules, subtle, strict=True))
    return {
        "framework recall, all violations": [f.astype(float) for f in fw],
        "Layers 1 + 2 recall, all violations": [r.astype(float) for r in rules],
        "Layer 3 incremental recall: violations Layers 1 + 2 miss": [f[~r].astype(float) for f, r, _ in pairs],
        "framework recall, subtle types V24-V30": [f[s].astype(float) for f, _, s in pairs],
        "framework recall, rule-targeted types V01-V23": [f[~s].astype(float) for f, _, s in pairs],
    }


def _ledger_summary(name: str, c: Context, checks: pd.DataFrame) -> dict[str, Any]:
    raw = c.raw
    kinds = raw["parties"]["party_kind"].value_counts()
    sizes = c.splits["split"].value_counts()
    return {
        "ledger": name,
        "journal_entries": len(raw["journal_entries"]),
        "burst_days_removed": len(burst_days(raw)),
        "clean_entries": len(c.clean["journal_entries"]),
        "train_entries": int(sizes.get("train", 0)),
        "validation_entries": int(sizes.get("validation", 0)),
        "test_entries": int(sizes.get("test", 0)),
        "sales_invoices": len(raw["sales_invoices"]),
        "items": len(raw["items"]),
        "customers": int(kinds.get("CUSTOMER", 0)),
        "suppliers": int(kinds.get("SUPPLIER", 0)),
        "baseline_checks_passed": f"{int(checks['passed'].sum())} of {len(checks)}",
    }


def _entry_level(
    ctx: Context,
    first: list[EvalWorld],
    second_detection: pd.DataFrame,
    second: list[EvalWorld],
    clean: tuple[EvalWorld, EvalWorld],
) -> list[dict[str, Any]]:
    """Entry-level measures of the framework on both ledgers (point values; each ledger's CI where it has one)."""

    def framework_row(detection: pd.DataFrame) -> dict[str, Any]:
        return {str(k): v for k, v in detection[detection["detector"] == "framework"].iloc[0].items()}

    main = framework_row(pd.read_csv(ctx.tables_dir / "main_metrics.csv"))
    rep = framework_row(second_detection)
    rows = []
    for label, column in (
        ("framework entry precision", "entry_precision"),
        ("framework false positives per 1,000 negative entries", "fp_per_1000_negatives"),
        ("framework PR-AUC (review order)", "pr_auc"),
    ):
        rows.append(
            {
                "measure": label,
                "first_ledger": float(main[column]),
                "first_ci_low": float(main[f"{column}_ci_low"]),
                "first_ci_high": float(main[f"{column}_ci_high"]),
                "second_ledger": float(rep[column]),
                "second_ci_low": float(rep[f"{column}_ci_low"]),
                "second_ci_high": float(rep[f"{column}_ci_high"]),
            }
        )
    calib = [calibration_table(w)[0].set_index("model").loc["xgboost_integrated", "ece"] for w in (first, second)]
    rows.append(
        {"measure": "framework model ECE (calibrated probability)", "first_ledger": calib[0], "second_ledger": calib[1]}
    )
    rows.append(
        {
            "measure": "clean world: framework flags per 1,000 test entries",
            "first_ledger": float(1000 * clean[0].flags["framework"].mean()),
            "second_ledger": float(1000 * clean[1].flags["framework"].mean()),
        }
    )
    return rows


NEIGHBOUR_GAPS = ("seconds_since_prev", "seconds_since_next", "uuid_ms_gap_prev", "uuid_ms_gap_next")


def neighbour_gaps(c: Context, ledger: str, min_new: int = 5) -> pd.DataFrame:
    """New injected entries against recorded ones of the same document kind in test replicate 1, on each column
    that measures the distance to the neighbouring vouchers: medians and the ROC-AUC of the column alone (0.5 = no
    difference, below 0.5 = new entries sit closer to their neighbours). The rows the distinguishability test
    uses: the test split and the new entries, without the recorded entries an injection changed."""
    directory = worlds_dir(c) / "test-r01"
    tables = worlds.load_tables(c.tagged, directory)
    new = set(worlds.load_frame(directory, "new_entries")["entry_id"])
    changed = set(worlds.load_frame(directory, "labels")["entry_id"]) - new
    split = c.splits
    lines = c.tagged["journal_lines"]
    vocabulary = set(lines.loc[lines["entry_id"].isin(c.train_entries), "description"])
    feats = artefact_features(tables, set(split.loc[split["split"] == "test", "entry_id"]) | new, vocabulary)
    feats = feats[~feats["entry_id"].isin(changed)]
    return gap_rows(feats.assign(new=feats["entry_id"].isin(new)), ledger, min_new)


def gap_rows(feats: pd.DataFrame, ledger: str, min_new: int = 5) -> pd.DataFrame:
    """Per document kind with at least `min_new` new entries (column `new`), each neighbour-gap column."""
    rows = []
    for kind, group in feats.groupby("document_kind"):
        if group["new"].sum() < min_new:
            continue
        for column in NEIGHBOUR_GAPS:
            rows.append(
                {
                    "ledger": ledger,
                    "document_kind": kind,
                    "column": column,
                    "new_entries": int(group["new"].sum()),
                    "recorded_entries": int((~group["new"]).sum()),
                    "median_new": float(group.loc[group["new"], column].median()),
                    "median_recorded": float(group.loc[~group["new"], column].median()),
                    "auc_new_vs_recorded": float(roc_auc_score(group["new"], group[column])),
                }
            )
    return pd.DataFrame(rows)


def _figure(types: pd.DataFrame, ctx: Context) -> None:
    fig, ax = new_figure(10, 3.8)
    x = np.arange(len(types))
    for k, (name, offset) in enumerate(zip(LEDGERS, (-0.18, 0.18), strict=True)):
        column = name.replace(" ", "_")
        value = types[f"{column}_recall"]
        ax.bar(x + offset, value, width=0.36, color=CATEGORICAL[k], label=name)
        ax.errorbar(
            x + offset,
            value,
            yerr=[value - types[f"{column}_ci_low"], types[f"{column}_ci_high"] - value],
            fmt="none",
            ecolor=INK_SECONDARY,
            elinewidth=0.8,
            capsize=1.5,
        )
    ax.set_xticks(x, types["violation_type"], rotation=90)
    ax.yaxis.set_major_formatter(PercentFormatter(1.0))
    ax.set_ylim(0, 1.05)
    ax.legend(ncols=2, loc="lower left")
    ax.set_title("Framework recall per violation type: first vs second simulated business (95 % CI)", loc="left")
    save_figure(
        fig,
        ctx.figures_dir,
        "replication_per_type",
        LABEL + "framework recall per violation type on the first ledger and on a second, independently simulated "
        "business scored by the frozen framework. Source: hybrid datasets (two simulated SME ledgers + injected "
        "violations), 10 test replicates each.",
        ctx.run.figures_dir(),
    )


def run(ctx: Context) -> None:
    rep = replication_context(ctx)
    registry = load_registry()
    # The first ledger's trained models, calibration and thresholds, unchanged.
    bundle = load_bundle(models_dir(ctx))
    tax, ev = ctx.cfg["tax"], ctx.cfg["evaluation"]
    out = ctx.tables_dir

    checks = base.run_checks(rep.raw, tax["vat_rate_bp"], tax["rent_tds_rate_bp"])
    write_table(
        checks, out, "replication_baseline_checks", LABEL + "the baseline checks on the second ledger's raw export"
    )
    first_checks = pd.read_csv(out / "baseline_checks.csv")
    data = pd.DataFrame(
        [_ledger_summary(n, c, k) for n, c, k in zip(LEDGERS, (ctx, rep), (first_checks, checks), strict=True)]
    )
    write_table(data, out, "replication_data", LABEL + "the two simulated ledgers (one export each)")
    log.info("replicate: %s", data.to_dict("records")[1])

    specs = [s for s in world_specs(rep.cfg) if s.split in ("none", "test")]
    for spec in specs:
        ctx.run.seeds[f"replication/world/{spec.name}"] = spec.seed
    ctx.run.write_seeds()
    _logs, _timings, distinguish = build_worlds(rep, specs, inject_inputs(rep))
    world_features(rep, specs)
    write_table(
        pd.DataFrame(distinguish),
        out,
        "replication_distinguishability",
        LABEL + "distinguishability of injected entries in the second ledger's first test replicate "
        "(cross-validated ROC-AUC on artefact columns, chance = 0.5)",
        digits=3,
    )
    write_table(
        pd.concat([neighbour_gaps(c, n) for n, c in zip(LEDGERS, (ctx, rep), strict=True)], ignore_index=True),
        out,
        "replication_neighbour_gaps",
        LABEL + "distance of new injected entries to their neighbouring vouchers against recorded entries of the "
        "same kind, test replicate 1 of each ledger (ROC-AUC of the column alone; below 0.5 = closer)",
        digits=3,
    )
    first_distinguish = pd.read_csv(out / "distinguishability.csv")
    pre = {
        name: frame[(frame["world"] == "test-r01") & (frame["comparison"] == "new injected entries only")]
        .iloc[0]
        .to_dict()
        for name, frame in zip(LEDGERS, (first_distinguish, pd.DataFrame(distinguish)), strict=True)
    }
    slots, slot_gaps = slot_check.run(
        list(zip(LEDGERS, (ctx, rep), strict=True)),
        registry,
        bundle,
        pre,
        int(ev["bootstrap_resamples"]),
        ctx.run.seed("replication", "slot check"),
    )
    write_table(
        slots,
        out,
        "slot_check",
        LABEL + "the pre-registered slot rule against slots matched to recorded gaps (docs/decisions.md D-75): the "
        "ten test replicates of each ledger rebuilt with the same injector draws and scored by the frozen framework",
        digits=3,
    )
    write_table(
        slot_gaps,
        out,
        "slot_check_gaps",
        LABEL + "neighbour gaps of new injected entries under the matched slot rule, test replicate 1 of each ledger "
        "(as replication_neighbour_gaps)",
        digits=3,
    )
    write_table(
        slot_check.pace(list(zip(LEDGERS, (ctx, rep), strict=True))),
        out,
        "slot_check_pace",
        LABEL + "recording pace: median seconds to the previous voucher of recorded entries by BS month and document "
        "kind, outside burst days",
        digits=3,
    )

    per_month = sampling.attribute_sample_size(
        float(ev["sampling"]["confidence"]), float(ev["sampling"]["tolerable_rate"])
    )
    settings = Settings(
        int(ev["bootstrap_resamples"]),
        ctx.run.seed("replication", "evaluation"),
        per_month,
        int(ev["sampling"]["repetitions"]),
    )
    second, amounts = load_test_worlds(rep, registry, bundle, reuse_scores=False)
    with Pool(ctx.cfg.n_jobs) as pool:
        settings.pool = pool
        detection, detected = detection_table(second, settings)
        types = per_type(second, detected, TYPE_DETECTORS, settings)
    settings.pool = None
    comparison, _comparison_json, _detail = sampling_comparison(second, amounts, settings, detected["framework"])
    verdict = h1_verdict(detection, comparison)
    increment = ex.layer3_increment(second, detected, settings)
    second_clean = load_clean_world(rep, registry, bundle, reuse_scores=False)
    burden, burden_json = clean_burden(second_clean, registry, bundle.tau)
    write_table(
        detection,
        out,
        "replication_main_metrics",
        LABEL + "second ledger, 10 test replicates scored by the frozen framework: violation-level recall and "
        "entry-level metrics per detector, mean over replicates with 95 % replicate-stratified bootstrap CI",
        digits=4,
    )
    write_table(
        comparison,
        out,
        "replication_sampling_comparison",
        LABEL + "second ledger: framework vs NSA 530 periodic sampling at equal review effort",
        digits=4,
    )
    write_table(
        increment,
        out,
        "replication_layer3_increment",
        LABEL + "second ledger: what Layer 3 adds to Layers 1 + 2",
        digits=4,
    )
    write_table(
        burden,
        out,
        "replication_clean_false_positives",
        LABEL + "second ledger's uninjected clean world, test split: framework flags (all false positives) by driver",
        digits=3,
    )

    # The first ledger's test replicates and clean world, from the scores the `evaluate` step stored.
    first, _ = load_test_worlds(ctx, registry, bundle)
    first_clean = load_clean_world(ctx, registry, bundle)
    groups = (_recall_groups(first), _recall_groups(second))
    rows = []
    for k, measure in enumerate(groups[0]):
        stat = ledger_difference(
            groups[0][measure], groups[1][measure], settings.resamples, ctx.run.seed("replication", "difference", k)
        )
        rows.append({"measure": measure} | stat)
    rows += _entry_level(ctx, first, detection, second, (first_clean, second_clean))
    summary = pd.DataFrame(rows)
    write_table(
        summary,
        out,
        "replication_comparison",
        LABEL + "the frozen framework on the first and the second simulated ledger: means over 10 test replicates with "
        "95 % CIs; for recall, the difference (second minus first) with a CI from resampling units within every "
        "replicate of both ledgers (a CI including 0 = no detectable change)",
        digits=4,
    )

    first_types = pd.read_csv(out / "per_type_recall.csv").set_index("violation_type")
    second_types = types.set_index("violation_type")
    by_type = pd.DataFrame(
        {
            "violation_type": first_types.index,
            "target_layer": first_types["target_layer"].to_numpy(),
            "first_ledger_recall": first_types["framework"].to_numpy(),
            "first_ledger_ci_low": first_types["framework_ci_low"].to_numpy(),
            "first_ledger_ci_high": first_types["framework_ci_high"].to_numpy(),
            "second_ledger_instances": second_types["instances"].reindex(first_types.index).to_numpy(),
            "second_ledger_recall": second_types["framework"].reindex(first_types.index).to_numpy(),
            "second_ledger_ci_low": second_types["framework_ci_low"].reindex(first_types.index).to_numpy(),
            "second_ledger_ci_high": second_types["framework_ci_high"].reindex(first_types.index).to_numpy(),
        }
    )
    write_table(
        by_type,
        out,
        "replication_per_type",
        LABEL + "framework recall per violation type on both ledgers (95 % CI)",
        digits=3,
    )
    _figure(by_type, ctx)

    h1 = pd.DataFrame(
        [
            {"condition": "(i) framework recall above 0.70", "met": verdict["condition_i_recall_above_0.70"]},
            {
                "condition": "(ii) every equal-effort difference CI above 0",
                "met": verdict["condition_ii_beats_sampling_at_equal_effort"],
            },
            {"condition": "H1 verdict on the second ledger", "met": verdict["verdict"]},
        ]
    )
    write_table(h1, out, "replication_h1", LABEL + "H1's two conditions (analysis plan §7) read on the second ledger")
    ctx.run.write_metrics(
        "replication",
        {
            "manifest": str(rep.cfg.manifest),
            "seed": rep.cfg.seed,
            "bundle_sha256": bundle.digest,
            "data": data.to_dict("records"),
            "h1": verdict,
            "comparison": summary.to_dict("records"),
            "clean_world": burden_json,
        },
    )
