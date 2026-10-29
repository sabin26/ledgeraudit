"""The `evaluate` step: test-world evaluation, sampling baseline, H1, ablations, exploratory analyses, robustness and
error analysis."""

from __future__ import annotations

import json
import logging
from typing import Any

import numpy as np
import pandas as pd

from ledgeraudit.baseline_sampling import sampling
from ledgeraudit.context import Context
from ledgeraudit.evaluate import exploratory as ex
from ledgeraudit.evaluate import robustness as rb
from ledgeraudit.evaluate.detectors import EvalWorld
from ledgeraudit.evaluate.errors import clean_burden, error_analysis
from ledgeraudit.evaluate.loading import load_clean_world, load_test_worlds, save_scores
from ledgeraudit.evaluate.run import (
    Settings,
    by_group,
    calibration_table,
    detection_table,
    h1_verdict,
    per_type,
    per_type_sampling,
    sampling_comparison,
)
from ledgeraudit.models.bundle import ModelBundle, load_bundle
from ledgeraudit.models.data import align, load_features
from ledgeraudit.parallel import Pool
from ledgeraudit.paths import features_dir, models_dir
from ledgeraudit.registry import Rule, load_registry
from ledgeraudit.report import evaluation_figures as figs
from ledgeraudit.report.tables import write_table

log = logging.getLogger(__name__)
TYPE_DETECTORS = (
    "L1",
    "L2",
    "L1+L2",
    "isolation_forest",
    "ecod",
    "logistic_regression",
    "xgboost",
    "xgboost_integrated",
    "L3 (framework model at tau)",
    "framework",
)


def run(ctx: Context) -> None:
    registry = load_registry()
    bundle = load_bundle(models_dir(ctx))
    ev = ctx.cfg["evaluation"]
    per_month = sampling.attribute_sample_size(
        float(ev["sampling"]["confidence"]), float(ev["sampling"]["tolerable_rate"])
    )
    settings = Settings(
        int(ev["bootstrap_resamples"]),
        ctx.run.seed("evaluation"),
        per_month,
        int(ev["sampling"]["repetitions"]),
    )
    worlds, amounts = load_test_worlds(ctx, registry, bundle, reuse_scores=False)
    log.info("evaluate: %d test replicates scored; bootstrap CIs in %d workers", len(worlds), ctx.cfg.n_jobs)
    with Pool(ctx.cfg.n_jobs) as pool:
        settings.pool = pool
        detection, detected = detection_table(worlds, settings)
        types = per_type(worlds, detected, TYPE_DETECTORS, settings)
        groups = {column: by_group(worlds, column, settings) for column in ("branch_code", "document_kind")}
    settings.pool = None
    write_table(
        detection,
        ctx.tables_dir,
        "main_metrics",
        "Test replicates (10): violation-level recall and entry-level metrics per detector, mean over replicates "
        f"with 95 % replicate-stratified bootstrap CI ({int(ev['bootstrap_resamples']):,} resamples)",
        digits=4,
    )
    write_table(
        types,
        ctx.tables_dir,
        "per_type_recall",
        "Test replicates: violation recall per type and detector (framework with 95 % CI)",
        digits=3,
    )
    layers = types.groupby("target_layer")[list(TYPE_DETECTORS)].mean().reset_index()
    write_table(
        layers,
        ctx.tables_dir,
        "per_layer_recall",
        "Test replicates: mean recall per target layer and detector",
        digits=3,
    )
    for column, name in (
        ("branch_code", "per_branch_metrics"),
        ("document_kind", "per_document_kind_metrics"),
    ):
        write_table(
            groups[column],
            ctx.tables_dir,
            name,
            f"Test replicates: framework entry-level recall and precision by {column.replace('_', ' ')}",
            digits=3,
        )
    log.info("evaluate: sampling baseline (%d repetitions per design and replicate)", settings.reps)
    comparison, _comparison_json, detail = sampling_comparison(worlds, amounts, settings, detected["framework"])
    write_table(
        comparison,
        ctx.tables_dir,
        "sampling_comparison",
        f"Framework vs NSA 530 periodic sampling at equal review effort (attribute and monetary-unit, "
        f"{int(ev['sampling']['repetitions']):,} repetitions each; every sampled violation counted as found)",
        digits=4,
    )
    detail.to_parquet(ctx.work_dir / "sampling_detail.parquet", index=False)
    type_cmp = per_type_sampling(detail, settings)
    write_table(
        type_cmp,
        ctx.tables_dir,
        "per_type_sampling",
        "Per type: framework at its operating point vs attribute sampling at the same effort, one-sided "
        "bootstrap p and Holm correction over 30 types",
        digits=4,
    )
    verdict = h1_verdict(detection, comparison)
    derivation = sampling.derivation(float(ev["sampling"]["confidence"]), float(ev["sampling"]["tolerable_rate"]))
    calib, diagrams = calibration_table(worlds)
    write_table(
        calib,
        ctx.tables_dir,
        "calibration_test",
        "Test replicates: Brier score and ECE of calibrated models",
        digits=5,
    )
    clean = load_clean_world(ctx, registry, bundle, reuse_scores=False)
    save_scores(ctx, [*worlds, clean], bundle)
    burden, burden_json = clean_burden(clean, registry, bundle.tau)
    write_table(
        burden,
        ctx.tables_dir,
        "clean_false_positives",
        "Uninjected clean world, test split: framework flags (all false positives), and the findings of every rule "
        "and of Layer 3 on the same entries; rules that do not flag on their own are reported, not flagged",
        digits=3,
    )
    train_frame = load_features(features_dir(ctx), "train")
    train_frame = train_frame[train_frame["split"] == "train"]
    columns = list(bundle.framework.columns)
    fp, fn = error_analysis(worlds, train_frame, columns, int(ev["top_errors"]))
    write_table(
        fp,
        ctx.tables_dir,
        "error_false_positives",
        "Test replicates: the 20 highest-ranked distinct false-positive entries (pooled; replicates_flagged = number "
        "of the 10 replicates in which the same recorded entry is a false positive); explanation = features furthest "
        "from their train median in IQR units",
        digits=4,
    )
    write_table(
        fn,
        ctx.tables_dir,
        "error_false_negatives",
        "Test replicates: the 20 missed violations with the lowest framework-model probability (the touched entry "
        "with the highest probability); explanation = features furthest from their train median in IQR units",
        digits=4,
    )
    figs.per_type_heatmap(types, list(TYPE_DETECTORS), ctx)
    figs.pr_curves(worlds, ctx)
    figs.calibration_curves(diagrams, ctx)
    figs.sampling_figure(detail, comparison, ctx)
    figs.recall_at_k_curve(worlds, amounts, settings, ctx)
    figs.ablation_figure(detection, types, ctx)
    log.info("evaluate: pre-registered analyses written; exploratory analyses next")
    ctx.run.write_metrics(
        "exploratory", _exploratory(ctx, registry, bundle, worlds, amounts, detection, detected, clean, settings)
    )
    log.info("evaluate: robustness")
    robust = rb.run(ctx, registry, bundle)
    ctx.run.write_metrics(
        "evaluate",
        {
            "h1": verdict,
            "sampling_derivation": derivation,
            "detection": detection.to_dict("records"),
            "per_type_framework": types[
                ["violation_type", "framework", "framework_ci_low", "framework_ci_high"]
            ].to_dict("records"),
            "calibration": calib.to_dict("records"),
            "clean_world": burden_json,
            "robustness": robust,
            "framework_threshold": bundle.framework_threshold.__dict__,
        },
    )
    (ctx.outputs / "h1_verdict.json").write_text(json.dumps(verdict, indent=2, default=float) + "\n", encoding="utf-8")


def _exploratory(
    ctx: Context,
    registry: dict[str, Rule],
    bundle: ModelBundle,
    worlds: list[EvalWorld],
    amounts: list[pd.DataFrame],
    detection: pd.DataFrame,
    detected: dict[str, list[np.ndarray]],
    clean: EvalWorld,
    settings: Settings,
) -> dict[str, Any]:
    """Analyses added after the test evaluation (docs/analysis_plan.md §11-§12); none changes a reported number."""
    label = ex.LABEL
    out = ctx.tables_dir
    tables: dict[str, pd.DataFrame] = {}
    tables["layer3_increment"] = ex.layer3_increment(worlds, detected, settings)
    write_table(
        tables["layer3_increment"],
        out,
        "layer3_increment",
        label + f"what Layer 3 adds to Layers 1 + 2, from the pre-registered detections on the {len(worlds)} test "
        "replicates "
        "(mean over replicates, 95 % replicate-stratified bootstrap CI)",
        digits=4,
    )
    tables["checkpoint_day_sensitivity"] = ex.checkpoint_day_sensitivity(worlds, settings)
    write_table(
        tables["checkpoint_day_sensitivity"],
        out,
        "checkpoint_day_sensitivity",
        "Pre-registered sensitivity (docs/analysis_plan.md §3), run after the first evaluation: entry-level metrics "
        "when each flagged checkpoint day counts as flagging every entry in it, against the main analysis",
        digits=4,
    )
    log.info("evaluate: journal-entry testing baseline")
    tables["je_testing_comparison"] = ex.je_testing_comparison(worlds, amounts, detected["framework"], settings)
    write_table(
        tables["je_testing_comparison"],
        out,
        "je_testing_comparison",
        label + "framework vs risk-based journal-entry testing (NSA 240) at equal review effort: entries flagged by "
        f"L2-JE-01 first, then by its risk score, ties in random order ({settings.reps:,} repetitions per replicate)",
        digits=4,
    )
    tables["cluster_bootstrap_ci"] = ex.cluster_bootstrap(
        worlds,
        detected,
        ("L1+L2", "L3 (framework model at tau)", "framework"),
        detection,
        settings.resamples,
        ctx.run.seed("exploratory", "cluster"),
    )
    write_table(
        tables["cluster_bootstrap_ci"],
        out,
        "cluster_bootstrap_ci",
        label + "violation recall with a two-way cluster bootstrap over the test replicates and the business days of "
        "their shared base ledger, against the pre-registered replicate-stratified CI",
        digits=4,
    )
    raw = [bundle.framework.score(align(w.frame, bundle.train_columns)) for w in worlds]
    tables["ranking_ties"] = ex.tie_sensitivity(worlds, raw, amounts, bundle.tau, settings)
    write_table(
        tables["ranking_ties"],
        out,
        "ranking_ties",
        label + "resolution of the calibrated (isotonic) probabilities on the test replicates, and recall@k at "
        "sampling's effort when ties in the review order are broken by entry order, the uncalibrated score or at "
        "random",
        digits=4,
    )
    log.info("evaluate: variants of the framework model")
    columns = list(bundle.train_columns)
    frames = {}
    for split_name in ("train", "validation"):
        frame = load_features(features_dir(ctx), split_name)
        frames[split_name] = align(frame[frame["split"] == split_name], columns)
    models_cfg = ctx.cfg["models"]
    tables["model_variants"] = ex.variant_table(
        worlds,
        clean,
        bundle,
        frames["train"],
        frames["validation"],
        registry,
        models_cfg["xgboost"],
        float(models_cfg["review_capacity_share"]),
        ctx.cfg.seed,
        ctx.cfg.n_jobs,
        settings,
    )
    write_table(
        tables["model_variants"],
        out,
        "model_variants",
        label + "the framework with variants of its Layer 3 model (main hyperparameters; calibration and tau fitted "
        f"on validation), on the {len(worlds)} test replicates and the uninjected clean world",
        digits=4,
    )
    return {name: table.to_dict("records") for name, table in tables.items()}
