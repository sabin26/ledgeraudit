"""The `evaluate` step: test-world evaluation, sampling baseline, H1, ablations, robustness, error analysis."""

from __future__ import annotations

import json
import logging
import pickle
from collections.abc import Callable
from typing import Any

import numpy as np
import pandas as pd

from ledgeraudit.baseline_sampling import sampling
from ledgeraudit.config import derive_seed
from ledgeraudit.context import Context
from ledgeraudit.evaluate import exploratory as ex
from ledgeraudit.evaluate import robustness as rb
from ledgeraudit.evaluate.detectors import (
    EvalWorld,
    decision_rules,
    score_world,
    segment_entries,
    violation_detected,
)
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
from ledgeraudit.inject import worlds as worlds_mod
from ledgeraudit.models.data import align, load_features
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


def _test_worlds(
    ctx: Context, registry: dict[str, Rule], trained: dict[str, Any]
) -> tuple[list[EvalWorld], list[pd.DataFrame]]:
    from ledgeraudit.steps import features_dir, world_specs, worlds_dir

    out, amounts = [], []
    for spec in world_specs(ctx):
        if spec.split != "test":
            continue
        directory = worlds_dir(ctx) / spec.name
        frame = load_features(features_dir(ctx), spec.name)
        frame = frame[frame["split"] == "test"]
        log_frame = worlds_mod.load_frame(directory, "injection_log")
        log_frame = log_frame[log_frame["split"] == "test"].reset_index(drop=True)
        seg, days = segment_entries(worlds_mod.load_frame(directory, "findings"))
        tables = worlds_mod.load_tables(ctx.tagged, directory)
        je = tables["journal_entries"].set_index("entry_id")
        paisa = je.loc[frame.index, "debit_total"].to_numpy(dtype="int64")
        world = EvalWorld(spec.name, spec.replicate, frame, log_frame, seg, days, amount_paisa=paisa)
        score_world(world, trained, registry)
        out.append(world)
        amounts.append(
            pd.DataFrame(
                {
                    "entry_id": frame.index,
                    "month": frame["fy_month_meta"].to_numpy(),
                    "amount": paisa,
                }
            )
        )
    return out, amounts


def _clean_world(ctx: Context, registry: dict[str, Rule], trained: dict[str, Any]) -> EvalWorld:
    from ledgeraudit.steps import features_dir, worlds_dir

    frame = load_features(features_dir(ctx), "clean")
    frame = frame[frame["split"] == "test"]
    seg, days = segment_entries(worlds_mod.load_frame(worlds_dir(ctx) / "clean", "findings"))
    empty = pd.DataFrame(
        {
            "violation_type": pd.Series(dtype="str"),
            "entries": pd.Series(dtype="object"),
            "target_layer": pd.Series(dtype="str"),
        }
    )
    je = ctx.tagged["journal_entries"].set_index("entry_id")
    paisa = je.loc[frame.index, "debit_total"].to_numpy(dtype="int64")
    world = EvalWorld("clean", 0, frame, empty, seg, days, amount_paisa=paisa)
    score_world(world, trained, registry)
    return world


def clean_burden(world: EvalWorld, registry: dict[str, Rule], tau: float) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Flags on the uninjected test split: every one is a false positive. Drivers by rule and by Layer 3."""
    n = len(world.frame)
    l1, l2 = decision_rules(registry)
    rows = [
        {"driver": "any (framework flag)", "flags_on_its_own": True, "entries": int(world.flags["framework"].sum())}
    ]
    for rule_id in sorted(registry):
        col = f"flag_{rule_id}"
        if col in world.frame:
            count = int((world.frame[col].fillna(0) > 0).sum())
            if count:
                rows.append({"driver": rule_id, "flags_on_its_own": rule_id in l1 + l2, "entries": count})
    rows.append(
        {
            "driver": "Layer 3 probability >= tau (framework model)",
            "flags_on_its_own": True,
            "entries": int((world.scores["xgboost_integrated"] >= tau).sum()),
        }
    )
    table = pd.DataFrame(rows)
    table["per_1000_entries"] = 1000 * table["entries"] / n
    return table, {
        "entries": n,
        "framework_flags": int(world.flags["framework"].sum()),
        "framework_fp_per_1000": float(1000 * world.flags["framework"].mean()),
        "rule_flags": int(world.flags["L1+L2"].sum()),
        "l3_flags": int((world.scores["xgboost_integrated"] >= tau).sum()),
    }


def error_analysis(
    worlds: list[EvalWorld], train_frame: pd.DataFrame, columns: list[str], top: int
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """The highest-ranked false positives and the lowest-scored missed violations, each with the facts that
    explain it: the rules that fired, the probability, and the features furthest from their train median."""
    med = train_frame[columns].median()
    iqr = (train_frame[columns].quantile(0.75) - train_frame[columns].quantile(0.25)).replace(0, np.nan)

    def deviations(row: pd.Series) -> str:
        # A flag column absent from a world means the flag never fired there.
        values = row.reindex(columns).astype(float)
        values[[c for c in columns if c.startswith("flag_") and c not in row.index]] = 0.0
        # Every test entry lies in fiscal months 10-12, outside the train months, so fy_month says nothing
        # about the entry itself.
        z = ((values - med) / iqr).abs().drop("fy_month", errors="ignore").dropna()
        z = z.sort_values(ascending=False).head(3)
        return "; ".join(f"{c}={values[c]:.4g} (train median {med[c]:.4g})" for c in z.index)

    fps, fns = [], []
    for w in worlds:
        flag_cols = [c for c in w.frame.columns if c.startswith("flag_L")]
        neg = (w.y == 0) & w.flags["framework"]
        for idx in np.flatnonzero(neg):
            row = w.frame.iloc[idx]
            fired = [c[5:] for c in flag_cols if row[c] > 0]
            fps.append(
                {
                    "world": w.name,
                    "entry_id": str(w.frame.index.to_numpy()[idx]),
                    "document_kind": row["document_kind"],
                    "score": float(w.rank_score[idx]) if w.rank_score is not None else float("nan"),
                    "probability": float(w.scores["xgboost_integrated"][idx]),
                    "rules_fired": ", ".join(fired) or "none",
                    "explanation": deviations(row),
                }
            )
        hits = violation_detected(w, w.flags["framework"], uses_layer2=True)
        p_of = dict(zip(w.frame.index, w.scores["xgboost_integrated"], strict=True))
        for i in np.flatnonzero(~hits):
            item = w.log.iloc[i]
            entries = [e for e in item["entries"] if e in p_of]
            best = max(entries, key=lambda e: p_of[e]) if entries else ""
            best_row = w.frame.loc[w.frame.index == best].iloc[0] if best else None
            fns.append(
                {
                    "world": w.name,
                    "injection_id": item["injection_id"],
                    "violation_type": item["violation_type"],
                    "variant": item["variant"],
                    "entry_id": best,
                    "probability": float(p_of[best]) if best else float("nan"),
                    "explanation": deviations(best_row) if best_row is not None else "entry not in the test population",
                }
            )
    # A recorded entry is a false positive in every replicate that flags it: list it once, with the count.
    fp = pd.DataFrame(fps)
    replicates = fp.groupby("entry_id")["world"].transform("nunique")
    fp = fp.assign(replicates_flagged=replicates).sort_values(
        ["score", "world"], ascending=[False, True], kind="stable"
    )
    fp = fp.drop_duplicates("entry_id").head(top)
    fn = pd.DataFrame(fns)
    fn = fn.sort_values("probability", kind="stable").head(top) if len(fn) else fn
    return fp, fn


def run(ctx: Context) -> None:
    from ledgeraudit.steps import features_dir, models_dir

    registry = load_registry()
    with open(models_dir(ctx) / "trained.pkl", "rb") as handle:
        trained = pickle.load(handle)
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
    worlds, amounts = _test_worlds(ctx, registry, trained)
    log.info("evaluate: %d test replicates scored; detection metrics", len(worlds))
    detection, detected = detection_table(worlds, settings)
    write_table(
        detection,
        ctx.tables_dir,
        "main_metrics",
        "Test replicates (10): violation-level recall and entry-level metrics per detector, mean over replicates "
        f"with 95 % replicate-stratified bootstrap CI ({int(ev['bootstrap_resamples']):,} resamples)",
        digits=4,
    )
    types = per_type(worlds, detected, TYPE_DETECTORS, settings)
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
            by_group(worlds, column, settings),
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
    clean = _clean_world(ctx, registry, trained)
    burden, burden_json = clean_burden(clean, registry, trained["framework_threshold"].value)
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
    columns = list(trained["models"]["xgboost_integrated"].columns)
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
        "exploratory", _exploratory(ctx, registry, trained, worlds, amounts, detection, detected, clean, settings)
    )
    log.info("evaluate: robustness")
    robust = robustness(ctx, registry, trained)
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
            "framework_threshold": trained["framework_threshold"].__dict__,
        },
    )
    (ctx.outputs / "h1_verdict.json").write_text(json.dumps(verdict, indent=2, default=float) + "\n", encoding="utf-8")


def _exploratory(
    ctx: Context,
    registry: dict[str, Rule],
    trained: dict[str, Any],
    worlds: list[EvalWorld],
    amounts: list[pd.DataFrame],
    detection: pd.DataFrame,
    detected: dict[str, list[np.ndarray]],
    clean: EvalWorld,
    settings: Settings,
) -> dict[str, Any]:
    """Analyses added after the test evaluation (docs/analysis_plan.md §11-§12); none changes a reported number."""
    from ledgeraudit.steps import features_dir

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
    framework = trained["models"]["xgboost_integrated"]
    raw = [framework.score(align(w.frame, trained["train_columns"])) for w in worlds]
    tau = float(trained["framework_threshold"].value)
    tables["ranking_ties"] = ex.tie_sensitivity(worlds, raw, amounts, tau, settings)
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
    columns = list(trained["train_columns"])
    frames = {}
    for split_name in ("train", "validation"):
        frame = load_features(features_dir(ctx), split_name)
        frames[split_name] = align(frame[frame["split"] == split_name], columns)
    models_cfg = ctx.cfg["models"]
    tables["model_variants"] = ex.variant_table(
        worlds,
        clean,
        trained,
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


def _has_type(vtype: str) -> Callable[[pd.DataFrame], pd.Series]:
    def drop(frame: pd.DataFrame) -> pd.Series:
        return frame["violation_types"].str.contains(vtype, regex=False)

    return drop


def robustness(ctx: Context, registry: dict[str, Rule], trained: dict[str, Any]) -> dict[str, Any]:
    from ledgeraudit import clean
    from ledgeraudit.features.build import build_reference
    from ledgeraudit.inject.base import fit_train_model
    from ledgeraudit.steps import features_dir, reference_for

    cfg, inj = ctx.cfg, ctx.cfg["injection"]
    reps = int(inj["robustness_replicates"])
    splits = ctx.splits
    train_entries = set(splits.loc[splits["split"] == "train", "entry_id"])
    inputs = rb.Inputs(
        base=ctx.tagged,
        splits=splits,
        population=set(ctx.clean["journal_entries"]["entry_id"]),
        burst_days=set(clean.burst_days(ctx.raw)),
        model=fit_train_model(ctx.tagged, train_entries),
        registry=registry,
        reference=reference_for(ctx, ctx.tagged, registry),
        features_reference=build_reference(ctx.tagged, train_entries),
        trained=trained,
        capacity=float(cfg["models"]["review_capacity_share"]),
        seed=cfg.seed,
        resamples=int(cfg["evaluation"]["bootstrap_resamples"]),
        n_jobs=cfg.n_jobs,
        xgb_cfg=cfg["models"]["xgboost"],
    )
    rows: list[dict[str, Any]] = []

    def worlds_for(prefix: str, rate: float, scale: float, inp: rb.Inputs) -> list[EvalWorld]:
        out = []
        for r in range(1, reps + 1):
            spec = rb.WorldSpec(
                f"{prefix}-test-r{r}", "test", r, rate, scale, derive_seed(cfg.seed, "robust", prefix, r)
            )
            frame, log_frame, seg, days = rb.build_world(inp, spec)
            out.append(
                rb.to_eval(
                    spec.name,
                    r,
                    frame,
                    log_frame[log_frame["split"] == "test"].reset_index(drop=True),
                    seg,
                    days,
                )
            )
        return out

    # Injection rate: train, validation and test re-injected; the framework model refitted.
    for rate in [float(x) for x in inj["robustness_rates"]]:
        prefix = f"rate{rate:g}"
        tr, _, _, _ = rb.build_world(
            inputs,
            rb.WorldSpec(f"{prefix}-train", "train", 0, rate, 1.0, derive_seed(cfg.seed, "robust", prefix, "train")),
        )
        va, _, _, _ = rb.build_world(
            inputs,
            rb.WorldSpec(
                f"{prefix}-validation",
                "validation",
                0,
                rate,
                1.0,
                derive_seed(cfg.seed, "robust", prefix, "validation"),
            ),
        )
        refit = rb.retrain_framework(inputs, tr, va, derive_seed(cfg.seed, "robust", prefix, "model"))
        result = rb.evaluate_framework(
            worlds_for(prefix, rate, 1.0, inputs), refit, registry, inputs.resamples, cfg.seed
        )
        rows.append({"analysis": "injection rate", "setting": f"{rate:.0%}"} | result)
    # Magnitude scale: test only, models unchanged.
    for scale in [float(x) for x in inj["magnitude_scales"]]:
        prefix = f"scale{scale:g}"
        result = rb.evaluate_framework(
            worlds_for(prefix, float(inj["rate"]), scale, inputs),
            trained,
            registry,
            inputs.resamples,
            cfg.seed,
        )
        rows.append({"analysis": "magnitude scale", "setting": f"x{scale:g}"} | result)
    # Seed stability and leave-one-type-out use the main train / validation / test worlds.
    train_frame = load_features(features_dir(ctx), "train")
    valid_frame = load_features(features_dir(ctx), "validation")
    train_frame, valid_frame = (
        train_frame[train_frame["split"] == "train"],
        valid_frame[valid_frame["split"] == "validation"],
    )
    main_worlds, _ = _test_worlds(ctx, registry, trained)
    ev = cfg["evaluation"]
    for i in range(int(ev["seed_retrains"])):
        refit = rb.retrain_framework(inputs, train_frame, valid_frame, derive_seed(cfg.seed, "robust", "seed", i))
        result = rb.evaluate_framework(main_worlds, refit, registry, inputs.resamples, cfg.seed)
        rows.append({"analysis": "training seed", "setting": f"seed {i + 1}"} | result)
    loto_rows = []
    all_types = sorted(set(pd.concat([w.log["violation_type"] for w in main_worlds])))
    loto_types = (
        all_types if ev["leave_one_type_out"] == "all" else [t for t in all_types if t in ev["leave_one_type_out"]]
    )
    for vtype in loto_types:
        refit = rb.retrain_framework(
            inputs,
            train_frame,
            valid_frame,
            derive_seed(cfg.seed, "robust", "loto", vtype),
            drop=_has_type(vtype),
        )
        for w in main_worlds:
            score_world(w, refit, registry)
        hits = pd.concat([rb.type_hits(w) for w in main_worlds], ignore_index=True)
        mine = hits[hits["violation_type"] == vtype]
        loto_rows.append(
            {
                "violation_type": vtype,
                "framework_recall_without_type_in_training": float(mine["framework"].mean()),
                "layer3_recall_without_type_in_training": float(mine["l3"].mean()),
            }
        )
    for w in main_worlds:
        score_world(w, trained, registry)
    main_hits = pd.concat([rb.type_hits(w) for w in main_worlds], ignore_index=True)
    loto = pd.DataFrame(loto_rows)
    loto["framework_recall_main"] = loto["violation_type"].map(main_hits.groupby("violation_type")["framework"].mean())
    loto["layer3_recall_main"] = loto["violation_type"].map(main_hits.groupby("violation_type")["l3"].mean())
    write_table(
        loto,
        ctx.tables_dir,
        "leave_one_type_out",
        "Leave-one-type-out: recall on type V when the framework model is trained without V (test replicates)",
        digits=3,
    )
    if bool(ev["burst_days_kept"]):
        rows.append(_burst_days_kept(ctx, inputs, registry, worlds_for))
    table = pd.DataFrame(rows)
    write_table(
        table,
        ctx.tables_dir,
        "robustness",
        f"Robustness of the framework: injection rate, magnitude scale, training seed and burst days kept "
        f"({reps} test replicates each unless stated; seeds use the 10 main test replicates)",
        digits=4,
    )
    figs.robustness_figure(table, ctx)
    return {"robustness": rows, "leave_one_type_out": loto_rows}


def _burst_days_kept(
    ctx: Context,
    inputs: rb.Inputs,
    registry: dict[str, Rule],
    worlds_for: Callable[[str, float, float, rb.Inputs], list[EvalWorld]],
) -> dict[str, Any]:
    """Burst days kept (sensitivity only): the whole population, split by BS month, burst days not missing."""
    from ledgeraudit import split
    from ledgeraudit.features.build import build_reference
    from ledgeraudit.inject.base import fit_train_model

    cfg, inj = ctx.cfg, ctx.cfg["injection"]
    kept_entries = ctx.tagged["journal_entries"]
    kept_splits = split.entry_splits(kept_entries, cfg, check=False)
    kept_train = set(kept_splits.loc[kept_splits["split"] == "train", "entry_id"])
    kept = rb.Inputs(
        **{
            **inputs.__dict__,
            "splits": kept_splits,
            "population": set(kept_entries["entry_id"]),
            "burst_days": set(),
            "model": fit_train_model(ctx.tagged, kept_train),
            "features_reference": build_reference(ctx.tagged, kept_train),
        }
    )
    from ledgeraudit.layer1.base import LedgerView
    from ledgeraudit.layer2.analytics import build_reference as l2_reference

    kept.reference = l2_reference(LedgerView(ctx.tagged), kept_train, registry)
    tr, _, _, _ = rb.build_world(
        kept,
        rb.WorldSpec(
            "burst-train",
            "train",
            0,
            float(inj["rate"]),
            1.0,
            derive_seed(cfg.seed, "robust", "burst", "train"),
        ),
    )
    va, _, _, _ = rb.build_world(
        kept,
        rb.WorldSpec(
            "burst-validation",
            "validation",
            0,
            float(inj["rate"]),
            1.0,
            derive_seed(cfg.seed, "robust", "burst", "validation"),
        ),
    )
    refit = rb.retrain_framework(kept, tr, va, derive_seed(cfg.seed, "robust", "burst", "model"))
    result = rb.evaluate_framework(
        worlds_for("burst", float(inj["rate"]), 1.0, kept), refit, registry, inputs.resamples, cfg.seed
    )
    return {"analysis": "burst days", "setting": "kept (sensitivity)"} | result
