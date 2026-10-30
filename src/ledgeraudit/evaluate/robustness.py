"""Robustness (docs/analysis_plan.md §8): injection rate, magnitude scale, training seed, leave-one-type-out and
keeping the burst days.

Robustness worlds are built in memory and not saved. They are built in `n_jobs` worker processes while the
training-seed and leave-one-type-out refits run here; every world depends only on the recorded ledger and its own
seed, and every refit and bootstrap on its own seed, so the schedule changes no result.
"""

from __future__ import annotations

import logging
from collections.abc import Callable
from concurrent.futures import Future
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from ledgeraudit.config import derive_seed
from ledgeraudit.context import Context
from ledgeraudit.evaluate.detectors import EvalWorld, score_world, segment_entries, violation_detected
from ledgeraudit.evaluate.metrics import confusion, replicate_bootstrap
from ledgeraudit.features.build import FeatureReference, entry_features
from ledgeraudit.inject import worlds as worlds_mod
from ledgeraudit.inject.base import TrainModel
from ledgeraudit.inject.pipeline import WorldSpec
from ledgeraudit.layer2.analytics import Reference
from ledgeraudit.models import data as data_mod
from ledgeraudit.models import train as train_mod
from ledgeraudit.models.bundle import ModelBundle
from ledgeraudit.parallel import Pool
from ledgeraudit.registry import Rule

log = logging.getLogger(__name__)
Tables = dict[str, pd.DataFrame]
Built = tuple[pd.DataFrame, pd.DataFrame, set[str], int]


@dataclass
class WorldInputs:
    """What building a world needs (sent once to each worker process)."""

    base: Tables
    splits: pd.DataFrame
    population: set[str]
    burst_days: set[pd.Timestamp]
    model: TrainModel
    registry: dict[str, Rule]
    reference: Reference
    features_reference: FeatureReference


@dataclass
class RefitSettings:
    capacity: float
    n_jobs: int
    xgb_cfg: dict[str, Any]


def build_world(inputs: WorldInputs, spec: WorldSpec) -> Built:
    """Inject, detect and featurise one world; returns the split's feature frame, the injection log and the
    checkpoint segments."""
    split_entries = inputs.splits[inputs.splits["split"] == spec.split]
    train_entries = set(inputs.splits.loc[inputs.splits["split"] == "train", "entry_id"])
    result, _ = worlds_mod.process(
        inputs.base,
        spec,
        split_entries,
        inputs.model,
        inputs.registry,
        inputs.reference,
        inputs.population,
        train_entries,
        keep_world=True,
    )
    return featurise(inputs, spec, result)


def featurise(inputs: WorldInputs, spec: WorldSpec, result: worlds_mod.WorldResult) -> Built:
    """The featurised split of a processed world (kept in memory), its injection log and checkpoint segments."""
    assert result.world is not None
    pop = inputs.population | set(result.new_entries["entry_id"])
    frame = entry_features(result.world, pop, inputs.features_reference, inputs.burst_days, result.findings)
    split_of = inputs.splits.set_index("entry_id")["split"].reindex(frame.index)
    split_of = split_of.fillna(result.new_entries.set_index("entry_id")["split"].reindex(frame.index)).fillna("")
    je = result.world["journal_entries"].set_index("entry_id")
    frame = frame.assign(
        split=split_of.astype("str"),
        label=frame.index.isin(set(result.labels["entry_id"])).astype("int64"),
        fy_month_meta=(je.loc[frame.index, "bs_month"].to_numpy() - 4) % 12 + 1,
        branch_code=je.loc[frame.index, "branch_code"].to_numpy(),
        document_kind=je.loc[frame.index, "document_kind"].to_numpy(),
    )
    seg, days = segment_entries(result.findings)
    return frame[frame["split"] == spec.split], result.injection_log, seg, days


def retrain_framework(
    bundle: ModelBundle,
    train: pd.DataFrame,
    valid: pd.DataFrame,
    seed: int,
    settings: RefitSettings,
    drop: Callable[[pd.DataFrame], pd.Series] | None = None,
) -> ModelBundle:
    """The integrated XGBoost refitted with the main analysis's hyperparameters (no re-tuning), recalibrated
    with the main calibration method, and tau re-chosen on validation."""
    from sklearn.calibration import CalibratedClassifierCV
    from sklearn.frozen import FrozenEstimator

    main = bundle.framework
    columns = list(main.columns)
    train = data_mod.align(train, list(bundle.train_columns))
    valid = data_mod.align(valid, list(bundle.train_columns))
    if drop is not None:
        train = train[~drop(train)]
    tr = train_mod.Dataset(train, train["label"].to_numpy(dtype=int), train["fy_month_meta"].to_numpy(dtype=int))
    va = train_mod.Dataset(valid, valid["label"].to_numpy(dtype=int), valid["fy_month_meta"].to_numpy(dtype=int))
    params = {k: main.params[k] for k in ("n_estimators", "max_depth", "learning_rate", "min_child_weight")}
    scale = float((tr.y == 0).sum() / max(tr.y.sum(), 1))
    model = train_mod.make_xgb(params, scale, seed, settings.n_jobs, settings.xgb_cfg)
    model.fit(tr.x[columns], tr.y)
    fitted = train_mod.Trained("xgboost_integrated", model, columns, params=dict(main.params))
    fitted.calibrator = CalibratedClassifierCV(FrozenEstimator(model), method=main.calibration_method).fit(
        va.x[columns], va.y
    )
    fitted.calibration_method = main.calibration_method
    fitted.threshold = train_mod.f2_threshold(va.y, fitted.probability(va.x), settings.capacity)
    threshold = train_mod.framework_threshold(
        va.y, data_mod.rule_flags(va.x), fitted.probability(va.x), settings.capacity
    )
    return bundle.with_framework(fitted, threshold)


def evaluate_framework(
    worlds: list[EvalWorld], bundle: ModelBundle, registry: dict[str, Rule], resamples: int, seed: int
) -> dict[str, Any]:
    for w in worlds:
        score_world(w, bundle, registry)
    hits = [violation_detected(w, w.flags["framework"], uses_layer2=True) for w in worlds]
    rec = replicate_bootstrap([h.astype(float) for h in hits], np.mean, resamples, seed)
    by_layer: dict[str, float] = {}
    log_all = pd.concat([w.log for w in worlds], ignore_index=True)
    hit_all = np.concatenate(hits)
    for layer in ("L1", "L2", "L3"):
        mask = (log_all["target_layer"] == layer).to_numpy()
        by_layer[f"recall_{layer}_types"] = float(hit_all[mask].mean()) if mask.any() else float("nan")
    conf = [confusion(w.y, w.flags["framework"]) for w in worlds]
    return {
        "framework_recall": rec["mean"],
        "recall_ci_low": rec["ci_low"],
        "recall_ci_high": rec["ci_high"],
        **by_layer,
        "entry_precision": float(np.nanmean([c["precision"] for c in conf])),
        "fp_per_1000_negatives": float(np.mean([c["fp_per_1000_negatives"] for c in conf])),
        "tau": bundle.tau,
        "replicates": len(worlds),
    }


def to_eval(
    name: str, replicate: int, frame: pd.DataFrame, log_frame: pd.DataFrame, seg: set[str], days: int
) -> EvalWorld:
    lf = log_frame.copy()
    return EvalWorld(name, replicate, frame, lf, seg, days)


def type_hits(world: EvalWorld) -> pd.DataFrame:
    hits = violation_detected(world, world.flags["framework"], uses_layer2=True)
    l3 = violation_detected(world, world.flags["L3 (framework model at tau)"], uses_layer2=False)
    return pd.DataFrame({"violation_type": world.log["violation_type"].to_numpy(), "framework": hits, "l3": l3})


def _has_type(vtype: str) -> Callable[[pd.DataFrame], pd.Series]:
    def drop(frame: pd.DataFrame) -> pd.Series:
        return frame["violation_types"].str.contains(vtype, regex=False)

    return drop


def world_inputs(ctx: Context, registry: dict[str, Rule], *, burst_days_kept: bool = False) -> WorldInputs:
    """The main analysis's inputs, or with the burst days kept: the whole recorded population, split by BS month,
    every reference statistic from its train months, no day treated as missing."""
    from ledgeraudit import clean, split
    from ledgeraudit.features.build import build_reference
    from ledgeraudit.inject.base import fit_train_model
    from ledgeraudit.layer1.base import LedgerView
    from ledgeraudit.layer2.analytics import build_reference as l2_reference

    if burst_days_kept:
        entries = ctx.tagged["journal_entries"]
        splits = split.entry_splits(entries, ctx.cfg, check=False)
        population, bursts = set(entries["entry_id"]), set()
    else:
        splits = ctx.splits
        population, bursts = set(ctx.clean["journal_entries"]["entry_id"]), set(clean.burst_days(ctx.raw))
    train = set(splits.loc[splits["split"] == "train", "entry_id"])
    return WorldInputs(
        base=ctx.tagged,
        splits=splits,
        population=population,
        burst_days=bursts,
        model=fit_train_model(ctx.tagged, train),
        registry=registry,
        reference=l2_reference(LedgerView(ctx.tagged), train, registry),
        features_reference=build_reference(ctx.tagged, train),
    )


def run(ctx: Context, registry: dict[str, Rule], bundle: ModelBundle) -> dict[str, Any]:
    """Every robustness analysis; writes `robustness` and `leave_one_type_out`."""
    from ledgeraudit.evaluate.loading import load_test_worlds
    from ledgeraudit.models.data import load_features
    from ledgeraudit.paths import features_dir
    from ledgeraudit.report import evaluation_figures as figs
    from ledgeraudit.report.tables import write_table

    cfg, inj, ev = ctx.cfg, ctx.cfg["injection"], ctx.cfg["evaluation"]
    reps, rate = int(inj["robustness_replicates"]), float(inj["rate"])
    resamples = int(ev["bootstrap_resamples"])
    settings = RefitSettings(float(cfg["models"]["review_capacity_share"]), cfg.n_jobs, cfg["models"]["xgboost"])
    shared = {"main": world_inputs(ctx, registry)}
    if bool(ev["burst_days_kept"]):
        shared["burst"] = world_inputs(ctx, registry, burst_days_kept=True)

    def spec(prefix: str, split_name: str, replicate: int, world_rate: float, scale: float) -> WorldSpec:
        name = f"{prefix}-{split_name}" if split_name != "test" else f"{prefix}-test-r{replicate}"
        key = split_name if split_name != "test" else replicate
        return WorldSpec(name, split_name, replicate, world_rate, scale, derive_seed(cfg.seed, "robust", prefix, key))

    # (key into `shared`, prefix, rate, scale, refit on its own train and validation worlds)
    plans = [("main", f"rate{r:g}", r, 1.0, True) for r in (float(x) for x in inj["robustness_rates"])]
    plans += [("main", f"scale{s:g}", rate, s, False) for s in (float(x) for x in inj["magnitude_scales"])]
    if "burst" in shared:
        plans.append(("burst", "burst", rate, 1.0, True))
    with Pool(cfg.n_jobs, shared) as pool:
        # Train and validation worlds take longest: submit them first.
        fits: dict[str, tuple[Future[Built], Future[Built]]] = {
            prefix: (
                pool.submit(build_world, spec(prefix, "train", 0, r, s), shared=key),
                pool.submit(build_world, spec(prefix, "validation", 0, r, s), shared=key),
            )
            for key, prefix, r, s, refit in plans
            if refit
        }
        tests = {
            prefix: [pool.submit(build_world, spec(prefix, "test", i, r, s), shared=key) for i in range(1, reps + 1)]
            for key, prefix, r, s, _ in plans
        }
        log.info(
            "robustness: %d worlds submitted to %d workers", sum(map(len, tests.values())) + 2 * len(fits), cfg.n_jobs
        )
        # Training seeds and leave-one-type-out need no new world.
        frames = {name: load_features(features_dir(ctx), name) for name in ("train", "validation")}
        train_frame = frames["train"][frames["train"]["split"] == "train"]
        valid_frame = frames["validation"][frames["validation"]["split"] == "validation"]
        main_worlds, _ = load_test_worlds(ctx, registry, bundle)
        seed_rows = []
        for i in range(int(ev["seed_retrains"])):
            refit_bundle = retrain_framework(
                bundle, train_frame, valid_frame, derive_seed(cfg.seed, "robust", "seed", i), settings
            )
            result = evaluate_framework(main_worlds, refit_bundle, registry, resamples, cfg.seed)
            seed_rows.append({"analysis": "training seed", "setting": f"seed {i + 1}"} | result)
        loto, loto_rows = _leave_one_type_out(ctx, registry, bundle, main_worlds, train_frame, valid_frame, settings)
        write_table(
            loto,
            ctx.tables_dir,
            "leave_one_type_out",
            "Leave-one-type-out: recall on type V when the framework model is trained without V (test replicates)",
            digits=3,
        )
        rows: list[dict[str, Any]] = []
        burst_row: dict[str, Any] = {}
        for _key, prefix, r, s, refit in plans:
            worlds = []
            for i, future in enumerate(tests[prefix], start=1):
                frame, log_frame, seg, days = future.result()
                test_log = log_frame[log_frame["split"] == "test"].reset_index(drop=True)
                worlds.append(to_eval(f"{prefix}-test-r{i}", i, frame, test_log, seg, days))
            model = bundle
            if refit:
                tr, va = (f.result()[0] for f in fits[prefix])
                model = retrain_framework(bundle, tr, va, derive_seed(cfg.seed, "robust", prefix, "model"), settings)
            result = evaluate_framework(worlds, model, registry, resamples, cfg.seed)
            log.info("robustness: %s done", prefix)
            if prefix.startswith("rate"):
                rows.append({"analysis": "injection rate", "setting": f"{r:.0%}"} | result)
            elif prefix.startswith("scale"):
                rows.append({"analysis": "magnitude scale", "setting": f"x{s:g}"} | result)
            else:
                burst_row = {"analysis": "burst days", "setting": "kept (sensitivity)"} | result
    rows += seed_rows
    if burst_row:
        rows.append(burst_row)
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


def _leave_one_type_out(
    ctx: Context,
    registry: dict[str, Rule],
    bundle: ModelBundle,
    worlds: list[EvalWorld],
    train: pd.DataFrame,
    valid: pd.DataFrame,
    settings: RefitSettings,
) -> tuple[pd.DataFrame, list[dict[str, Any]]]:
    """Recall on type V when the framework model is trained without V's injected entries."""
    ev = ctx.cfg["evaluation"]
    all_types = sorted(set(pd.concat([w.log["violation_type"] for w in worlds])))
    chosen = ev["leave_one_type_out"]
    rows = []
    for vtype in all_types if chosen == "all" else [t for t in all_types if t in chosen]:
        refit = retrain_framework(
            bundle, train, valid, derive_seed(ctx.cfg.seed, "robust", "loto", vtype), settings, drop=_has_type(vtype)
        )
        for w in worlds:
            score_world(w, refit, registry)
        hits = pd.concat([type_hits(w) for w in worlds], ignore_index=True)
        mine = hits[hits["violation_type"] == vtype]
        rows.append(
            {
                "violation_type": vtype,
                "framework_recall_without_type_in_training": float(mine["framework"].mean()),
                "layer3_recall_without_type_in_training": float(mine["l3"].mean()),
            }
        )
    for w in worlds:
        score_world(w, bundle, registry)
    main_hits = pd.concat([type_hits(w) for w in worlds], ignore_index=True)
    loto = pd.DataFrame(
        rows,
        columns=[
            "violation_type",
            "framework_recall_without_type_in_training",
            "layer3_recall_without_type_in_training",
        ],
    )
    loto["framework_recall_main"] = loto["violation_type"].map(main_hits.groupby("violation_type")["framework"].mean())
    loto["layer3_recall_main"] = loto["violation_type"].map(main_hits.groupby("violation_type")["l3"].mean())
    return loto, rows
