"""Robustness (docs/analysis_plan.md §8): injection rate, magnitude scale, leave-one-type-out, training seed,
and keeping the burst days. Worlds here are built and scored in memory and not saved."""

from __future__ import annotations

import copy
import logging
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from ledgeraudit.evaluate.detectors import EvalWorld, score_world, segment_entries, violation_detected
from ledgeraudit.evaluate.metrics import confusion, replicate_bootstrap
from ledgeraudit.features.build import FeatureReference, entry_features
from ledgeraudit.inject import worlds as worlds_mod
from ledgeraudit.inject.base import TrainModel
from ledgeraudit.inject.pipeline import WorldSpec
from ledgeraudit.layer2.analytics import Reference
from ledgeraudit.models import data as data_mod
from ledgeraudit.models import train as train_mod
from ledgeraudit.registry import Rule

log = logging.getLogger(__name__)
Tables = dict[str, pd.DataFrame]


@dataclass
class Inputs:
    base: Tables
    splits: pd.DataFrame
    population: set[str]
    burst_days: set[pd.Timestamp]
    model: TrainModel
    registry: dict[str, Rule]
    reference: Reference
    features_reference: FeatureReference
    trained: dict[str, Any]
    capacity: float
    seed: int
    resamples: int
    n_jobs: int
    xgb_cfg: dict[str, Any]


def build_world(inputs: Inputs, spec: WorldSpec) -> tuple[pd.DataFrame, pd.DataFrame, set[str], int]:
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
    assert result.world is not None
    pop = inputs.population | set(result.new_entries["entry_id"])
    frame = entry_features(result.world, pop, inputs.features_reference, inputs.burst_days, result.findings)
    split_of = inputs.splits.set_index("entry_id")["split"].reindex(frame.index)
    split_of = split_of.fillna(result.new_entries.set_index("entry_id")["split"].reindex(frame.index)).fillna("")
    frame["split"] = split_of.astype("str")
    positives = set(result.labels["entry_id"])
    frame["label"] = frame.index.isin(positives).astype("int64")
    je = result.world["journal_entries"].set_index("entry_id")
    frame["fy_month_meta"] = (je.loc[frame.index, "bs_month"].to_numpy() - 4) % 12 + 1
    frame["branch_code"] = je.loc[frame.index, "branch_code"].to_numpy()
    frame["document_kind"] = je.loc[frame.index, "document_kind"].to_numpy()
    seg, days = segment_entries(result.findings)
    return frame[frame["split"] == spec.split], result.injection_log, seg, days


def retrain_framework(
    inputs: Inputs,
    train: pd.DataFrame,
    valid: pd.DataFrame,
    seed: int,
    drop: Callable[[pd.DataFrame], pd.Series] | None = None,
) -> dict[str, Any]:
    """The integrated XGBoost refitted with the main analysis's hyperparameters (no re-tuning), recalibrated
    with the main calibration method, and tau re-chosen on validation."""
    trained = copy.copy(inputs.trained)
    models = dict(trained["models"])
    main = models["xgboost_integrated"]
    columns = list(main.columns)
    train = data_mod.align(train, list(trained["train_columns"]))
    valid = data_mod.align(valid, list(trained["train_columns"]))
    if drop is not None:
        keep = ~drop(train)
        train = train[keep]
    tr = train_mod.Dataset(train, train["label"].to_numpy(dtype=int), train["fy_month_meta"].to_numpy(dtype=int))
    va = train_mod.Dataset(valid, valid["label"].to_numpy(dtype=int), valid["fy_month_meta"].to_numpy(dtype=int))
    params = {k: main.params[k] for k in ("n_estimators", "max_depth", "learning_rate", "min_child_weight")}
    model = train_mod.make_xgb(
        params, float((tr.y == 0).sum() / max(tr.y.sum(), 1)), seed, inputs.n_jobs, inputs.xgb_cfg
    )
    model.fit(tr.x[columns], tr.y)
    fitted = train_mod.Trained("xgboost_integrated", model, columns, params=dict(main.params))
    from sklearn.calibration import CalibratedClassifierCV
    from sklearn.frozen import FrozenEstimator

    fitted.calibrator = CalibratedClassifierCV(FrozenEstimator(model), method=main.calibration_method).fit(
        va.x[columns], va.y
    )
    fitted.calibration_method = main.calibration_method
    fitted.threshold = train_mod.f2_threshold(va.y, fitted.probability(va.x), inputs.capacity)
    models["xgboost_integrated"] = fitted
    trained["models"] = models
    trained["framework_threshold"] = train_mod.framework_threshold(
        va.y, data_mod.rule_flags(va.x), fitted.probability(va.x), inputs.capacity
    )
    return trained


def evaluate_framework(
    worlds: list[EvalWorld], trained: dict[str, Any], registry: dict[str, Rule], resamples: int, seed: int
) -> dict[str, Any]:
    for w in worlds:
        score_world(w, trained, registry)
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
        "tau": float(trained["framework_threshold"].value),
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
