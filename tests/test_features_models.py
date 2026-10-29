"""Features on the mini-ledger, the distinguishability test, and determinism of a small end-to-end slice."""

from __future__ import annotations

import numpy as np
import pandas as pd

from ledgeraudit.features.build import FLAG_PREFIX, build_reference, entry_features, flag_features
from ledgeraudit.inject.base import Plan, fit_train_model
from ledgeraudit.inject.carriers import build_pools
from ledgeraudit.inject.catalogue import CATALOGUE
from ledgeraudit.inject.distinguish import artefact_features, distinguishability
from ledgeraudit.inject.ops import World, seal
from ledgeraudit.inject.pipeline import WorldSpec, entry_labels, injection_frame
from ledgeraudit.inject.worlds import detect
from ledgeraudit.layer1.base import LedgerView
from ledgeraudit.layer2.analytics import build_reference as l2_reference
from ledgeraudit.layer2.integrity import checkpoints
from ledgeraudit.models.train import Dataset, xgboost
from ledgeraudit.registry import load_registry
from ledgeraudit.split import Fold
from tests.fixtures.builder import standard_ledger

REG = load_registry()


def _slice(seed: int) -> tuple[pd.DataFrame, dict[str, float]]:
    """Inject several types into a mini-ledger, detect, featurise, fit XGBoost and score: one small run."""
    base = standard_ledger(seed=0, n_sales=60)
    entries = set(base["journal_entries"]["entry_id"])
    je = base["journal_entries"]
    dates = (je["business_date_ad"].min(), je["business_date_ad"].max())
    pools = build_pools(base, entries)
    model = fit_train_model(base, entries)
    world = World(dict(base))
    records = []
    used: set[str] = set()
    for code in ("V01", "V03", "V13", "V24", "V26"):
        vtype = next(v for v in CATALOGUE if v.code == code)
        world, recs = vtype.injector(
            world,
            np.random.default_rng(seed + len(records)),
            Plan(code, "train", 2, pools[vtype.pool], model, 1.0, used, dates),
        )
        for r in recs:
            r |= {
                "target_layer": vtype.target_layer,
                "rule_id": vtype.rule_id,
                "expected_rules": [],
                "phase": vtype.phase,
            }
        records += recs
    world = seal(world)
    findings, _ = detect(
        world,
        REG,
        l2_reference(LedgerView(base), entries, REG),
        checkpoints(world["audit_events"]),
        entries | set(world.pending.new_entries),
    )
    labels = entry_labels(injection_frame(records, WorldSpec("t", "train", 0, 0.1, 1.0, seed)))
    feats = entry_features(
        world, entries | set(world.pending.new_entries), build_reference(base, entries), set(), findings
    )
    y = feats.index.isin(set(labels["entry_id"])).astype(int)
    month = np.where(feats["fy_month"] > 1, 2, 1)
    cfg = {
        "grid": {"max_depth": [2], "learning_rate": [0.1], "n_estimators": [20], "min_child_weight": [1]},
        "subsample": 0.8,
        "colsample_bytree": 0.8,
        "reg_lambda": 1.0,
        "tree_method": "hist",
    }
    trained = xgboost(
        Dataset(feats, y, month),
        [c for c in feats.columns if not c.startswith(FLAG_PREFIX)],
        [Fold(1, (1,), 2)],
        cfg,
        seed,
        2,
    )
    p = trained.model.predict_proba(feats[trained.columns])[:, 1]
    return feats, {
        "positives": float(y.sum()),
        "score_sum": float(np.round(p.sum(), 10)),
        "findings": float(len(findings)),
    }


def test_features_are_point_in_time_and_typed() -> None:
    feats, _ = _slice(1)
    assert feats.index.is_unique
    assert "hour" not in " ".join(feats.columns)
    assert (feats["line_count"] >= 2).all()
    flags = [c for c in feats.columns if c.startswith(FLAG_PREFIX)]
    assert f"{FLAG_PREFIX}l1_decision" in flags
    assert feats["unbalanced_paisa"].max() > 0  # V01 shows up as an imbalance


def test_two_runs_give_identical_metrics() -> None:
    _, first = _slice(7)
    _, second = _slice(7)
    assert first == second


def test_flag_features_count_by_rule() -> None:
    findings = pd.DataFrame(
        {
            "entry_id": ["a", "a", "b", ""],
            "rule_id": ["L1-DE-01", "L2-CHR-01", "L1-VAT-08", "L2-AN-01"],
            "finding_id": ["1", "2", "3", "4"],
            "layer": [1, 2, 1, 2],
            "severity": ["critical", "high", "low", "low"],
            "category": ["rule", "chronology", "rule", "population"],
            "evidence": ["{}"] * 4,
        }
    )
    out = flag_features(findings).set_index("entry_id")
    assert out.loc["a", "flag_l1_decision"] == 1 and out.loc["a", "flag_l2_decision"] == 1
    assert out.loc["b", "flag_l1_decision"] == 0 and out.loc["b", "flag_L1-VAT-08"] == 1


def test_distinguishability_detects_a_leak_and_not_random_labels() -> None:
    base = standard_ledger(seed=1, n_sales=60)
    entries = set(base["journal_entries"]["entry_id"])
    feats = artefact_features(base, entries, set(base["journal_lines"]["description"]))
    rng = np.random.default_rng(0)
    random_positives = set(rng.choice(sorted(entries), 40, replace=False))
    chance = distinguishability(feats, random_positives, 0, folds=3, resamples=200)
    assert abs(chance["auc_artefacts_only"] - 0.5) < 0.2
    leak = set(feats.sort_values("seconds_since_prev").tail(40)["entry_id"])
    leaky = distinguishability(feats, leak, 0, folds=3, resamples=200)
    assert leaky["auc_artefacts_only"] > 0.8
