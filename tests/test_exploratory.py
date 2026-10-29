"""Exploratory analyses: Layer 3 increment, journal-entry testing baseline, checkpoint-day sensitivity, cluster
bootstrap, ranking ties, model variants, mechanism recovery, rule attribution and intermediate output conditions."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from ledgeraudit.evaluate import exploratory as ex
from ledgeraudit.evaluate.detectors import EvalWorld, recall_at_k
from ledgeraudit.evaluate.run import Settings
from ledgeraudit.explain import exploratory as hx
from ledgeraudit.registry import load_registry

REG = load_registry()
SETTINGS = Settings(resamples=300, seed=1, per_month=2, reps=200)


def _world(replicate: int = 1) -> EvalWorld:
    """Six entries over three days; injections: V01 on e0 (rule-flagged), V24 on e1 and on e4 (subtle)."""
    ids = [f"e{i}" for i in range(6)]
    frame = pd.DataFrame(
        {
            "label": [1, 1, 0, 0, 1, 0],
            "business_date": pd.to_datetime(
                ["2027-04-14", "2027-04-14", "2027-04-15", "2027-04-15", "2027-04-16", "2027-04-16"]
            ),
            "fy_month_meta": [10, 10, 10, 11, 11, 11],
            "flag_L1-DE-01": [1.0, 0, 0, 0, 0, 0],
            "flag_L1-TDS-03": [0, 0, 1.0, 0, 0, 0],
            "flag_L2-JE-01": [0, 0, 0, 1.0, 1.0, 0],
            "flag_je_risk_score": [0, 0, 0, 1.0, 3.0, 0],
            "flag_l1_decision": [1.0, 0, 0, 0, 0, 0],
            "flag_l2_decision": 0.0,
            "flag_total": [1.0, 0, 1.0, 1.0, 1.0, 0],
        },
        index=pd.Index(ids, name="entry_id"),
    )
    log = pd.DataFrame(
        {
            "injection_id": ["i0", "i1", "i2"],
            "violation_type": ["V01", "V24", "V24"],
            "target_layer": ["L1", "L3", "L3"],
            "entries": [["e0"], ["e1"], ["e4"]],
        }
    )
    world = EvalWorld("w", replicate, frame, log, {"e5"}, 0)
    p = np.array([0.1, 0.9, 0.3, 0.3, 0.2, 0.0])
    world.scores["xgboost_integrated"] = p
    world.flags["L1+L2"] = np.array([True, False, False, False, False, False])
    world.flags["L2"] = np.zeros(6, dtype=bool)
    world.flags["framework"] = world.flags["L1+L2"] | (p >= 0.5)
    world.rank_score = np.where(world.flags["L1+L2"], 15.0, 0.0) + p
    return world


def _detected(worlds: list[EvalWorld]) -> dict[str, list[np.ndarray]]:
    from ledgeraudit.evaluate.detectors import violation_detected

    return {
        name: [violation_detected(w, w.flags[name], uses_layer2=True) for w in worlds]
        for name in ("L1+L2", "framework")
    }


def test_layer3_increment_is_recall_on_what_the_rules_miss() -> None:
    worlds = [_world(1), _world(2)]
    table = ex.layer3_increment(worlds, _detected(worlds), SETTINGS).set_index("measure")
    assert table.loc["framework recall, all violations", "value"] == pytest.approx(2 / 3)
    assert table.loc["Layers 1 + 2 recall, all violations", "value"] == pytest.approx(1 / 3)
    assert table.loc["violations found only through Layer 3 (share of all)", "value"] == pytest.approx(1 / 3)
    assert table.loc["Layer 3 incremental recall: violations Layers 1 + 2 miss", "value"] == pytest.approx(0.5)
    assert table.loc["framework recall, subtle types V24-V30", "value"] == pytest.approx(0.5)
    assert table.loc["framework recall, rule-targeted types V01-V23", "value"] == 1.0


def test_je_testing_reviews_risk_flagged_entries_first() -> None:
    world = _world()
    # k = 1: the entry with the highest JE risk score (e4) is always reviewed.
    assert ex.je_testing_detection(world, 1, 50, 0).tolist() == [0.0, 0.0, 1.0]
    # k = 3: e4, e3, then one of the four unflagged entries at random (e0 or e1 each with probability 1/4).
    p = ex.je_testing_detection(world, 3, 4000, 0)
    assert p[2] == 1.0 and p[0] == pytest.approx(0.25, abs=0.03) and p[1] == pytest.approx(0.25, abs=0.03)
    amounts = pd.DataFrame({"entry_id": world.frame.index, "month": world.frame["fy_month_meta"], "amount": 1})
    table = ex.je_testing_comparison([world], [amounts], _detected([world])["framework"], SETTINGS)
    assert len(table) == 2 and (table["review_items_per_replicate"] >= 2).all()


def test_checkpoint_days_can_flag_their_entries() -> None:
    world = _world()
    table = ex.checkpoint_day_sensitivity([world], SETTINGS).set_index(["detector", "counting"])
    main = table.loc[("framework", "checkpoint days flag no entry (main)")]
    days = table.loc[("framework", "days flag their entries")]
    assert days["flagged_per_replicate"] == main["flagged_per_replicate"] + 1  # e5 is in a flagged day
    assert days["entry_precision"] < main["entry_precision"]


def test_cluster_bootstrap_keeps_the_point_estimate() -> None:
    worlds = [_world(1), _world(2)]
    detected = _detected(worlds)
    pre = pd.DataFrame({"detector": ["framework", "L1+L2"], "recall_ci_low": [0.5, 0.3], "recall_ci_high": [0.8, 0.4]})
    table = ex.cluster_bootstrap(worlds, detected, ("framework", "L1+L2"), pre, 300, 0)
    row = table[(table["detector"] == "framework") & (table["violations"] == "all violations")].iloc[0]
    assert row["recall"] == pytest.approx(2 / 3)
    assert row["cluster_ci_low"] <= row["recall"] <= row["cluster_ci_high"]
    assert row["days"] == 2  # injections on 2027-04-14 and 2027-04-16
    subtle = table[(table["detector"] == "framework") & (table["violations"] == "subtle types V24-V30")].iloc[0]
    assert subtle["recall"] == pytest.approx(0.5)


def test_recall_at_k_follows_a_given_order() -> None:
    world = _world()
    world.rank_score = np.zeros(6)  # every entry tied
    assert recall_at_k(world, 1).tolist() == [True, False, False]  # entry order
    assert recall_at_k(world, 1, np.array([4, 0, 1, 2, 3, 5])).tolist() == [False, False, True]
    amounts = pd.DataFrame({"entry_id": world.frame.index, "month": world.frame["fy_month_meta"], "amount": 1})
    raw = np.array([0.0, 0.0, 0.0, 0.0, 1.0, 0.0])
    table = ex.tie_sensitivity([world], [raw], [amounts], 0.3, SETTINGS).set_index("measure")
    assert table.loc["entries per replicate with probability exactly tau", "value"] == 2
    by_raw = table.loc["recall@k at sampling effort, ties by uncalibrated score", "value"]
    by_order = table.loc["recall@k at sampling effort, ties by entry order (pre-registered implementation)", "value"]
    # Entry order reviews e0-e3 and misses e4; the uncalibrated score puts e4 first.
    assert by_order == pytest.approx(2 / 3) and by_raw == 1.0


def test_variant_views_recompute_flag_counts() -> None:
    world = _world()
    variants = {v.name: v for v in ex.variants(REG)}
    decision_only = ex.prepare(world.frame, variants["flag features from decision rules only"], REG)
    assert "flag_L1-TDS-03" not in decision_only and "flag_L2-JE-01" not in decision_only
    assert "flag_je_risk_score" not in decision_only
    assert decision_only["flag_total"].tolist() == [1.0, 0, 0, 0, 0, 0]
    downgraded = ex.prepare(world.frame, variants["secondary rules downgraded, their flags removed"], REG)
    assert "flag_L1-DE-01" not in downgraded  # L1-DE-01 is secondary-cited
    assert downgraded["flag_l1_decision"].sum() == 0 and downgraded["flag_total"].tolist() == [0, 0, 1.0, 1.0, 1.0, 0]
    columns = ["fy_month", "log_amount", "flag_L1-TDS-03", "flag_total"]
    assert ex.variant_columns(columns, variants["no time-position features"]) == columns[1:]
    assert ex.variant_columns(columns, variants["flag features from decision rules only"]) == [
        "fy_month",
        "log_amount",
        "flag_total",
    ]


def test_mechanism_recovery_against_chance() -> None:
    columns = ["qty_ratio_max", "log_amount", "acct_1000_dr", "fy_month"]
    assert hx.mechanism_mask(columns, "V24").tolist() == [True, False, False, False]
    assert hx.mechanism_mask(columns, "V25").tolist() == [False, False, True, False]
    assert hx.chance_of_hit(4, 1, 3) == pytest.approx(0.75)
    assert hx.chance_of_hit(10, 0, 3) == 0.0
    world = _world()
    world.frame = world.frame.assign(**{c: 0.0 for c in columns})
    values = np.zeros((6, 4))
    values[1] = [2.0, -0.5, 0.1, 0.0]  # e1: quantity ratio drives the flag
    table = hx.mechanism_recovery([world], [values], columns, 0.5, ["fy_month", "log_amount", "acct_1000_dr"], k=3)
    v24 = table.set_index("violation_type").loc["V24"]
    assert v24["violations"] == 2 and v24["caught_by_layer3"] == 1
    assert v24["top1_is_mechanism"] == 1.0 and not v24["global_top3_includes_mechanism"]


def test_rule_attribution_and_intermediate_conditions() -> None:
    world = _world()
    findings = pd.DataFrame({"entry_id": ["e0", "e2"], "rule_id": ["L1-DE-01", "L1-TDS-03"]})
    table = hx.rule_attribution([world], [findings]).set_index("violation_type")
    assert table.loc["V01", "output_cites_violated_rule"] == 1.0
    entries = pd.DataFrame(
        {"traceable": [True, True, True], "uncertainty": [True, True, True], "rule_flagged": [True, False, False]}
    )
    cond = hx.condition_rubric(entries).set_index("condition")
    opaque, transparent = cond.iloc[0], cond.iloc[-1]
    no_shap = cond.loc["rules with sources and calibrated probability, no SHAP"]
    assert opaque["unsupported_adverse_outputs"] == 3 and transparent["unsupported_adverse_outputs"] == 0
    # Without SHAP, only the rule-flagged output has its flag explained.
    assert no_shap["flag_reason_explained"] == pytest.approx(1 / 3)
    assert no_shap["flag_reason_explained_layer3_only"] == 0.0
    assert transparent["flag_reason_explained_layer3_only"] == 1.0
