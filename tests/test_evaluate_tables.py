"""The tables behind the H1 numbers: detection metrics, per-type and per-group recall, the sampling comparison,
calibration, the clean-world burden, error analysis and the robustness helpers, on synthetic worlds."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from sklearn.metrics import brier_score_loss

from ledgeraudit.evaluate import robustness as rb
from ledgeraudit.evaluate.detectors import EvalWorld, score_world, violation_detected
from ledgeraudit.evaluate.errors import clean_burden, error_analysis
from ledgeraudit.evaluate.run import (
    CALIBRATED,
    DETECTORS,
    SCORED,
    Settings,
    by_group,
    calibration_table,
    detection_table,
    per_type,
    per_type_sampling,
    sampling_comparison,
)
from ledgeraudit.models.bundle import ModelBundle
from ledgeraudit.models.train import Threshold
from ledgeraudit.registry import load_registry

REG = load_registry()
SETTINGS = Settings(resamples=200, seed=3, per_month=5, reps=50)


def _world(seed: int, name: str = "w", replicate: int = 1, n: int = 80, noise: float = 0.5) -> EvalWorld:
    """Entries e000.. (the same recorded entries in every replicate), a fifth of them injected, one injection per
    positive entry, V01 ones flagged by L1-DE-01; every detector flags p >= 0.5 for a score p that is higher on
    positives (negatives are flagged only when noise > 0.5)."""
    rng = np.random.default_rng(seed)
    ids = [f"e{i:03d}" for i in range(n)]
    label = np.zeros(n, dtype=int)
    positives = np.sort(rng.choice(n, size=n // 5, replace=False))
    label[positives] = 1
    types = ["V01" if j % 2 == 0 else "V24" for j in range(len(positives))]
    log = pd.DataFrame(
        {
            "injection_id": [f"{name}-i{j}" for j in range(len(positives))],
            "violation_type": types,
            "target_layer": ["L1" if t == "V01" else "L3" for t in types],
            "variant": "synthetic",
            "entries": [[ids[p]] for p in positives],
        }
    )
    vtypes = [""] * n
    for p, t in zip(positives, types, strict=True):
        vtypes[p] = t
    frame = pd.DataFrame(
        {
            "label": label,
            "document_kind": rng.choice(["INVOICE", "CREDIT_NOTE"], n),
            "branch_code": rng.choice(["HO", "BTL"], n),
            "violation_types": vtypes,
            "fy_month": 10.0,
            "fy_month_meta": rng.choice([10, 11, 12], n),
            "log_amount": rng.normal(8, 1, n),
            "flag_L1-DE-01": (np.array(vtypes) == "V01").astype(float),
            "flag_L1-TDS-03": rng.integers(0, 2, n).astype(float),
        },
        index=pd.Index(ids, name="entry_id"),
    )
    world = EvalWorld(name, replicate, frame, log, set(), 0, amount_paisa=rng.integers(100, 10**6, n))
    p = np.clip(0.45 * label + noise * rng.random(n), 0, 1)
    for detector in DETECTORS:
        world.flags[detector] = p >= 0.5
    for detector in SCORED:
        world.scores[detector] = p
    world.rank_score = p
    return world


def _perfect(world: EvalWorld) -> EvalWorld:
    for detector in DETECTORS:
        world.flags[detector] = world.y == 1
    for detector in SCORED:
        world.scores[detector] = world.y.astype(float)
    world.rank_score = world.y.astype(float)
    return world


def test_perfect_detector_scores_one_everywhere() -> None:
    worlds = [_perfect(_world(s, f"r{s}", s)) for s in (1, 2, 3)]
    table, detected = detection_table(worlds, SETTINGS)
    row = table.set_index("detector").loc["framework"]
    assert row["violation_recall"] == row["recall_ci_low"] == row["recall_ci_high"] == 1.0
    assert row["entry_precision"] == row["entry_recall"] == row["entry_f1"] == 1.0
    assert row["fp_per_1000_negatives"] == 0.0 and row["pr_auc"] == 1.0
    assert all(h.all() for h in detected["framework"])


@settings(max_examples=10, deadline=None)
@given(st.integers(0, 10_000))
def test_detection_cis_contain_the_point_estimate(seed: int) -> None:
    worlds = [_world(seed + r, f"r{r}", r, n=150) for r in (1, 2, 3)]
    table, detected = detection_table(worlds, SETTINGS)
    for row in table.itertuples():
        assert row.recall_ci_low <= row.violation_recall <= row.recall_ci_high
        assert row.entry_recall_ci_low <= row.entry_recall <= row.entry_recall_ci_high
    # Violation recall is the mean over replicates of each replicate's share of detected injections.
    manual = np.mean([violation_detected(w, w.flags["L1"], uses_layer2=False).mean() for w in worlds])
    assert table.set_index("detector").loc["L1", "violation_recall"] == pytest.approx(manual)
    assert len(detected["L1"]) == 3


def test_per_type_and_per_group_match_direct_counts() -> None:
    worlds = [_world(5, "r1", 1, noise=0.7), _world(6, "r2", 2, noise=0.7)]
    _, detected = detection_table(worlds, SETTINGS)
    types = per_type(worlds, detected, ("L1", "framework"), SETTINGS).set_index("violation_type")
    for vtype in ("V01", "V24"):
        per_world = [
            h[(w.log["violation_type"] == vtype).to_numpy()].mean() for w, h in zip(worlds, detected["L1"], strict=True)
        ]
        assert types.loc[vtype, "L1"] == pytest.approx(np.mean(per_world))
        assert (
            types.loc[vtype, "framework_ci_low"]
            <= types.loc[vtype, "framework"]
            <= types.loc[vtype, "framework_ci_high"]
        )
    assert types.loc["V01", "target_layer"] == "L1" and types.loc["V24", "target_layer"] == "L3"
    assert types["instances"].sum() == sum(len(w.log) for w in worlds)
    groups = by_group(worlds[:1], "branch_code", SETTINGS).set_index("branch_code")
    w = worlds[0]
    for branch in ("HO", "BTL"):
        mask = (w.frame["branch_code"] == branch).to_numpy()
        y, f = w.y[mask], w.flags["framework"][mask]
        assert groups.loc[branch, "framework_entry_recall"] == pytest.approx(((y == 1) & f).sum() / (y == 1).sum())
        assert groups.loc[branch, "framework_entry_precision"] == pytest.approx(((y == 1) & f).sum() / f.sum())
        assert groups.loc[branch, "entries_per_replicate"] == mask.sum()


def _amounts(world: EvalWorld) -> pd.DataFrame:
    return pd.DataFrame(
        {"entry_id": world.frame.index, "month": world.frame["fy_month_meta"].to_numpy(), "amount": world.amount_paisa}
    )


def test_sampling_comparison_counts_effort_and_bounds_recall() -> None:
    worlds = [_world(s, f"r{s}", s) for s in (1, 2)]
    _, detected = detection_table(worlds, SETTINGS)
    table, _, detail = sampling_comparison(worlds, [_amounts(w) for w in worlds], SETTINGS, detected["framework"])
    assert set(table["design"]) == {"attribute", "mus"} and len(table) == 4
    op = table[table["effort"] == "framework operating point"]
    flagged = np.mean([w.flags["framework"].sum() + w.segment_days for w in worlds])
    assert (op["review_items_per_replicate"] == flagged).all()
    k = table[table["effort"].str.startswith("sampling effort")]
    assert (k["review_items_per_replicate"] == 15).all()  # 5 per month, three months, each with >= 5 entries
    for row in table.itertuples():
        assert 0 <= row.sampling_recall <= 1 and 0 <= row.framework_recall <= 1
        assert row.difference_ci_low <= row.difference <= row.difference_ci_high
        assert row.difference == pytest.approx(row.framework_recall - row.sampling_recall)
    assert len(detail) == 2 * sum(len(w.log) for w in worlds)


def test_a_detector_compared_with_itself_differs_by_zero() -> None:
    detail = pd.DataFrame(
        {
            "design": "attribute",
            "replicate": np.repeat([1, 2], 6),
            "violation_type": np.tile(["V01", "V01", "V01", "V24", "V24", "V24"], 2),
            "framework_at_operating_point": np.tile([1.0, 0.0, 1.0, 0.3, 0.2, 1.0], 2),
        }
    )
    detail["sampling_at_operating_point"] = detail["framework_at_operating_point"]
    out = per_type_sampling(detail, SETTINGS)
    assert (out["difference"] == 0).all() and (out["difference_ci_low"] == 0).all()
    assert (out["p_one_sided"] == 1.0).all() and not out["significant_after_holm"].any()


def test_calibration_table_matches_brier_and_perfect_ece() -> None:
    world = _world(9)
    table = calibration_table([world, world])[0].set_index("model")
    p = world.scores["xgboost_integrated"]
    assert table.loc["xgboost_integrated", "brier"] == pytest.approx(brier_score_loss(world.y, p))
    for name in CALIBRATED:
        world.scores[name] = world.y.astype(float)
    perfect = calibration_table([world, world])[0]
    assert (perfect["ece"] == 0).all() and (perfect["brier"] == 0).all()


def test_clean_burden_counts_every_flag_as_a_false_positive() -> None:
    world = _world(11)
    world.frame["label"] = 0
    table, summary = clean_burden(world, REG, tau=0.5)
    rows = table.set_index("driver")
    n = len(world.frame)
    assert summary["framework_flags"] == int(world.flags["framework"].sum())
    assert summary["framework_fp_per_1000"] == pytest.approx(1000 * world.flags["framework"].mean())
    assert rows.loc["L1-TDS-03", "entries"] == int((world.frame["flag_L1-TDS-03"] > 0).sum())
    assert not bool(rows.loc["L1-TDS-03", "flags_on_its_own"])  # interpretive: reported, never flags
    assert bool(rows.loc["L1-DE-01", "flags_on_its_own"])
    assert rows.loc["any (framework flag)", "per_1000_entries"] == pytest.approx(1000 * summary["framework_flags"] / n)


def test_error_analysis_lists_a_recorded_entry_once_and_ignores_the_fiscal_month() -> None:
    first, second = _world(13, "r1", 1, noise=0.9), _world(13, "r2", 2, noise=0.9)
    columns = ["log_amount", "fy_month", "flag_L1-TDS-03"]
    train = pd.DataFrame({"log_amount": np.linspace(0, 1, 20), "fy_month": 1.0, "flag_L1-TDS-03": 0.0})
    fp, fn = error_analysis([first, second], train, columns, top=50)
    assert fp["entry_id"].is_unique
    both = set(first.frame.index[(first.y == 0) & first.flags["framework"]])
    assert (fp.loc[fp["entry_id"].isin(both), "replicates_flagged"] == 2).all()
    assert not fp["explanation"].str.contains("fy_month").any()
    missed = sum(int((~violation_detected(w, w.flags["framework"], uses_layer2=True)).sum()) for w in (first, second))
    assert len(fn) == min(missed, 50)
    assert fn["probability"].is_monotonic_increasing


@dataclass
class _ColumnModel:
    """A stand-in for a trained model: its score is one feature column."""

    column: str
    threshold: Threshold

    def score(self, x: pd.DataFrame) -> np.ndarray:
        return x[self.column].to_numpy(dtype=float)

    def probability(self, x: pd.DataFrame) -> np.ndarray:
        return self.score(x)


def _trained(column: str = "p") -> ModelBundle:
    t = Threshold(0.5, 0.0, 0.0, 0.0, 0.0)
    models = {name: _ColumnModel(column, t) for name in ("isolation_forest", "xgboost_integrated")}
    return ModelBundle(models, t, {}, [column])


def test_score_world_and_robustness_helpers_follow_the_decision_rule() -> None:
    world = _world(17)
    world.flags, world.scores = {}, {}
    rng = np.random.default_rng(0)
    world.frame["p"] = np.where(world.y == 1, 0.9, rng.random(len(world.frame)) * 0.4)
    score_world(world, _trained(), REG)
    rules = (world.frame["flag_L1-DE-01"] > 0).to_numpy()
    assert (world.flags["L1"] == rules).all()
    assert (world.flags["framework"] == (rules | (world.frame["p"].to_numpy() >= 0.5))).all()
    # Rule-flagged entries rank above every entry flagged by probability alone.
    assert world.rank_score is not None
    assert world.rank_score[rules].min() > world.rank_score[~rules].max()
    hits = rb.type_hits(world)
    assert hits["framework"].all() and len(hits) == len(world.log)
    result = rb.evaluate_framework([world], _trained(), REG, 100, 0)
    assert result["framework_recall"] == 1.0 and result["recall_L3_types"] == 1.0
    assert result["entry_precision"] == 1.0 and result["tau"] == 0.5
