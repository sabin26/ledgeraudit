"""Blind-injection test harness: blind types stay out of the main analysis, are injected on their own, and are
scored with day-level checkpoint credit only for audit-trail tampers."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from ledgeraudit.evaluate import blind
from ledgeraudit.evaluate.detectors import EvalWorld, decision_rules
from ledgeraudit.inject import catalogue
from ledgeraudit.inject import types_l2 as l2
from ledgeraudit.inject.base import fit_train_model
from ledgeraudit.inject.catalogue import CODES, ViolationType
from ledgeraudit.inject.pipeline import WorldSpec, inject_world, type_counts
from ledgeraudit.registry import load_registry
from tests.fixtures.builder import standard_ledger

REG = load_registry()
# A stand-in for a designed type: the V21 injector registered under a blind code.
STAND_IN = ViolationType("B99", "stand-in", "blind", "", frozenset(), "goods_payments", l2.v21_duplicate_payment)


def test_registered_blind_types_stay_out_of_the_main_analysis() -> None:
    for v in catalogue.BLIND:
        assert v.target_layer == "blind" and not v.rule_id and not v.expected_rules
        assert v.code not in CODES
    assert set(type_counts(3000, 0.03)) == set(CODES)


def test_inject_world_injects_only_the_blind_types(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(catalogue, "BLIND", (STAND_IN,))
    base = standard_ledger(seed=0, n_sales=60)
    je = base["journal_entries"]
    spec = WorldSpec("blind-test-r01", "test", 1, 0.05, 1.0, 7, only=blind.blind_codes())
    _, _, log = inject_world(
        base, spec, je[["entry_id", "business_date_ad"]], fit_train_model(base, set(je["entry_id"]))
    )
    assert len(log) > 0
    assert set(log["violation_type"]) == {"B99"}
    assert set(log["target_layer"]) == {"blind"} and set(log["rule_id"]) == {""}
    assert all(len(r) == 0 for r in log["expected_rules"])


def test_blind_specs_use_the_main_rate_and_seeds_of_their_own() -> None:
    from ledgeraudit.config import load_config
    from ledgeraudit.inject.pipeline import world_specs

    cfg = load_config()
    specs = blind.blind_specs(cfg, ("B01",))
    main = {s.seed for s in world_specs(cfg)}
    assert len(specs) == int(cfg["injection"]["test_replicates"])
    assert {s.split for s in specs} == {"test"} and {s.rate for s in specs} == {float(cfg["injection"]["rate"])}
    assert not main & {s.seed for s in specs} and len({s.seed for s in specs}) == len(specs)


def _world(replicate: int, rule: str) -> EvalWorld:
    """Four entries; B01 (contemporaneous) on e0 and on e1, B02 (audit tamper) on e2, which a checkpoint lists."""
    ids = [f"e{i}" for i in range(4)]
    frame = pd.DataFrame({"label": [1, 1, 1, 0], f"flag_{rule}": [1.0, 0, 0, 0]}, index=pd.Index(ids, name="entry_id"))
    log = pd.DataFrame(
        {
            "violation_type": ["B01", "B01", "B02"],
            "phase": ["contemporaneous", "contemporaneous", "tamper_naive"],
            "entries": [["e0"], ["e1"], ["e2"]],
        }
    )
    world = EvalWorld(f"blind-test-r{replicate:02d}", replicate, frame, log, {"e2"}, 1)
    p = np.array([0.1, 0.9, 0.0, 0.2])
    world.scores["xgboost_integrated"] = p
    world.flags["L1+L2"] = np.array([True, False, False, False])
    world.flags["L3 (framework model at tau)"] = p >= 0.5
    world.flags["framework"] = world.flags["L1+L2"] | world.flags["L3 (framework model at tau)"]
    return world


def test_checkpoint_credit_only_for_tampers_and_only_with_layer2() -> None:
    world = _world(1, "L1-DE-01")
    # A contemporaneous type on an entry the checkpoint lists gets no day-level credit.
    world.log = world.log.assign(entries=[["e2"], ["e1"], ["e2"]])
    none = np.zeros(4, dtype=bool)
    assert blind.detected(world, none, uses_layer2=True).tolist() == [False, False, True]
    assert blind.detected(world, none, uses_layer2=False).tolist() == [False, False, False]


def test_recall_table_and_drivers(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(catalogue, "BLIND", tuple(replace(STAND_IN, code=c) for c in ("B01", "B02")))
    l1, _ = decision_rules(REG)
    rule = l1[0]
    worlds = [_world(1, rule), _world(2, rule)]
    table = blind.recall_table(worlds, 200, 1).set_index("violation_type")
    b01 = table.loc["B01"]
    assert b01["violations"] == 4
    assert b01["framework_recall"] == 1.0 and b01["l1_l2_recall"] == 0.5 and b01["l3_recall"] == 0.5
    assert b01["found_only_through_layer3"] == 0.5
    b02 = table.loc["B02"]
    assert b02["framework_recall"] == 1.0 and b02["l1_l2_recall"] == 1.0 and b02["l3_recall"] == 0.0
    assert table.loc["all blind types", "violations"] == 6
    assert table.loc["all blind types", "framework_recall"] == 1.0
    assert table.loc["B01", "name"] == "stand-in"
    columns = ["a", "b", "c", "d"]
    values = np.array([[0.0, 0, 0, 0], [0.1, -2.0, 0.5, 0.0], [0, 0, 0, 0], [0, 0, 0, 0]])
    out = blind.drivers(worlds, [values, values], columns, 0.5, REG)
    rules = out[(out["violation_type"] == "B01") & (out["evidence"] == "decision rule")]
    assert rules["driver"].tolist() == [rule] and rules["caught"].tolist() == [4] and rules["share"].tolist() == [0.5]
    shap = out[(out["violation_type"] == "B01") & (out["evidence"] == "top-3 SHAP feature")]
    assert shap["driver"].tolist() == ["a", "b", "c"] and set(shap["caught"]) == {2} and set(shap["share"]) == {1.0}
    tamper = out[out["violation_type"] == "B02"]
    assert tamper["driver"].tolist() == [blind.CHECKPOINT]
