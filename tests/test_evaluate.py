"""The framework decision rule, violation-level detection with checkpoint credit, recall@k and the H1 verdict."""

from __future__ import annotations

import numpy as np
import pandas as pd

from ledgeraudit.evaluate.detectors import (
    EvalWorld,
    any_flag,
    decision_rules,
    entry_severity,
    recall_at_k,
    violation_detected,
)
from ledgeraudit.evaluate.run import h1_verdict
from ledgeraudit.registry import load_registry

REG = load_registry()


def _world() -> EvalWorld:
    frame = pd.DataFrame(
        {
            "label": [1, 1, 0, 0, 1],
            "flag_L1-DE-01": [1, 0, 0, 0, 0],
            "flag_L1-CL-01": [0, 1, 1, 0, 0],
            "flag_L2-AT-01": [0, 0, 0, 0, 0],
        },
        index=pd.Index(["e1", "e2", "e3", "e4", "e5"], name="entry_id"),
    )
    log = pd.DataFrame(
        {
            "violation_type": ["V01", "V25", "V19"],
            "entries": [["e1"], ["e2"], ["e5"]],
        }
    )
    return EvalWorld("w", 1, frame, log, segment_entries={"e5"}, segment_days=1)


def test_decision_rules_follow_severity_and_category() -> None:
    l1, l2 = decision_rules(REG)
    assert "L1-DE-01" in l1 and "L1-VAT-01" in l1
    assert not {"L1-VAT-07", "L1-VAT-08", "L1-TDS-03", "L1-CL-01"} & set(l1)
    assert "L2-AT-01" in l2 and "L2-DUP-01" in l2
    assert not {"L2-MAT-01", "L2-BEN-01", "L2-SOD-01", "L2-JE-01"} & set(l2)
    down, _ = decision_rules(REG, downgrade_secondary=True)
    assert "L1-DE-01" not in down and "L1-DE-02" in down


def test_any_flag_and_severity_ignore_non_decision_rules() -> None:
    world = _world()
    l1, _ = decision_rules(REG)
    assert any_flag(world.frame, l1).tolist() == [True, False, False, False, False]
    assert any_flag(world.frame, ["L1-NOT-THERE"]).tolist() == [False] * 5
    severity = entry_severity(world.frame, REG)
    assert severity[0] == 0  # critical
    assert (severity[1:] == 5).all()  # credit-limit exceedances never flag


def test_violation_detected_gives_checkpoint_credit_only_with_layer2() -> None:
    world = _world()
    flagged = np.array([True, False, False, False, False])
    assert violation_detected(world, flagged, uses_layer2=False).tolist() == [True, False, False]
    assert violation_detected(world, flagged, uses_layer2=True).tolist() == [True, False, True]


def test_recall_at_k_reviews_checkpoint_days_first() -> None:
    world = _world()
    world.rank_score = np.array([0.1, 0.9, 0.2, 0.0, 0.0])
    # k = 1: the one flagged day is reviewed, no entry.
    assert recall_at_k(world, 1).tolist() == [False, False, True]
    # k = 2: the day and the highest-ranked entry (e2).
    assert recall_at_k(world, 2).tolist() == [False, True, True]


def test_h1_verdict_requires_both_conditions() -> None:
    detection = pd.DataFrame(
        {"detector": ["framework"], "violation_recall": [0.8], "recall_ci_low": [0.75], "recall_ci_high": [0.85]}
    )
    above = pd.DataFrame({"difference_ci_low": [0.1, 0.2]})
    mixed = pd.DataFrame({"difference_ci_low": [0.1, -0.01]})
    assert h1_verdict(detection, above)["verdict"] == "supported"
    assert h1_verdict(detection, mixed)["verdict"] == "partly supported"
    low = detection.assign(violation_recall=0.6)
    assert h1_verdict(low, mixed)["verdict"] == "not supported"
    assert h1_verdict(low, above)["verdict"] == "partly supported"
