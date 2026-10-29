"""Detectors evaluated on a world: the layers, each Layer 3 model at its validation threshold, and the
framework decision rule (docs/analysis_plan.md §4). All thresholds come from the validation world."""

from __future__ import annotations

import json
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from ledgeraudit.features.build import FLAG_PREFIX
from ledgeraudit.models.bundle import ModelBundle
from ledgeraudit.models.data import align
from ledgeraudit.registry import Rule

AUDIT_TAMPER = ("V18", "V19", "V20")
SEVERITY_RANK = {"critical": 0, "high": 1, "medium": 2, "low": 3, "info": 4}


@dataclass
class EvalWorld:
    name: str
    replicate: int
    frame: pd.DataFrame
    log: pd.DataFrame
    segment_entries: set[str]
    segment_days: int
    flags: dict[str, np.ndarray] = field(default_factory=dict)
    scores: dict[str, np.ndarray] = field(default_factory=dict)
    rank_score: np.ndarray | None = None
    # Entry amount (debit total) in integer paisa from the world's journal, aligned with `frame`.
    amount_paisa: np.ndarray | None = None

    @property
    def y(self) -> np.ndarray:
        return self.frame["label"].to_numpy(dtype=int)


def segment_entries(findings: pd.DataFrame) -> tuple[set[str], int]:
    seg = findings[findings["rule_id"] == "L2-AT-02"]
    entries: set[str] = set()
    for evidence in seg["evidence"]:
        entries.update(json.loads(evidence).get("entries_in_segment", []))
    return entries, len(seg)


def decision_rules(registry: dict[str, Rule], *, downgrade_secondary: bool = False) -> tuple[list[str], list[str]]:
    """Layer 1 and Layer 2 rule ids whose firing flags an entry."""
    l1 = [
        r
        for r, x in registry.items()
        if x.layer == 1
        and x.severity in ("critical", "high")
        and not (downgrade_secondary and x.current.verification == "secondary")
    ]
    l2 = [r for r, x in registry.items() if x.layer == 2 and x.category in ("integrity", "chronology")]
    return l1, l2


def any_flag(frame: pd.DataFrame, rules: list[str]) -> np.ndarray:
    cols = [f"{FLAG_PREFIX}{r}" for r in rules if f"{FLAG_PREFIX}{r}" in frame]
    if not cols:
        return np.zeros(len(frame), dtype=bool)
    return (frame[cols].fillna(0).to_numpy() > 0).any(axis=1)


def entry_severity(frame: pd.DataFrame, registry: dict[str, Rule]) -> np.ndarray:
    """Most severe decision rule that fired on each entry (5 = none)."""
    out = np.full(len(frame), 5)
    l1, l2 = decision_rules(registry)
    for rule_id in [*l1, *l2]:
        col = f"{FLAG_PREFIX}{rule_id}"
        if col in frame:
            fired = frame[col].fillna(0).to_numpy() > 0
            out = np.where(fired, np.minimum(out, SEVERITY_RANK[registry[rule_id].severity]), out)
    return out


def score_world(world: EvalWorld, bundle: ModelBundle, registry: dict[str, Rule]) -> None:
    """Fill flags and scores for every detector."""
    models, columns = bundle.models, bundle.train_columns
    frame = align(world.frame, columns)
    frame = frame.assign(if_score=models["isolation_forest"].score(frame))
    for name, model in models.items():
        if model.threshold is None:
            raise ValueError(f"model {name} has no validation threshold; run `make train`")
        p = model.probability(frame)
        world.scores[name] = p
        world.flags[name] = p >= model.threshold.value
    l1, l2 = decision_rules(registry)
    l1_down, _ = decision_rules(registry, downgrade_secondary=True)
    world.flags["L1"] = any_flag(frame, l1)
    world.flags["L2"] = any_flag(frame, l2)
    world.flags["L1+L2"] = world.flags["L1"] | world.flags["L2"]
    tau = bundle.tau
    p_int = world.scores["xgboost_integrated"]
    world.flags["L3 (framework model at tau)"] = p_int >= tau
    world.flags["framework"] = world.flags["L1+L2"] | (p_int >= tau)
    world.flags["framework, secondary rules downgraded"] = any_flag(frame, l1_down) | world.flags["L2"] | (p_int >= tau)
    severity = entry_severity(frame, registry)
    world.rank_score = np.where(world.flags["L1+L2"], 10.0 + (5 - severity), 0.0) + p_int
    world.scores["framework"] = world.rank_score


def violation_detected(world: EvalWorld, flagged: np.ndarray, *, uses_layer2: bool) -> np.ndarray:
    """Per injection in the world: flagged if any touched entry is flagged; V18-V20 also count as detected when
    a checkpoint finding localises them to a day (only for detectors that include Layer 2)."""
    flagged_entries = set(world.frame.index[flagged])
    out = []
    for types, entries in zip(world.log["violation_type"], world.log["entries"], strict=True):
        touched = set(entries)
        hit = bool(touched & flagged_entries)
        if not hit and uses_layer2 and types in AUDIT_TAMPER:
            hit = bool(touched & world.segment_entries)
        out.append(hit)
    return np.array(out, dtype=bool)


LAYER2_DETECTORS = ("L2", "L1+L2", "framework", "framework, secondary rules downgraded")


def recall_at_k(world: EvalWorld, k: int, order: np.ndarray | None = None) -> np.ndarray:
    """Violations found when reviewing the k highest-ranked units: flagged checkpoint days first (critical), then
    entries by severity and probability. `order` (entry positions, best first) replaces that entry ranking; by
    default ties keep entry order."""
    assert world.rank_score is not None
    days = min(world.segment_days, k)
    if order is None:
        order = np.argsort(-world.rank_score, kind="stable")
    order = order[: max(k - days, 0)]
    reviewed = np.zeros(len(world.frame), dtype=bool)
    reviewed[order] = True
    reviewed_entries = set(world.frame.index[reviewed])
    out = []
    for types, entries in zip(world.log["violation_type"], world.log["entries"], strict=True):
        touched = set(entries)
        hit = bool(touched & reviewed_entries) or (
            days > 0 and types in AUDIT_TAMPER and bool(touched & world.segment_entries)
        )
        out.append(hit)
    return np.array(out, dtype=bool)
