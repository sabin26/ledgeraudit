"""Run every Layer 2 analytic over one world and return findings plus a coverage table."""

from __future__ import annotations

import logging
import time

import pandas as pd

from ledgeraudit.layer1.base import LedgerView, Outcome, attach_entry_facts
from ledgeraudit.layer1.engine import LayerResult
from ledgeraudit.layer2 import analytics, chain, chronology, integrity
from ledgeraudit.layer2.analytics import Reference
from ledgeraudit.registry import Rule, concat_findings, make_findings

log = logging.getLogger(__name__)
Tables = dict[str, pd.DataFrame]

ORDER = (
    "L2-AT-01",
    "L2-AT-02",
    "L2-AT-03",
    "L2-CHR-01",
    "L2-CHR-02",
    "L2-MAT-01",
    "L2-AN-01",
    "L2-DUP-01",
    "L2-BEN-01",
    "L2-JE-01",
    "L2-SOD-01",
)


def run_layer2(
    tables: Tables,
    rules: dict[str, Rule],
    reference: Reference,
    anchors: pd.DataFrame | None,
    population: set[str] | None = None,
    only: set[str] | None = None,
) -> LayerResult:
    """`population` restricts the statistical analytics (NSA 520, Benford) to the clean population; the
    integrity and chronology checks read the complete recorded ledger (docs/decisions.md D-04)."""
    view = LedgerView(tables)
    payload = chain.payloads(tables["audit_events"].reset_index(drop=True))
    calls = {
        "L2-AT-01": lambda r: integrity.at01_chain(view, r, payload),
        "L2-AT-02": lambda r: integrity.at02_checkpoints(view, r, anchors, payload),
        "L2-AT-03": lambda r: integrity.at03_coverage(view, r),
        "L2-CHR-01": lambda r: chronology.chr01_chronology(view, r),
        "L2-CHR-02": lambda r: chronology.chr02_closed_period(view, r),
        "L2-MAT-01": lambda r: analytics.mat01_materiality(view, r, reference),
        "L2-AN-01": lambda r: analytics.an01_analytics(view, r, reference, population),
        "L2-DUP-01": lambda r: analytics.dup01_duplicates(view, r),
        "L2-BEN-01": lambda r: analytics.ben01_benford(view, r, population),
        "L2-JE-01": lambda r: analytics.je01_risk(view, r, reference),
        "L2-SOD-01": lambda r: analytics.sod01_segregation(view, r),
    }
    frames, coverage = [], []
    for rule_id in ORDER:
        if only is not None and rule_id not in only:
            continue
        rule = rules[rule_id]
        started = time.perf_counter()
        outcome: Outcome = calls[rule_id](rule)
        findings = make_findings(rule, attach_entry_facts(outcome.rows, view))
        frames.append(findings)
        coverage.append(
            {
                "rule_id": rule_id,
                "layer": 2,
                "category": rule.category,
                "severity": rule.severity,
                "verification": rule.current.verification,
                "testable_on_dataset": rule.testable_on_dataset,
                "records_evaluated": outcome.evaluated,
                "not_applicable": outcome.not_applicable,
                "findings": len(findings),
                "note": outcome.note,
                "seconds": round(time.perf_counter() - started, 3),
            }
        )
    result = LayerResult(concat_findings(frames), pd.DataFrame(coverage))
    log.info("layer 2: %d findings from %d analytics", len(result.findings), len(coverage))
    return result
