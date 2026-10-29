"""Run every Layer 1 rule over one world and return findings plus a coverage table."""

from __future__ import annotations

import logging
import time
from collections.abc import Callable
from dataclasses import dataclass

import pandas as pd

from ledgeraudit.layer1 import ledger, purchases, sales, stock, tds, vat
from ledgeraudit.layer1.base import LedgerView, Outcome, attach_entry_facts
from ledgeraudit.registry import Rule, concat_findings, make_findings

log = logging.getLogger(__name__)
Tables = dict[str, pd.DataFrame]
RuleFn = Callable[[LedgerView, Rule], Outcome]

RULES: dict[str, RuleFn] = {
    "L1-DE-01": ledger.de01_balanced,
    "L1-DE-02": ledger.de02_lines,
    "L1-CH-01": ledger.ch01_accounts,
    "L1-TB-01": ledger.tb01_rollup,
    "L1-VAT-01": vat.vat01_rate,
    "L1-VAT-02": vat.vat02_arithmetic,
    "L1-VAT-03": vat.vat03_exempt,
    "L1-VAT-04": vat.vat04_ledger_register,
    "L1-VAT-05": vat.vat05_input,
    "L1-VAT-06": vat.vat06_buyer_pan,
    "L1-VAT-07": vat.vat07_abbreviated,
    "L1-VAT-08": vat.vat08_electricity,
    "L1-NUM-01": vat.num01_numbering,
    "L1-CN-01": vat.cn01_credit_notes,
    "L1-PRC-01": sales.prc01_list_price,
    "L1-PAY-01": sales.pay01_settlement,
    "L1-AR-01": sales.ar01_receivables,
    "L1-CL-01": sales.cl01_credit_limit,
    "L1-ACC-01": sales.acc01_cutoff,
    "L1-STK-01": stock.stk01_ledger,
    "L1-STK-02": stock.stk02_negative,
    "L1-PUR-01": purchases.pur01_three_way,
    "L1-TDS-01": tds.tds01_rent,
    "L1-TDS-02": tds.tds02_payment,
    "L1-TDS-03": tds.tds03_contract,
    "L1-TDS-04": tds.tds04_deposit,
    "L1-FA-01": tds.fa01_depreciation,
}


@dataclass
class LayerResult:
    findings: pd.DataFrame
    coverage: pd.DataFrame


def run_layer1(tables: Tables, rules: dict[str, Rule], only: set[str] | None = None) -> LayerResult:
    view = LedgerView(tables)
    frames, coverage = [], []
    for rule_id, fn in RULES.items():
        if only is not None and rule_id not in only:
            continue
        rule = rules[rule_id]
        started = time.perf_counter()
        outcome = fn(view, rule)
        rows = attach_entry_facts(outcome.rows, view)
        findings = make_findings(rule, rows)
        frames.append(findings)
        coverage.append(
            {
                "rule_id": rule_id,
                "layer": 1,
                "severity": rule.severity,
                "verification": rule.current.verification,
                "basis": rule.basis,
                "testable_on_dataset": rule.testable_on_dataset,
                "records_evaluated": outcome.evaluated,
                "not_applicable": outcome.not_applicable,
                "findings": len(findings),
                "note": outcome.note,
                "seconds": round(time.perf_counter() - started, 3),
            }
        )
    result = LayerResult(concat_findings(frames), pd.DataFrame(coverage))
    log.info("layer 1: %d findings from %d rules", len(result.findings), len(coverage))
    return result
