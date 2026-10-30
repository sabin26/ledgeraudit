"""The violation catalogue: target layer, violated rule, the rules each type may legitimately trigger,
its carrier pool and its injector. Rule-detectable types target Layer 1, audit and analytics types target
Layer 2, and the subtle types are built so that no deterministic decision rule fires."""

from __future__ import annotations

from dataclasses import dataclass
from functools import partial

import numpy as np

from ledgeraudit.inject import types_l1 as l1
from ledgeraudit.inject import types_l2 as l2
from ledgeraudit.inject import types_subtle as l3
from ledgeraudit.inject.base import Injector, Plan, Record
from ledgeraudit.inject.ops import World


@dataclass(frozen=True)
class ViolationType:
    code: str
    name: str
    target_layer: str
    rule_id: str
    expected_rules: frozenset[str]
    pool: str
    injector: Injector
    phase: str = "contemporaneous"  # contemporaneous | tamper_rehash | tamper_naive


def _v19(rechained: bool) -> Injector:
    def run(world: World, rng: np.random.Generator, plan: Plan) -> tuple[World, list[Record]]:
        return l2.v19_deleted_commit(world, rng, plan, rechained=rechained)

    return run


def _t(
    code: str,
    name: str,
    layer: str,
    rule: str,
    expected: set[str],
    pool: str,
    fn: Injector,
    phase: str = "contemporaneous",
) -> ViolationType:
    return ViolationType(code, name, layer, rule, frozenset(expected), pool, fn, phase)


CATALOGUE: tuple[ViolationType, ...] = (
    _t("V01", "unbalanced entry", "L1", "L1-DE-01", {"L1-DE-01"}, "entries_v01", l1.v01_unbalanced),
    _t(
        "V02",
        "invalid or non-posting account",
        "L1",
        "L1-CH-01",
        {"L1-CH-01"},
        "invoices",
        l1.v02_invalid_account,
    ),
    _t(
        "V03",
        "wrong VAT rate or rounding manipulation",
        "L1",
        "L1-VAT-01",
        {"L1-VAT-01"},
        "counter_vat13",
        l1.v03_wrong_vat,
    ),
    _t(
        "V04",
        "register-ledger VAT mismatch",
        "L1",
        "L1-VAT-04",
        {"L1-VAT-04"},
        "invoices_with_vat",
        l1.v04_ledger_register,
    ),
    _t(
        "V05",
        "VAT on an exempt line or none on a VAT13 line",
        "L1",
        "L1-VAT-03",
        {"L1-VAT-03", "L1-VAT-01"},
        "counter_invoices",
        l1.v05_exempt_vat,
    ),
    _t(
        "V06",
        "VAT-registered buyer's PAN removed",
        "L1",
        "L1-VAT-06",
        {"L1-VAT-06"},
        "registered_buyers",
        l1.v06_buyer_pan,
    ),
    _t("V07", "numbering gap", "L1", "L1-NUM-01", {"L1-NUM-01"}, "invoices_numbered", l1.v07_numbering),
    _t(
        "V08",
        "invalid credit note",
        "L1",
        "L1-CN-01",
        {"L1-CN-01", "L1-AR-01"},
        "credit_notes",
        l1.v08_credit_note,
    ),
    _t(
        "V09",
        "rent TDS omitted or at the wrong rate",
        "L1",
        "L1-TDS-01",
        {"L1-TDS-01"},
        "rent_payments",
        l1.v09_rent_tds,
    ),
    _t(
        "V10",
        "input VAT on a non-claimable expense or with no supplier PAN",
        "L1",
        "L1-VAT-05",
        {"L1-VAT-05"},
        "input_vat",
        l1.v10_input_vat,
    ),
    _t(
        "V11",
        "sale without its COGS / stock pair",
        "L1",
        "L1-STK-01",
        {"L1-STK-01"},
        "invoices",
        l1.v11_missing_cogs,
    ),
    _t(
        "V12",
        "cut-off date mismatch or due date before invoice date",
        "L1",
        "L1-ACC-01",
        {"L1-ACC-01"},
        "invoices_no_cn",
        l1.v12_cutoff,
    ),
    _t(
        "V13",
        "off-list unit price",
        "L1",
        "L1-PRC-01",
        {"L1-PRC-01"},
        "counter_invoices",
        l1.v13_off_list_price,
    ),
    _t("V14", "three-way-match break", "L1", "L1-PUR-01", {"L1-PUR-01"}, "bills", l1.v14_three_way),
    _t(
        "V15",
        "stock-ledger break",
        "L1",
        "L1-STK-01",
        {"L1-STK-01", "L1-STK-02"},
        "invoices",
        l1.v15_stock_ledger,
    ),
    _t("V16", "receivable subledger break", "L1", "L1-AR-01", {"L1-AR-01"}, "receivables", l1.v16_receivables),
    _t(
        "V17",
        "back-dated entry into a prior VAT period",
        "L2",
        "L2-CHR-01",
        {"L2-CHR-01", "L2-CHR-02"},
        "backdatable",
        l2.v17_backdated,
    ),
    _t(
        "V18",
        "naive audit-event edit",
        "L2",
        "L2-AT-01",
        {"L2-AT-01", "L2-AT-02"},
        "entries_any",
        l2.v18_naive_edit,
        "tamper_naive",
    ),
    _t(
        "V19",
        "deleted journal.commit (re-chained variant)",
        "L2",
        "L2-AT-03",
        {"L2-AT-01", "L2-AT-02", "L2-AT-03"},
        "entries_any",
        _v19(True),
        "tamper_rehash",
    ),
    _t(
        "V19",
        "deleted journal.commit (naive variant)",
        "L2",
        "L2-AT-03",
        {"L2-AT-01", "L2-AT-02", "L2-AT-03"},
        "entries_any",
        _v19(False),
        "tamper_naive",
    ),
    _t(
        "V20",
        "full re-hash tamper",
        "L2",
        "L2-AT-02",
        {"L2-AT-02"},
        "entries_any",
        l2.v20_full_rehash,
        "tamper_rehash",
    ),
    _t(
        "V21",
        "duplicate supplier payment",
        "L2",
        "L2-DUP-01",
        {"L2-DUP-01"},
        "goods_payments",
        l2.v21_duplicate_payment,
    ),
    _t(
        "V22",
        "expense or payment split below a threshold",
        "L2",
        "L2-DUP-01",
        {"L2-DUP-01"},
        "splittable",
        l2.v22_split,
    ),
    _t(
        "V23",
        "manual journal crediting revenue with consistent VAT",
        "L2",
        "L2-JE-01",
        {"L2-JE-01", "L2-AT-03", "L1-VAT-04"},
        "none",
        l2.v23_manual_revenue,
    ),
    _t("V24", "unusual quantity at list price", "L3", "", set(), "counter_invoices", l3.v24_quantities),
    _t(
        "V25",
        "unusual but balanced account combination",
        "L3",
        "",
        set(),
        "reclassifiable",
        l3.v25_account_combination,
    ),
    _t("V26", "abnormal discount concentration", "L3", "", set(), "discount_groups", l3.v26_discounts),
    _t("V27", "round-amount receipt out of character", "L3", "", set(), "receipts", l3.v27_round_receipts),
    _t("V28", "cut-off manipulation pattern", "L3", "", set(), "customers", l3.v28_cutoff_pattern),
    _t(
        "V29",
        "fictitious credit sale to a dormant customer",
        "L3",
        "",
        set(),
        "customers",
        l3.v29_dormant_sales,
    ),
    _t("V30", "supplier cost creep", "L3", "", set(), "bills", l3.v30_cost_creep),
)

# The blind-injection types (docs/blind_test_protocol.md): designed by someone who has not seen the rules, the
# analytics or the features, registered with target layer "blind", no violated rule and no expected rules, and
# injected only into the blind test worlds (`ledgeraudit blind`), never into the main analysis's worlds. Empty
# until a designer has written them.
BLIND: tuple[ViolationType, ...] = ()

CODES: tuple[str, ...] = tuple(dict.fromkeys(v.code for v in CATALOGUE))
SUBTLE: tuple[str, ...] = tuple(v.code for v in CATALOGUE if v.target_layer == "L3")


def by_code(code: str) -> list[ViolationType]:
    return [v for v in (*CATALOGUE, *BLIND) if v.code == code]


__all__ = ["BLIND", "CATALOGUE", "CODES", "SUBTLE", "ViolationType", "by_code", "partial"]
