"""Withholding tax: L1-TDS-01 (rent, versioned), L1-TDS-02, L1-TDS-03 (s.89, interpretive), L1-TDS-04;
and L1-FA-01 (depreciation; not testable on the dataset)."""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd

from ledgeraudit.layer1.base import LedgerView, Outcome, evidence_from, no_rows
from ledgeraudit.money import apply_rate
from ledgeraudit.registry import Rule

log = logging.getLogger(__name__)


def _concat(parts: list[pd.DataFrame]) -> pd.DataFrame:
    parts = [p for p in parts if not p.empty]
    return pd.concat(parts, ignore_index=True) if parts else no_rows()


def rent_allocations(view: LedgerView) -> pd.DataFrame:
    """Allocations paying a rent expense (account 6100) or made under the RESIDENT_RENT rule."""
    t = view.t
    pay = t["supplier_payments"][
        ["payment_id", "payment_date", "withholding_rule", "entry_id", "supplier_party_code"]
    ]
    alloc = t["supplier_payment_allocations"].merge(pay, on="payment_id", how="left")
    expenses = t["purchase_expenses"].set_index("expense_id")
    alloc["expense_account"] = alloc["expense_id"].map(expenses["expense_account_code"]).fillna("")
    alloc["expense_subtotal"] = alloc["expense_id"].map(expenses["subtotal"])
    return alloc[(alloc["expense_account"] == "6100") | (alloc["withholding_rule"] == "RESIDENT_RENT")]


def tds01_rent(view: LedgerView, rule: Rule) -> Outcome:
    rent = rent_allocations(view).copy()
    if rent.empty:
        return Outcome(no_rows(), 0)
    resolved = rule.resolve_series(rent["payment_date"])
    rent["rule_version"] = resolved["rule_version"].to_numpy()
    rent["applicability"] = resolved["applicability"].to_numpy()
    applicable = rent[rent["applicability"] != "not_applicable"].copy()
    versions = {v.version: v for v in rule.versions}
    applicable["rate_bp"] = applicable["rule_version"].map(lambda v: int(versions[v].parameters["rate_bp"]))
    # Legal form is not exported: the landlord is assumed to be an entity; proviso (5)(b) never applies.
    log.info("L1-TDS-01: %d rent allocations; landlord legal form absent, assumed entity", len(applicable))
    base = applicable["expense_subtotal"].fillna(applicable["withholding_base"]).astype("int64")
    expected = np.sign(base) * ((base.abs() * applicable["rate_bp"] + 5000) // 10000)
    applicable["expected_tds"] = expected.astype("int64")
    applicable["base"] = base
    bad = applicable[
        ((applicable["withholding"] - applicable["expected_tds"]).abs() > 1)
        | (applicable["withholding_base"] != applicable["base"])
    ]
    rows = pd.DataFrame(
        {
            "entity_id": bad["payment_id"]
            + "/"
            + bad["expense_id"].where(bad["expense_id"] != "", bad["bill_id"]),
            "entity_type": "supplier_payment_allocation",
            "entry_id": bad["entry_id"],
            "document_ref": bad["supplier_invoice_number"],
            "rule_version": bad["rule_version"],
            "verification": bad["applicability"].map(
                {"applicable": versions[rule.current.version].verification, "unverified": "unverified"}
            ),
            "expected": "rent TDS "
            + bad["expected_tds"].astype("str")
            + " paisa ("
            + (bad["rate_bp"] / 100).astype("str")
            + " % of "
            + bad["base"].astype("str")
            + ")",
            "observed": "withheld "
            + bad["withholding"].astype("str")
            + " on base "
            + bad["withholding_base"].astype("str")
            + " ("
            + bad["withholding_rule"]
            + ")",
            "amount_paisa": (bad["expected_tds"] - bad["withholding"]).abs(),
            "evidence": evidence_from(
                bad,
                [
                    "withholding_rule",
                    "withholding_base",
                    "withholding",
                    "expected_tds",
                    "supplier_party_code",
                ],
            ),
        }
    )
    return Outcome(
        rows if not rows.empty else no_rows(),
        len(applicable),
        int((rent["applicability"] == "not_applicable").sum()),
        note="landlord legal form absent: assumed entity (proviso (5)(b) not applied)",
    )


def tds02_payment(view: LedgerView, rule: Rule) -> Outcome:
    t = view.t
    pay = t["supplier_payments"].set_index("payment_id")
    alloc = t["supplier_payment_allocations"].groupby("payment_id")[["amount", "withholding"]].sum()
    frame = pay.merge(alloc, left_index=True, right_index=True, how="left", suffixes=("", "_alloc"))
    frame = frame.fillna({"amount_alloc": 0, "withholding_alloc": 0})
    frame["tds_posted"] = -view.account_net("2110").reindex(frame["entry_id"]).to_numpy()
    frame["payable_posted"] = view.account_net("2000").reindex(frame["entry_id"]).to_numpy()
    lines = t["journal_lines"]
    funding = lines.merge(frame.reset_index()[["entry_id", "funding_account_code"]], on="entry_id")
    funding = funding[funding["account_code"] == funding["funding_account_code"]]
    paid_out = (funding["credit"] - funding["debit"]).groupby(funding["entry_id"]).sum()
    frame["paid_out"] = paid_out.reindex(frame["entry_id"]).fillna(0).astype("int64").to_numpy()
    bad = frame[
        (frame["withholding"] != frame["withholding_alloc"])
        | (frame["tds_posted"] != frame["withholding"])
        | (frame["amount"] != frame["amount_alloc"])
        | (frame["payable_posted"] != frame["amount"])
        | (frame["paid_out"] != frame["amount"] - frame["withholding"])
    ].reset_index()
    rows = pd.DataFrame(
        {
            "entity_id": bad["payment_id"],
            "entity_type": "supplier_payment",
            "entry_id": bad["entry_id"],
            "document_ref": bad["reference"],
            "expected": "TDS = allocations' TDS "
            + bad["withholding_alloc"].astype("int64").astype("str")
            + " = 2110 posting; net paid = amount - TDS",
            "observed": "TDS "
            + bad["withholding"].astype("str")
            + ", 2110 "
            + bad["tds_posted"].astype("str")
            + ", paid "
            + bad["paid_out"].astype("str"),
            "amount_paisa": (bad["withholding"] - bad["withholding_alloc"]).abs().astype("int64")
            + (bad["tds_posted"] - bad["withholding"]).abs(),
            "evidence": evidence_from(
                bad, ["amount", "amount_alloc", "withholding", "withholding_alloc", "tds_posted", "paid_out"]
            ),
        }
    )
    return Outcome(rows if not rows.empty else no_rows(), len(frame))


def goods_payments_by_contract(view: LedgerView) -> pd.DataFrame:
    """Supplier-payment amounts allocated to goods bills, with the purchase order each bill belongs to."""
    t = view.t
    pay = t["supplier_payments"][
        ["payment_id", "payment_date", "supplier_party_code", "entry_id", "reference"]
    ]
    alloc = t["supplier_payment_allocations"]
    alloc = alloc[alloc["bill_id"] != ""].merge(pay, on="payment_id", how="left")
    bill_po = (
        t["purchase_bill_lines"][["bill_id", "goods_receipt_line_id"]]
        .merge(
            t["goods_receipt_lines"][["goods_receipt_line_id", "goods_receipt_id"]],
            on="goods_receipt_line_id",
        )
        .merge(t["goods_receipts"][["goods_receipt_id", "purchase_order_id"]], on="goods_receipt_id")
        .drop_duplicates("bill_id")
        .set_index("bill_id")["purchase_order_id"]
    )
    alloc["contract"] = alloc["bill_id"].map(bill_po).fillna("bill:" + alloc["bill_id"])
    return alloc


def _aggregate(frame: pd.DataFrame, key: str, days: int) -> pd.Series:
    """Payment amount plus same-key payments in the previous `days` days (s.89(2))."""
    out = pd.Series(0, index=frame.index, dtype="int64")
    for _, group in frame.sort_values("payment_date", kind="stable").groupby(key):
        dates = group["payment_date"].to_numpy()
        amounts = group["amount"].to_numpy()
        for i, idx in enumerate(group.index):
            window = (dates <= dates[i]) & (dates > dates[i] - np.timedelta64(days, "D"))
            out[idx] = int(amounts[window].sum())
    return out


def tds03_contract(view: LedgerView, rule: Rule) -> Outcome:
    p = rule.params()
    rate, threshold, days = int(p["rate_bp"]), int(p["threshold_paisa"]), int(p["aggregation_days"])
    alloc = goods_payments_by_contract(view)
    if alloc.empty:
        return Outcome(no_rows(), 0)
    alloc["aggregate"] = _aggregate(alloc, "contract", days)
    no_tds = alloc[(alloc["withholding"] == 0) & (alloc["aggregate"] > threshold)].copy()
    no_tds["expected_tds"] = apply_rate(no_tds["amount"], rate)
    rows = pd.DataFrame(
        {
            "entity_id": no_tds["payment_id"] + "/" + no_tds["bill_id"],
            "entity_type": "supplier_payment_allocation",
            "entry_id": no_tds["entry_id"],
            "document_ref": no_tds["reference"],
            "expected": "if a purchase order is a 'deed or contract': TDS 1.5 % = "
            + no_tds["expected_tds"].astype("str")
            + " paisa",
            "observed": "no TDS; contract payments in 10 days "
            + no_tds["aggregate"].astype("str")
            + " paisa",
            "amount_paisa": no_tds["expected_tds"],
            "evidence": evidence_from(
                no_tds, ["supplier_party_code", "contract", "amount", "aggregate", "withholding"]
            ),
        }
    )
    return Outcome(
        rows if not rows.empty else no_rows(), len(alloc), note="contract = purchase order; interpretive"
    )


def tds03_sensitivity(view: LedgerView, threshold: int, days: int) -> dict[str, int]:
    """How the interpretive s.89 count moves with the reading of 'contract'."""
    pay = view.t["supplier_payments"]
    goods = pay[(pay["withholding_rule"] == "EXEMPT_PAYMENT") & (pay["withholding"] == 0)]
    alloc = goods_payments_by_contract(view)
    alloc = alloc[alloc["withholding"] == 0].copy()
    alloc["aggregate_po"] = _aggregate(alloc, "contract", days)
    by_payment = alloc.groupby("payment_id", as_index=False).agg(
        amount=("amount", "sum"),
        payment_date=("payment_date", "first"),
        supplier=("supplier_party_code", "first"),
    )
    by_payment["aggregate_supplier"] = _aggregate(by_payment, "supplier", days)
    return {
        "goods_and_utility_payments_without_tds": len(goods),
        "payments_above_threshold_on_their_own": int((goods["amount"] > threshold).sum()),
        "payments_above_threshold_per_purchase_order_10_days": int(
            alloc.loc[alloc["aggregate_po"] > threshold, "payment_id"].nunique()
        ),
        "payments_above_threshold_per_supplier_10_days": int(
            (by_payment["aggregate_supplier"] > threshold).sum()
        ),
    }


def tds04_deposit(view: LedgerView, rule: Rule) -> Outcome:
    deposits = view.t.get("tds_deposits")
    if deposits is None:
        return Outcome(no_rows(), 0, note="no TDS deposit records in the data: not testable on the dataset")
    days = int(rule.params()["deposit_days"])
    entries = view.entries.set_index("entry_id")
    posted = -view.account_net("2110")
    withheld = posted[posted > 0].rename("withheld").to_frame()
    withheld["bs_period"] = entries.loc[withheld.index, "bs_period"].to_numpy()
    month_end = view.t["calendar"].groupby(["bs_year", "bs_month"], as_index=False)["ad_date"].max()
    labels = month_end["bs_year"].astype("str") + "-" + month_end["bs_month"].astype("str").str.zfill(2)
    period_end = dict(zip(labels, month_end["ad_date"], strict=True))
    due = withheld.groupby("bs_period")["withheld"].sum().rename("withheld").reset_index()
    due["deadline"] = due["bs_period"].map(period_end) + pd.Timedelta(days=days)
    paid = deposits.groupby("bs_period").agg(deposited=("amount_paisa", "sum"), last=("deposited_on", "max"))
    frame = due.merge(paid, left_on="bs_period", right_index=True, how="left").fillna({"deposited": 0})
    bad = frame[(frame["deposited"] < frame["withheld"]) | (frame["last"] > frame["deadline"])]
    rows = pd.DataFrame(
        {
            "entity_id": bad["bs_period"],
            "entity_type": "tds_period",
            "entry_id": "",
            "bs_period": bad["bs_period"],
            "expected": "deposit "
            + bad["withheld"].astype("str")
            + " paisa by "
            + bad["deadline"].dt.strftime("%Y-%m-%d"),
            "observed": "deposited "
            + bad["deposited"].astype("int64").astype("str")
            + " by "
            + bad["last"].astype("str"),
            "amount_paisa": (bad["withheld"] - bad["deposited"]).clip(lower=0).astype("int64"),
            "evidence": evidence_from(bad, ["withheld", "deposited"]),
        }
    )
    return Outcome(rows if not rows.empty else no_rows(), len(frame))


def fa01_depreciation(view: LedgerView, rule: Rule) -> Outcome:
    assets = view.t.get("fixed_assets")
    if assets is None:
        return Outcome(no_rows(), 0, note="no fixed assets in the data: not testable on the dataset")
    expected = (assets["opening_wdv_paisa"] * assets["rate_bp"] + 5000) // 10000
    wrong = assets["depreciation_paisa"] != expected
    bad = assets[wrong].assign(expected=expected[wrong])
    rows = pd.DataFrame(
        {
            "entity_id": bad["asset_pool"],
            "entity_type": "asset_pool",
            "entry_id": "",
            "expected": "depreciation " + bad["expected"].astype("str") + " paisa (rate x opening WDV)",
            "observed": "depreciation " + bad["depreciation_paisa"].astype("str"),
            "amount_paisa": (bad["depreciation_paisa"] - bad["expected"]).abs(),
            "evidence": evidence_from(bad, ["opening_wdv_paisa", "rate_bp", "depreciation_paisa"]),
        }
    )
    return Outcome(rows if not rows.empty else no_rows(), len(assets))
