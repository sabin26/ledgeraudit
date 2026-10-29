"""Purchases: L1-PUR-01 (three-way match and GRNI clearing)."""

from __future__ import annotations

import pandas as pd

from ledgeraudit.layer1.base import LedgerView, Outcome, evidence_from, no_rows
from ledgeraudit.registry import Rule


def pur01_three_way(view: LedgerView, rule: Rule) -> Outcome:
    t = view.t
    bills = t["purchase_bills"][["bill_id", "entry_id"]]
    bl = t["purchase_bill_lines"].merge(bills, on="bill_id", how="left")
    grl = t["goods_receipt_lines"]
    pol = t["purchase_order_lines"]
    parts = []

    def emit(frame: pd.DataFrame, text: str, observed: str | pd.Series, amount: pd.Series) -> None:
        if frame.empty:
            return
        parts.append(
            pd.DataFrame(
                {
                    "entity_id": frame["bill_id"] + "#" + frame["line_no"].astype("str"),
                    "entity_type": "purchase_bill_line",
                    "entry_id": frame["entry_id"],
                    "document_ref": frame["bill_id"],
                    "expected": text,
                    "observed": observed,
                    "amount_paisa": amount,
                    "evidence": evidence_from(
                        frame,
                        [
                            c
                            for c in (
                                "goods_receipt_line_id",
                                "quantity",
                                "quantity_gr",
                                "quantity_po",
                                "accrued_subtotal",
                                "subtotal_gr",
                            )
                            if c in frame
                        ],
                    ),
                }
            )
        )

    m = bl.merge(
        grl[["goods_receipt_line_id", "purchase_order_line_id", "quantity", "subtotal", "billed_quantity"]],
        on="goods_receipt_line_id",
        how="left",
        suffixes=("", "_gr"),
    )
    m = m.rename(columns={"subtotal": "subtotal_gr"})
    no_gr = m[m["quantity_gr"].isna()]
    emit(
        no_gr,
        "bill line matches a goods-receipt line",
        "no goods-receipt line " + no_gr["goods_receipt_line_id"],
        no_gr["billed_total"],
    )
    m = m[m["quantity_gr"].notna()].merge(
        pol[["purchase_order_line_id", "quantity"]].rename(columns={"quantity": "quantity_po"}),
        on="purchase_order_line_id",
        how="left",
    )
    no_po = m[m["quantity_po"].isna()]
    emit(no_po, "goods-receipt line belongs to a PO line", "no PO line", no_po["billed_total"])
    billed_per_gr = m.groupby("goods_receipt_line_id")["quantity"].transform("sum")
    over = m[(billed_per_gr - m["quantity_gr"]).abs() > 1e-9]
    emit(
        over,
        "billed quantity = received quantity",
        "billed "
        + billed_per_gr[over.index].astype("str")
        + " of "
        + over["quantity_gr"].astype("str")
        + " received",
        over["billed_total"],
    )
    over_po = m[m["quantity_gr"] > m["quantity_po"] + 1e-9]
    emit(
        over_po,
        "received quantity <= ordered quantity",
        "received " + over_po["quantity_gr"].astype("str") + " of " + over_po["quantity_po"].astype("str"),
        over_po["billed_total"],
    )
    accrued_per_gr = m.groupby("goods_receipt_line_id")["accrued_subtotal"].transform("sum")
    uncleared = m[accrued_per_gr != m["subtotal_gr"]]
    emit(
        uncleared,
        "GRNI cleared: accrued value = received value",
        "accrued "
        + accrued_per_gr[uncleared.index].astype("str")
        + " vs received "
        + uncleared["subtotal_gr"].astype("int64").astype("str"),
        (accrued_per_gr - m["subtotal_gr"]).abs()[uncleared.index].astype("int64"),
    )
    grni = view.account_net("2010")
    expected_bill = bl.groupby("entry_id")["accrued_subtotal"].sum()
    gr = t["goods_receipts"]
    expected_gr = (
        -grl.merge(gr[["goods_receipt_id", "entry_id"]], on="goods_receipt_id")
        .groupby("entry_id")["subtotal"]
        .sum()
    )
    expected = pd.concat([expected_bill, expected_gr]).groupby(level=0).sum()
    diff = pd.DataFrame({"posted": grni, "expected": expected.reindex(grni.index).fillna(0).astype("int64")})
    bad = diff[diff["posted"] != diff["expected"]].reset_index()
    if not bad.empty:
        parts.append(
            pd.DataFrame(
                {
                    "entity_id": bad["entry_id"],
                    "entity_type": "journal_entry",
                    "entry_id": bad["entry_id"],
                    "expected": "2010 posting = goods-receipt / bill accrual "
                    + bad["expected"].astype("str"),
                    "observed": "2010 posting " + bad["posted"].astype("str"),
                    "amount_paisa": (bad["posted"] - bad["expected"]).abs(),
                    "evidence": evidence_from(bad, ["posted", "expected"]),
                }
            )
        )
    out = pd.concat(parts, ignore_index=True) if parts else no_rows()
    return Outcome(out, len(bl) + len(diff))
