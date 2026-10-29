"""Removal of the eight harness burst days (DATASET.md, known artefacts item 1).

`tag_burst` marks every entry-level and document-level row that belongs to a burst day, propagating the
flag through the keys where the export does not carry it. `clean_tables` drops those rows and checks the
counts against config. The audit trail is tagged but never dropped: its hash chain interleaves burst-day
events, so it is verified in full (docs/decisions.md).
"""

from __future__ import annotations

import pandas as pd

from ledgeraudit.calendar import npt_date

Tables = dict[str, pd.DataFrame]
FLAG = "harness_burst_day"

# Tables dropped row-wise in cleaning, in the order the log reports them.
DOCUMENT_TABLES: tuple[str, ...] = (
    "journal_entries",
    "journal_lines",
    "sales_invoices",
    "sales_invoice_lines",
    "credit_notes",
    "credit_note_lines",
    "payments",
    "payment_allocations",
    "receivable_balances",
    "customer_receipts",
    "purchase_orders",
    "purchase_order_lines",
    "goods_receipts",
    "goods_receipt_lines",
    "purchase_bills",
    "purchase_bill_lines",
    "purchase_expenses",
    "supplier_payments",
    "supplier_payment_allocations",
    "inventory_movements",
    "inventory_transfer_lines",
)


class CleaningCountError(RuntimeError):
    pass


def burst_days(tables: Tables) -> pd.Series:
    counts = tables["daily_invoice_counts"]
    return counts.loc[counts[FLAG], "day"].sort_values().reset_index(drop=True)


def _flag_from(frame: pd.DataFrame, key: str, parent: pd.DataFrame, parent_key: str) -> pd.Series:
    flagged = set(parent.loc[parent[FLAG], parent_key])
    return frame[key].isin(flagged)


def tag_burst(tables: Tables) -> Tables:
    """Return a shallow copy of the tables with a boolean `harness_burst_day` on every document table."""
    out = dict(tables)
    days = set(burst_days(tables))
    je = out["journal_entries"]
    out["journal_lines"] = out["journal_lines"].assign(
        **{FLAG: _flag_from(out["journal_lines"], "entry_id", je, "entry_id")}
    )
    out["sales_invoice_lines"] = out["sales_invoice_lines"].assign(
        **{
            FLAG: _flag_from(
                out["sales_invoice_lines"], "invoice_number", out["sales_invoices"], "invoice_number"
            )
        }
    )
    out["credit_note_lines"] = out["credit_note_lines"].assign(
        **{
            FLAG: _flag_from(
                out["credit_note_lines"], "credit_note_number", out["credit_notes"], "credit_note_number"
            )
        }
    )
    for name in ("payments", "customer_receipts", "supplier_payments", "purchase_expenses"):
        out[name] = out[name].assign(**{FLAG: _flag_from(out[name], "entry_id", je, "entry_id")})
    out["payment_allocations"] = out["payment_allocations"].assign(
        **{
            FLAG: _flag_from(
                out["payment_allocations"], "payment_entry_id", out["payments"], "payment_entry_id"
            )
        }
    )
    out["receivable_balances"] = out["receivable_balances"].assign(
        **{
            FLAG: _flag_from(
                out["receivable_balances"], "invoice_number", out["sales_invoices"], "invoice_number"
            )
        }
    )
    out["supplier_payment_allocations"] = out["supplier_payment_allocations"].assign(
        **{
            FLAG: _flag_from(
                out["supplier_payment_allocations"], "payment_id", out["supplier_payments"], "payment_id"
            )
        }
    )
    out["purchase_bill_lines"] = out["purchase_bill_lines"].assign(
        **{FLAG: _flag_from(out["purchase_bill_lines"], "bill_id", out["purchase_bills"], "bill_id")}
    )
    out["goods_receipt_lines"] = out["goods_receipt_lines"].assign(
        **{
            FLAG: _flag_from(
                out["goods_receipt_lines"], "goods_receipt_id", out["goods_receipts"], "goods_receipt_id"
            )
        }
    )
    out["purchase_orders"] = out["purchase_orders"].assign(
        **{FLAG: npt_date(out["purchase_orders"]["created_at_utc"]).isin(days)}
    )
    out["purchase_order_lines"] = out["purchase_order_lines"].assign(
        **{
            FLAG: _flag_from(
                out["purchase_order_lines"], "purchase_order_id", out["purchase_orders"], "purchase_order_id"
            )
        }
    )
    out["inventory_transfer_lines"] = out["inventory_transfer_lines"].assign(
        **{FLAG: out["inventory_transfer_lines"]["requested_on"].isin(days)}
    )
    out["audit_events"] = out["audit_events"].assign(
        **{FLAG: npt_date(out["audit_events"]["entered_at"]).isin(days)}
    )
    return out


def cleaning_log(tagged: Tables) -> pd.DataFrame:
    rows = []
    for name in (*DOCUMENT_TABLES, "audit_events"):
        frame = tagged[name]
        removed = int(frame[FLAG].sum())
        rows.append(
            {
                "table": name,
                "rows_raw": len(frame),
                "rows_removed": removed if name != "audit_events" else 0,
                "rows_on_burst_days": removed,
                "rows_clean": len(frame) - (removed if name != "audit_events" else 0),
                "note": "kept in full: hash chain interleaves burst-day events"
                if name == "audit_events"
                else "",
            }
        )
    return pd.DataFrame(rows)


def clean_tables(tagged: Tables, expected: dict[str, int] | None = None) -> Tables:
    """Drop burst-day rows from every document table; fail loudly if the counts are not as expected."""
    out = dict(tagged)
    for name in DOCUMENT_TABLES:
        frame = tagged[name]
        out[name] = frame.loc[~frame[FLAG]].reset_index(drop=True)
    if expected is not None:
        actual = {
            "entries": len(out["journal_entries"]),
            "lines": len(out["journal_lines"]),
            "invoices": len(out["sales_invoices"]),
            "days": int(out["journal_entries"]["business_date_ad"].nunique()),
        }
        wrong = {k: (actual[k], v) for k, v in expected.items() if actual[k] != v}
        if wrong:
            raise CleaningCountError(f"cleaned counts (actual, expected) differ: {wrong}")
    return out


def seam_links(tagged: Tables) -> pd.DataFrame:
    """Cross-document links between a clean-day and a burst-day document (why rules see the full ledger)."""
    pay = tagged["payment_allocations"].merge(
        tagged["sales_invoices"][["invoice_number", FLAG]],
        on="invoice_number",
        suffixes=("_payment", "_invoice"),
    )
    cn = tagged["credit_notes"][["source_invoice_number", FLAG]].merge(
        tagged["sales_invoices"][["invoice_number", FLAG]],
        left_on="source_invoice_number",
        right_on="invoice_number",
        suffixes=("_cn", "_invoice"),
    )
    rows = [
        (
            "payment on clean day -> invoice on burst day",
            pay[~pay[FLAG + "_payment"] & pay[FLAG + "_invoice"]],
        ),
        (
            "payment on burst day -> invoice on clean day",
            pay[pay[FLAG + "_payment"] & ~pay[FLAG + "_invoice"]],
        ),
        ("credit note on clean day -> invoice on burst day", cn[~cn[FLAG + "_cn"] & cn[FLAG + "_invoice"]]),
        ("credit note on burst day -> invoice on clean day", cn[cn[FLAG + "_cn"] & ~cn[FLAG + "_invoice"]]),
    ]
    return pd.DataFrame([{"link": name, "count": len(frame)} for name, frame in rows])
