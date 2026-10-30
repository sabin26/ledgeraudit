"""Shared joins and result types for the Layer 1 rules.

Rules read the complete recorded ledger (docs/decisions.md D-04). Each rule returns violation rows that name
the entity and, wherever one exists, the journal entry they implicate, so that findings can be attributed to
the unit of analysis.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import cached_property

import pandas as pd

from ledgeraudit import calendar
from ledgeraudit.registry import Rule

Tables = dict[str, pd.DataFrame]


@dataclass
class Outcome:
    """Violation rows plus how many records the rule evaluated and how many were outside its period."""

    rows: pd.DataFrame
    evaluated: int
    not_applicable: int = 0
    note: str = ""


class LedgerView:
    """Lazily computed joins over one set of tables (a world)."""

    def __init__(self, tables: Tables) -> None:
        self.t = tables

    @cached_property
    def entries(self) -> pd.DataFrame:
        je = self.t["journal_entries"]
        months = calendar.month_table(self.t["calendar"])[["bs_year", "bs_month", "bs_period"]]
        return je.merge(months, on=["bs_year", "bs_month"], how="left")

    @cached_property
    def lines(self) -> pd.DataFrame:
        cols = ["entry_id", "business_date_ad", "branch_code", "document_kind", "document_id", "bs_period"]
        return self.t["journal_lines"].merge(self.entries[cols], on="entry_id", how="left")

    @cached_property
    def entry_info(self) -> pd.DataFrame:
        """entry_id -> business date, branch, BS period, document kind and id."""
        return self.entries.set_index("entry_id")[
            ["business_date_ad", "branch_code", "bs_period", "document_kind", "document_id", "created_by"]
        ]

    def account_net(self, account: str) -> pd.Series:
        """Per entry: debits minus credits on one account (0 where the entry does not touch it)."""
        lines = self.t["journal_lines"]
        sel = lines[lines["account_code"] == account]
        net = (sel["debit"] - sel["credit"]).groupby(sel["entry_id"]).sum()
        return net.reindex(self.t["journal_entries"]["entry_id"], fill_value=0)

    @cached_property
    def invoice_entry(self) -> pd.Series:
        return self.t["sales_invoices"].set_index("invoice_number")["entry_id"]

    @cached_property
    def invoice_lines(self) -> pd.DataFrame:
        inv = self.t["sales_invoices"][
            [
                "invoice_number",
                "entry_id",
                "branch_code",
                "legal_date_ad",
                "buyer_party_code",
                "walk_in",
                "issued_at_utc",
                "payment_method",
            ]
        ]
        return self.t["sales_invoice_lines"].merge(inv, on="invoice_number", how="left")


def attach_entry_facts(rows: pd.DataFrame, view: LedgerView) -> pd.DataFrame:
    """Fill branch, business date and BS period from the implicated entry where the rule did not."""
    if rows.empty or "entry_id" not in rows:
        return rows
    info = view.entry_info
    # The index's hash table is built once per view; `isin` would convert all of its values on every call.
    known = info.index.get_indexer(pd.Index(rows["entry_id"])) >= 0
    out = rows.copy()
    for col, src in (
        ("branch_code", "branch_code"),
        ("business_date", "business_date_ad"),
        ("bs_period", "bs_period"),
    ):
        values = pd.Series(pd.NA, index=out.index, dtype="object")
        values[known] = info.loc[out.loc[known, "entry_id"], src].to_numpy()
        if col in out:
            out[col] = out[col].where(out[col].notna() & (out[col].astype("str") != ""), values)
        else:
            out[col] = values
    return out


def evidence_from(frame: pd.DataFrame, columns: list[str]) -> pd.Series:
    """A JSON-ready dict per row of the inputs a rule used."""
    sub = frame[columns]
    return pd.Series(
        [
            {c: (v.isoformat() if hasattr(v, "isoformat") else v) for c, v in zip(columns, row, strict=True)}
            for row in sub.itertuples(index=False, name=None)
        ],
        index=frame.index,
        dtype="object",
    )


def rule_rows(**columns: object) -> pd.DataFrame:
    return pd.DataFrame(columns)


def no_rows() -> pd.DataFrame:
    return pd.DataFrame(columns=["entity_id", "entry_id", "expected", "observed", "evidence"])


def require(rule: Rule, key: str) -> object:
    return rule.params()[key]
