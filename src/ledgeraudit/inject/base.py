"""Injector plumbing: the plan an injector receives, the record it returns, and train-fitted magnitudes."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from types import SimpleNamespace
from typing import Any

import numpy as np
import pandas as pd

from ledgeraudit.inject.ops import World


@dataclass
class TrainModel:
    """Distributions fitted on the clean train months, used to draw injected magnitudes."""

    line_log_mean: dict[str, float]
    line_log_sd: dict[str, float]
    counter_revenue_log: tuple[float, float]
    median_qty: dict[tuple[str, bool], float]
    item_cost: dict[str, float]

    def amount(self, rng: np.random.Generator, account: str, scale: float = 1.0) -> int:
        """A posting amount drawn from the account's train lognormal (falls back to all lines)."""
        mean = self.line_log_mean.get(account, self.line_log_mean["*"])
        sd = self.line_log_sd.get(account, self.line_log_sd["*"])
        return max(100, round(float(np.exp(rng.normal(mean, sd))) * scale))

    def revenue(self, rng: np.random.Generator, scale: float = 1.0) -> int:
        mean, sd = self.counter_revenue_log
        return max(1000, round(float(np.exp(rng.normal(mean, sd))) * scale))


def fit_train_model(tables: dict[str, pd.DataFrame], train_entries: set[str]) -> TrainModel:
    lines = tables["journal_lines"]
    lines = lines[lines["entry_id"].isin(train_entries)]
    amount = (lines["debit"] + lines["credit"]).astype("float64")
    positive = amount[amount > 0]
    logs = pd.Series(np.log(positive.to_numpy()), index=positive.index)
    by_account = logs.groupby(lines.loc[amount > 0, "account_code"])
    mean = {str(k): float(v) for k, v in by_account.mean().items()} | {"*": float(logs.mean())}
    sd = {str(k): float(v) for k, v in by_account.std().fillna(logs.std()).items()} | {"*": float(logs.std())}
    inv = tables["sales_invoices"]
    inv = inv[inv["entry_id"].isin(train_entries)]
    counter = inv[inv["payment_method"] != "CREDIT"]
    revenue = np.log((counter["taxable_sales_vat"] + counter["tax_exempted_sales"]).clip(lower=1).astype("float64"))
    il = tables["sales_invoice_lines"].merge(inv[["invoice_number", "walk_in"]], on="invoice_number")
    medians = il.groupby(["item_code", "walk_in"])["quantity"].median()
    median_qty = {
        (str(k[0]), bool(k[1])): float(v) for k, v in zip(medians.index.tolist(), medians.tolist(), strict=True)
    }
    pol = tables["purchase_order_lines"].merge(
        tables["purchase_orders"][["purchase_order_id", "created_at_utc"]], on="purchase_order_id"
    )
    train_end = (
        tables["journal_entries"].loc[tables["journal_entries"]["entry_id"].isin(train_entries), "entered_at_utc"].max()
    )
    pol = pol[pol["created_at_utc"] <= train_end]
    item_cost = {str(k): float(v) for k, v in pol.groupby("item_code")["unit_cost"].mean().items()}
    return TrainModel(mean, sd, (float(revenue.mean()), float(revenue.std())), median_qty, item_cost)


@dataclass
class Plan:
    """What one injector is asked to do in one world."""

    violation_type: str
    split: str
    n: int
    carriers: pd.DataFrame
    model: TrainModel
    scale: float = 1.0
    used: set[str] = field(default_factory=set)
    split_dates: tuple[pd.Timestamp, pd.Timestamp] | None = None


Record = dict[str, Any]
Injector = Callable[[World, np.random.Generator, Plan], tuple[World, list[Record]]]


def record(
    plan: Plan,
    variant: str,
    *,
    entries: list[str],
    documents: list[str] | None = None,
    lines: list[str] | None = None,
    movements: list[str] | None = None,
    payments: list[str] | None = None,
    audit: list[str] | None = None,
    magnitude: int = 0,
    **parameters: object,
) -> Record:
    return {
        "violation_type": plan.violation_type,
        "variant": variant,
        "split": plan.split,
        "entries": list(entries),
        "documents": list(documents or []),
        "lines": list(lines or []),
        "movements": list(movements or []),
        "payments": list(payments or []),
        "audit_events": list(audit or []),
        "magnitude_paisa": int(abs(magnitude)),
        "parameters": {k: v for k, v in parameters.items()},
    }


def take(world: World, plan: Plan, rng: np.random.Generator, key: str = "key", n: int | None = None) -> pd.DataFrame:
    """Sample carriers not yet used in this world, with document numbers read from the current world
    (earlier injectors may have renumbered a series)."""
    pool = plan.carriers[~plan.carriers[key].isin(plan.used)]
    want = plan.n if n is None else n
    if pool.empty or want <= 0:
        return pool.iloc[0:0]
    picked = pool.sample(n=min(want, len(pool)), random_state=int(rng.integers(0, 2**31 - 1)), replace=False)
    plan.used.update(picked[key].tolist())
    return current_numbers(world, picked)


def current_numbers(world: World, frame: pd.DataFrame) -> pd.DataFrame:
    """Re-read invoice, credit-note and receipt document numbers from the world by entry id."""
    if "document_kind" not in frame or frame.empty:
        return frame
    out = frame.copy()
    for kind in ("INVOICE", "CREDIT_NOTE", "MANUAL_JOURNAL"):
        mask = out["document_kind"] == kind
        if mask.any() and "key_number" in out:
            mapping = numbers_by_entry(world, kind)
            out.loc[mask, "key_number"] = out.loc[mask, "entry_id"].map(mapping).fillna(out.loc[mask, "key_number"])
    return out


def numbers_by_entry(world: World, kind: str) -> pd.Series:
    """entry_id -> the current invoice, credit-note or (for a receipt) allocated invoice number. An entry listed more
    than once takes its last row's number. An indexed Series rather than a dict, which would be built value by value
    from the Arrow-backed columns on every call."""
    if kind == "INVOICE":
        rows, column = world["sales_invoices"], "invoice_number"
    elif kind == "CREDIT_NOTE":
        rows, column = world["credit_notes"], "credit_note_number"
    else:
        rows = world["payments"][["payment_entry_id", "entry_id"]].merge(
            world["payment_allocations"][["payment_entry_id", "invoice_number"]], on="payment_entry_id"
        )
        column = "invoice_number"
    return rows.drop_duplicates("entry_id", keep="last").set_index("entry_id")[column]


Row = dict[str, Any]


def carrier_rows(frame: pd.DataFrame) -> list[Any]:
    """Carrier rows as attribute records (row.entry_id ...)."""
    return [SimpleNamespace(**{str(k): v for k, v in r.items()}) for r in frame.to_dict("records")]


def first_row(frame: pd.DataFrame) -> Row:
    """The first row of a frame as a plain dict."""
    return {str(k): v for k, v in frame.iloc[0].to_dict().items()}


def row_at(frame: pd.DataFrame, position: int) -> Row:
    return {str(k): v for k, v in frame.iloc[position].to_dict().items()}


def records(frame: pd.DataFrame) -> list[Row]:
    return [{str(k): v for k, v in r.items()} for r in frame.to_dict("records")]
