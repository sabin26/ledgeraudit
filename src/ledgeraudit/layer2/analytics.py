"""NSA-aligned analytics: L2-MAT-01 (NSA 320/450), L2-AN-01 (NSA 520), L2-DUP-01, L2-BEN-01,
L2-JE-01 (NSA 240), L2-SOD-01 (NSA 315). Expectations, rarities and materiality come from the train
months only (`Reference`)."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy import stats

from ledgeraudit.layer1.base import LedgerView, Outcome, evidence_from, no_rows
from ledgeraudit.layer2 import benford
from ledgeraudit.registry import Rule

CASH_ACCOUNTS = ("1000", "1010", "1010-PKR", "1010-BTL")
REVENUE = "4000"


@dataclass
class Reference:
    """Statistics learned from the train months, applied unchanged to later months."""

    overall_materiality: int
    performance_materiality: int
    clearly_trivial: int
    pair_share: dict[str, float]
    principals: dict[str, set[str]]
    cell_rate: pd.DataFrame
    ratio_expectation: pd.DataFrame
    notes: dict[str, int] = field(default_factory=dict)


def entry_pairs(lines: pd.DataFrame) -> pd.DataFrame:
    """Every (debit account, credit account) pair within an entry."""
    debit = lines.loc[lines["debit"] > 0, ["entry_id", "account_code"]].drop_duplicates()
    credit = lines.loc[lines["credit"] > 0, ["entry_id", "account_code"]].drop_duplicates()
    pairs = debit.merge(credit, on="entry_id", suffixes=("_dr", "_cr"))
    pairs["pair"] = pairs["account_code_dr"] + ">" + pairs["account_code_cr"]
    return pairs[["entry_id", "pair"]]


def monthly_cells(view: LedgerView, entry_ids: set[str] | None = None) -> pd.DataFrame:
    """Net movement per account x branch x BS period, with the period's clean days."""
    lines = view.lines
    if entry_ids is not None:
        lines = lines[lines["entry_id"].isin(entry_ids)]
    cells = (
        lines.assign(net=lines["debit"] - lines["credit"])
        .groupby(["account_code", "branch_code", "bs_period"], as_index=False)["net"]
        .sum()
    )
    days = lines.groupby("bs_period")["business_date_ad"].nunique().rename("days")
    return cells.merge(days, left_on="bs_period", right_index=True)


def safe_div(numerator: np.ndarray, denominator: np.ndarray) -> np.ndarray:
    """Element-wise division that is NaN where the denominator is zero or missing."""
    out = np.full(numerator.shape, np.nan)
    ok = np.isfinite(denominator) & (denominator != 0)
    np.divide(numerator, denominator, out=out, where=ok)
    return out


def ratios(view: LedgerView, entry_ids: set[str] | None = None) -> pd.DataFrame:
    """Per BS period and branch: gross margin, VAT / sales, credit-note rate, receivable and stock days."""
    cells = monthly_cells(view, entry_ids)
    pivot = cells.pivot_table(
        index=["bs_period", "branch_code"], columns="account_code", values="net", aggfunc="sum", fill_value=0
    )
    days = cells.groupby("bs_period")["days"].first()
    get = lambda code: pivot[code] if code in pivot else pd.Series(0, index=pivot.index)  # noqa: E731
    revenue, cogs, vat = -get(REVENUE), get("5000"), -get("2100")
    inv = view.t["sales_invoices"]
    cn = view.t["credit_notes"]
    if entry_ids is not None:
        inv, cn = inv[inv["entry_id"].isin(entry_ids)], cn[cn["entry_id"].isin(entry_ids)]
    labels = view.entries.set_index("entry_id")["bs_period"]
    inv_value = (
        inv.assign(bs_period=inv["entry_id"].map(labels.to_dict()))
        .groupby(["bs_period", "branch_code"])["total_amount"]
        .sum()
    )
    cn_value = (
        cn.assign(bs_period=cn["entry_id"].map(labels.to_dict()))
        .groupby(["bs_period", "branch_code"])["total_amount"]
        .sum()
    )
    per_day = np.array([days.get(p, np.nan) for p in pivot.index.get_level_values(0)], dtype="float64")
    rev = revenue.to_numpy(dtype="float64")
    out = pd.DataFrame(index=pivot.index)
    out["gross_margin"] = 1 - safe_div(cogs.to_numpy(dtype="float64"), rev)
    out["vat_to_sales"] = safe_div(vat.to_numpy(dtype="float64"), rev)
    out["credit_note_rate"] = safe_div(
        cn_value.reindex(pivot.index).fillna(0).to_numpy(dtype="float64"),
        inv_value.reindex(pivot.index).fillna(0).to_numpy(dtype="float64"),
    )
    out["receivable_days"] = safe_div(get("1100").to_numpy(dtype="float64"), safe_div(rev, per_day))
    out["stock_days"] = safe_div(
        -get("1200").to_numpy(dtype="float64"), safe_div(cogs.to_numpy(dtype="float64"), per_day)
    )
    return out.reset_index()


def build_reference(view: LedgerView, train_entries: set[str], rules: dict[str, Rule]) -> Reference:
    entries = view.entries[view.entries["entry_id"].isin(train_entries)]
    lines = view.lines[view.lines["entry_id"].isin(train_entries)]
    revenue = int(
        -(
            lines.loc[lines["account_code"] == REVENUE, "debit"]
            - lines.loc[lines["account_code"] == REVENUE, "credit"]
        ).sum()
    )
    train_days = entries["business_date_ad"].nunique()
    annual_revenue = revenue * 365 / max(train_days, 1)
    p = rules["L2-MAT-01"].params()
    overall = round(annual_revenue * float(p["overall_pct_of_revenue"]) / 100)
    performance = round(overall * float(p["performance_pct"]) / 100)
    trivial = round(overall * float(p["clearly_trivial_pct"]) / 100)
    pairs = entry_pairs(lines)
    counts = pairs.drop_duplicates().groupby("pair")["entry_id"].nunique()
    share = {str(k): float(v) / max(len(entries), 1) for k, v in counts.items()}
    principals: dict[str, set[str]] = {}
    for kind, created_by in zip(entries["document_kind"], entries["created_by"], strict=True):
        principals.setdefault(str(kind), set()).add(str(created_by))
    cells = monthly_cells(view, train_entries)
    cells["rate"] = cells["net"] / cells["days"]
    cell_rate = (
        cells.groupby(["account_code", "branch_code"])["rate"].agg(["mean", "std", "count"]).reset_index()
    )
    ratio = ratios(view, train_entries)
    ratio_long = ratio.melt(id_vars=["bs_period", "branch_code"], var_name="ratio").dropna()
    ratio_exp = (
        ratio_long.groupby(["ratio", "branch_code"])["value"].agg(["mean", "std", "count"]).reset_index()
    )
    return Reference(
        overall,
        performance,
        trivial,
        share,
        principals,
        cell_rate,
        ratio_exp,
        notes={
            "train_revenue_paisa": revenue,
            "train_days": int(train_days),
            "annualised_revenue_paisa": int(annual_revenue),
        },
    )


def mat01_materiality(view: LedgerView, rule: Rule, ref: Reference) -> Outcome:
    entries = view.t["journal_entries"]
    above = entries[entries["debit_total"] > ref.performance_materiality]
    rows = pd.DataFrame(
        {
            "entity_id": above["entry_id"],
            "entity_type": "journal_entry",
            "entry_id": above["entry_id"],
            "document_ref": above["document_id"],
            "expected": f"below performance materiality {ref.performance_materiality} paisa",
            "observed": above["debit_total"].astype("str") + " paisa",
            "amount_paisa": above["debit_total"],
            "evidence": evidence_from(above, ["document_kind", "debit_total"]),
        }
    )
    return Outcome(
        rows if not rows.empty else no_rows(),
        len(entries),
        note=f"overall {ref.overall_materiality}, performance {ref.performance_materiality}, "
        f"clearly trivial {ref.clearly_trivial} paisa",
    )


def _interval(mean: pd.Series, sd: pd.Series, n: pd.Series, level: float) -> pd.Series:
    t = stats.t.ppf(0.5 + level / 2, (n - 1).clip(lower=1))
    return t * sd.fillna(0) * np.sqrt(1 + 1 / n.clip(lower=1))


def an01_analytics(
    view: LedgerView, rule: Rule, ref: Reference, population: set[str] | None = None
) -> Outcome:
    level = float(rule.params()["interval"])
    cells = monthly_cells(view, population).merge(
        ref.cell_rate, on=["account_code", "branch_code"], how="left"
    )
    cells = cells[cells["count"] >= 3]
    cells["expected"] = cells["mean"] * cells["days"]
    cells["half_width"] = _interval(cells["mean"], cells["std"], cells["count"], level) * cells["days"]
    out_cells = cells[(cells["net"] - cells["expected"]).abs() > cells["half_width"]]
    parts = [
        pd.DataFrame(
            {
                "entity_id": out_cells["account_code"]
                + "/"
                + out_cells["branch_code"]
                + "/"
                + out_cells["bs_period"],
                "entity_type": "account_period",
                "entry_id": "",
                "branch_code": out_cells["branch_code"],
                "bs_period": out_cells["bs_period"],
                "expected": out_cells["expected"].round().astype("int64").astype("str")
                + " +/- "
                + out_cells["half_width"].round().astype("int64").astype("str")
                + " paisa",
                "observed": out_cells["net"].astype("str") + " paisa",
                "amount_paisa": (out_cells["net"] - out_cells["expected"]).abs().round().astype("int64"),
                "evidence": evidence_from(out_cells, ["net", "expected", "half_width", "days", "count"]),
            }
        )
    ]
    ratio = ratios(view, population).melt(id_vars=["bs_period", "branch_code"], var_name="ratio").dropna()
    ratio = ratio.merge(ref.ratio_expectation, on=["ratio", "branch_code"], how="left")
    ratio = ratio[ratio["count"] >= 3]
    ratio["half_width"] = _interval(ratio["mean"], ratio["std"], ratio["count"], level)
    out_ratio = ratio[(ratio["value"] - ratio["mean"]).abs() > ratio["half_width"]]
    parts.append(
        pd.DataFrame(
            {
                "entity_id": out_ratio["ratio"]
                + "/"
                + out_ratio["branch_code"]
                + "/"
                + out_ratio["bs_period"],
                "entity_type": "ratio_period",
                "entry_id": "",
                "branch_code": out_ratio["branch_code"],
                "bs_period": out_ratio["bs_period"],
                "expected": out_ratio["mean"].round(4).astype("str")
                + " +/- "
                + out_ratio["half_width"].round(4).astype("str"),
                "observed": out_ratio["value"].round(4).astype("str"),
                "evidence": evidence_from(out_ratio, ["ratio", "value", "mean", "half_width"]),
            }
        )
    )
    out = (
        pd.concat([p for p in parts if not p.empty], ignore_index=True)
        if any(not p.empty for p in parts)
        else no_rows()
    )
    return Outcome(out, len(cells) + len(ratio))


def _same_key_within(frame: pd.DataFrame, keys: list[str], date_col: str, days: int) -> pd.DataFrame:
    """Pairs of rows with equal keys whose dates are at most `days` apart (later row second)."""
    left = frame.reset_index(names="_i")
    pairs = left.merge(left, on=keys, suffixes=("", "_b"))
    gap = (pairs[f"{date_col}_b"] - pairs[date_col]).dt.days
    return pairs[
        (pairs["_i"] != pairs["_i_b"])
        & (gap >= 0)
        & (gap <= days)
        & ((gap > 0) | (pairs["_i"] < pairs["_i_b"]))
    ]


def dup01_duplicates(view: LedgerView, rule: Rule) -> Outcome:
    p = rule.params()
    window, threshold, split_days, band = (
        int(p["window_days"]),
        int(p["threshold_paisa"]),
        int(p["split_window_days"]),
        float(p["band_pct"]),
    )
    t = view.t
    pay = t["supplier_payments"]
    parts = []
    pairs = _same_key_within(pay, ["supplier_party_code", "branch_code", "amount"], "payment_date", window)
    pairs = pairs[pairs["reference"] != pairs["reference_b"]]
    if not pairs.empty:
        parts.append(
            pd.DataFrame(
                {
                    "entity_id": pairs["payment_id_b"],
                    "entity_type": "supplier_payment",
                    "entry_id": pairs["entry_id_b"],
                    "document_ref": pairs["reference_b"],
                    "expected": "no second payment of the same amount to the same supplier and branch "
                    f"within {window} days",
                    "observed": "same amount as "
                    + pairs["reference"]
                    + " paid "
                    + pairs["payment_date"].dt.strftime("%Y-%m-%d"),
                    "amount_paisa": pairs["amount"],
                    "evidence": evidence_from(
                        pairs.rename(columns={"reference": "first_reference"}),
                        ["supplier_party_code", "branch_code", "amount", "first_reference"],
                    ),
                }
            )
        )
    alloc = t["supplier_payment_allocations"].merge(
        pay[["payment_id", "payment_date", "entry_id", "reference"]], on="payment_id"
    )
    alloc["document"] = alloc["bill_id"].where(alloc["bill_id"] != "", alloc["expense_id"])
    alloc = alloc.sort_values(["payment_date", "payment_id"], kind="stable")
    alloc["paid_so_far"] = alloc.groupby("document")["amount"].cumsum()
    over = alloc[alloc["paid_so_far"] > alloc["payable_total"]]
    if not over.empty:
        parts.append(
            pd.DataFrame(
                {
                    "entity_id": over["payment_id"],
                    "entity_type": "supplier_payment",
                    "entry_id": over["entry_id"],
                    "document_ref": over["reference"],
                    "expected": "a document paid at most once in full",
                    "observed": "paid "
                    + over["paid_so_far"].astype("str")
                    + " against payable "
                    + over["payable_total"].astype("str"),
                    "amount_paisa": over["amount"],
                    "evidence": evidence_from(over, ["document", "payable_total", "paid_so_far"]),
                }
            )
        )
    low = threshold * (1 - band / 100)
    expenses = t["purchase_expenses"]
    for frame, kind, amount_col, date_col, id_col in (
        (expenses, "purchase_expense", "total", "expense_date", "expense_id"),
        (pay, "supplier_payment", "amount", "payment_date", "payment_id"),
    ):
        near = frame[(frame[amount_col] >= low) & (frame[amount_col] < threshold)]
        if near.empty:
            continue
        pairs = _same_key_within(near, ["supplier_party_code", "branch_code"], date_col, split_days)
        pairs = pairs[pairs[amount_col] + pairs[f"{amount_col}_b"] > threshold]
        flagged = pd.concat(
            [
                pairs[[f"{id_col}", "entry_id", amount_col]],
                pairs[[f"{id_col}_b", "entry_id_b", f"{amount_col}_b"]].set_axis(
                    [id_col, "entry_id", amount_col], axis=1
                ),
            ]
        )
        flagged = flagged.drop_duplicates(id_col)
        if flagged.empty:
            continue
        parts.append(
            pd.DataFrame(
                {
                    "entity_id": flagged[id_col],
                    "entity_type": kind,
                    "entry_id": flagged["entry_id"],
                    "expected": f"no split of one purchase into amounts just below {threshold} paisa",
                    "observed": "within "
                    + str(split_days)
                    + " days of another near-threshold "
                    + kind.replace("_", " "),
                    "amount_paisa": flagged[amount_col],
                    "evidence": evidence_from(flagged, [id_col, amount_col]),
                }
            )
        )
    out = pd.concat(parts, ignore_index=True) if parts else no_rows()
    return Outcome(out, len(pay) + len(expenses))


def ben01_benford(view: LedgerView, rule: Rule, population: set[str] | None = None) -> Outcome:
    min_n = int(rule.params()["min_n"])
    lines = view.lines if population is None else view.lines[view.lines["entry_id"].isin(population)]
    lines = lines.merge(view.t["accounts"][["account_code", "account_type"]], on="account_code")
    lines = lines.assign(amount=lines["debit"] + lines["credit"])
    rows = []
    groups = 0
    for (group, period), frame in lines.groupby(["account_type", "bs_period"]):
        value, n = benford.mad(frame["amount"], 2)
        if n < min_n:
            continue
        groups += 1
        label = benford.conformity(value, 2)
        if label == "nonconformity":
            rows.append(
                {
                    "entity_id": f"{group}/{period}",
                    "entity_type": "account_period",
                    "entry_id": "",
                    "bs_period": period,
                    "expected": "first-two-digit MAD <= 0.0022 (Nigrini 2012)",
                    "observed": f"MAD {value:.4f} ({label}, n={n})",
                    "evidence": {"account_type": group, "mad": round(value, 6), "n": n},
                }
            )
    out = pd.DataFrame(rows) if rows else no_rows()
    return Outcome(out, groups)


def je_attributes(view: LedgerView, ref: Reference, round_paisa: int, rare_share: float) -> pd.DataFrame:
    """NSA 240 journal-entry risk attributes for every entry (also used as model features)."""
    entries = view.t["journal_entries"].set_index("entry_id")
    lines = view.t["journal_lines"]
    manual = entries["document_kind"].eq("MANUAL_JOURNAL")
    touches = lines.groupby("entry_id")["account_code"].agg(set)
    touches = touches.reindex(entries.index).apply(lambda s: s if isinstance(s, set) else set())
    to_revenue = touches.map(lambda s: REVENUE in s)
    to_cash = touches.map(lambda s: bool(s & set(CASH_ACCOUNTS)))
    pairs = entry_pairs(lines)
    pairs["share"] = pairs["pair"].map(ref.pair_share).fillna(0.0)
    min_share = pairs.groupby("entry_id")["share"].min().reindex(entries.index).fillna(1.0)
    rarest = (
        pairs.sort_values("share", kind="stable").drop_duplicates("entry_id").set_index("entry_id")["pair"]
    )
    principal_ok = pd.Series(
        [
            cb in ref.principals.get(kind, set())
            for kind, cb in zip(entries["document_kind"], entries["created_by"], strict=True)
        ],
        index=entries.index,
    )
    out = pd.DataFrame(
        {
            "manual_to_revenue": manual & to_revenue,
            "manual_to_cash": manual & to_cash,
            "round_amount": (entries["debit_total"] % round_paisa == 0) & (entries["debit_total"] > 0),
            "rare_pair": min_share < rare_share,
            "unusual_principal": ~principal_ok,
            "min_pair_share": min_share,
            "rarest_pair": rarest.reindex(entries.index).fillna(""),
        },
        index=entries.index,
    )
    out["risk_score"] = out[
        ["manual_to_revenue", "manual_to_cash", "round_amount", "rare_pair", "unusual_principal"]
    ].sum(axis=1)
    return out


def je01_risk(view: LedgerView, rule: Rule, ref: Reference) -> Outcome:
    p = rule.params()
    attrs = je_attributes(view, ref, int(p["round_paisa"]), float(p["rare_pair_max_share"]))
    strong = attrs["manual_to_revenue"] | attrs["rare_pair"] | attrs["unusual_principal"]
    flagged = attrs[strong | (attrs["risk_score"] >= 2)].reset_index(names="entry_id")
    if flagged.empty:
        return Outcome(no_rows(), len(attrs))
    names = ["manual_to_revenue", "manual_to_cash", "round_amount", "rare_pair", "unusual_principal"]
    described = flagged[names].apply(lambda r: ", ".join(n for n in names if r[n]), axis=1)
    rows = pd.DataFrame(
        {
            "entity_id": flagged["entry_id"],
            "entity_type": "journal_entry",
            "entry_id": flagged["entry_id"],
            "expected": "no NSA 240 risk attribute (or one weak attribute)",
            "observed": described + flagged["rarest_pair"].map(lambda s: f" (rarest pair {s})" if s else ""),
            "evidence": evidence_from(flagged, [*names, "min_pair_share", "risk_score"]),
        }
    )
    return Outcome(rows, len(attrs))


def sod01_segregation(view: LedgerView, rule: Rule) -> Outcome:
    po = view.t["purchase_orders"]
    own = po[po["approved_by_creator"]]
    rows = pd.DataFrame(
        {
            "entity_id": own["order_number"],
            "entity_type": "purchase_order",
            "entry_id": "",
            "branch_code": own["branch_code"],
            "business_date": own["created_at_utc"].dt.tz_convert(None).dt.normalize(),
            "expected": "approved by someone other than its creator",
            "observed": "approved by its creator",
            "amount_paisa": own["total"],
            "evidence": evidence_from(own, ["order_number", "supplier_party_code", "total"]),
        }
    )
    return Outcome(
        rows if not rows.empty else no_rows(), len(po), note="single user: a control-design observation"
    )
