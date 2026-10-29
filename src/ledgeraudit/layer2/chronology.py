"""Chronology: L2-CHR-01 (back-dating, future dating, late posting into a filed VAT period, voucher order) and
L2-CHR-02 (postings into a closed period under a documented, simulated close policy)."""

from __future__ import annotations

import pandas as pd

from ledgeraudit import calendar
from ledgeraudit.layer1.base import LedgerView, Outcome, evidence_from, no_rows
from ledgeraudit.registry import Rule


def _entries(view: LedgerView) -> pd.DataFrame:
    entries = view.entries.copy()
    entries["entered_date"] = calendar.npt_date(entries["entered_at_utc"])
    months = calendar.month_table(view.t["calendar"])
    entries = entries.merge(
        months[["bs_year", "bs_month", "end"]].rename(columns={"end": "period_end"}),
        on=["bs_year", "bs_month"],
        how="left",
    )
    entries["lag_days"] = (entries["entered_date"] - entries["business_date_ad"]).dt.days
    return entries


def chr01_chronology(view: LedgerView, rule: Rule) -> Outcome:
    p = rule.params()
    backdating, limit, vat_days = (
        int(p["backdating_days"]),
        float(p["regression_seconds"]),
        int(p["vat_return_days"]),
    )
    e = _entries(view)
    parts = []

    def emit(frame: pd.DataFrame, text: str, observed: pd.Series) -> None:
        if frame.empty:
            return
        parts.append(
            pd.DataFrame(
                {
                    "entity_id": frame["entry_id"],
                    "entity_type": "journal_entry",
                    "entry_id": frame["entry_id"],
                    "document_ref": frame["document_id"],
                    "expected": text,
                    "observed": observed,
                    "amount_paisa": frame["debit_total"],
                    "evidence": evidence_from(
                        frame, ["business_date_ad", "entered_date", "lag_days", "voucher_seq"]
                    ),
                }
            )
        )

    back = e[e["lag_days"] > backdating]
    emit(
        back,
        f"entered within {backdating} days of its business date",
        "entered " + back["lag_days"].astype("str") + " days after its business date",
    )
    future = e[e["lag_days"] < 0]
    emit(
        future,
        "business date not after the date entered",
        "dated " + (-future["lag_days"]).astype("str") + " days in the future",
    )
    deadline = e["period_end"] + pd.Timedelta(days=vat_days)
    filed = e[e["entered_date"] > deadline]
    emit(
        filed,
        f"posted before the VAT return deadline of its period ({vat_days} days after the BS month end)",
        "posted "
        + (filed["entered_date"] - deadline[filed.index]).dt.days.astype("str")
        + " days after the deadline",
    )
    ordered = e.sort_values("voucher_seq", kind="stable")
    running = ordered["entered_at_utc"].cummax().shift(1)
    lag = (running - ordered["entered_at_utc"]).dt.total_seconds()
    inverted = ordered[lag > limit]
    emit(
        inverted,
        f"voucher order follows entry time (tolerance {limit:.0f} s)",
        "entered "
        + lag[inverted.index].round(0).astype("int64").astype("str")
        + " s before an earlier voucher",
    )
    out = pd.concat(parts, ignore_index=True) if parts else no_rows()
    return Outcome(out, len(e))


def chr02_closed_period(view: LedgerView, rule: Rule) -> Outcome:
    close_days = int(rule.params()["close_days"])
    e = _entries(view)
    closed_on = e["period_end"] + pd.Timedelta(days=close_days)
    late = e[e["entered_date"] > closed_on]
    if late.empty:
        return Outcome(
            no_rows(), len(e), note=f"simulated policy: BS month closes {close_days} days after it ends"
        )
    rows = pd.DataFrame(
        {
            "entity_id": late["entry_id"],
            "entity_type": "journal_entry",
            "entry_id": late["entry_id"],
            "document_ref": late["document_id"],
            "expected": f"no posting after the simulated close ({close_days} days after the BS month end)",
            "observed": "posted "
            + (late["entered_date"] - closed_on[late.index]).dt.days.astype("str")
            + " days after the simulated close",
            "amount_paisa": late["debit_total"],
            "evidence": evidence_from(late, ["business_date_ad", "entered_date", "period_end"]),
        }
    )
    return Outcome(rows, len(e), note=f"simulated policy: BS month closes {close_days} days after it ends")
