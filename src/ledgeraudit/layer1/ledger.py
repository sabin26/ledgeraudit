"""Double-entry and chart integrity: L1-DE-01, L1-DE-02, L1-CH-01, L1-TB-01."""

from __future__ import annotations

import pandas as pd

from ledgeraudit.layer1.base import LedgerView, Outcome, evidence_from, no_rows
from ledgeraudit.registry import Rule


def de01_balanced(view: LedgerView, rule: Rule) -> Outcome:
    lines = view.t["journal_lines"]
    sums = lines.groupby("entry_id")[["debit", "credit"]].sum()
    entries = view.t["journal_entries"].set_index("entry_id")
    frame = entries[["debit_total", "credit_total"]].join(sums, how="left").fillna(0)
    bad = frame[
        (frame["debit"] != frame["credit"])
        | (frame["debit_total"] != frame["debit"])
        | (frame["credit_total"] != frame["credit"])
    ].reset_index()
    if bad.empty:
        return Outcome(no_rows(), len(frame))
    rows = pd.DataFrame(
        {
            "entity_id": bad["entry_id"],
            "entry_id": bad["entry_id"],
            "document_ref": entries.loc[bad["entry_id"], "document_id"].to_numpy(),
            "expected": "debits = credits = header totals",
            "observed": "debits "
            + bad["debit"].astype("int64").astype("str")
            + ", credits "
            + bad["credit"].astype("int64").astype("str")
            + " paisa",
            "amount_paisa": (bad["debit"] - bad["credit"]).abs().astype("int64"),
            "evidence": evidence_from(bad, ["debit", "credit", "debit_total", "credit_total"]),
        }
    )
    return Outcome(rows, len(frame))


def de02_lines(view: LedgerView, rule: Rule) -> Outcome:
    lines = view.t["journal_lines"]
    min_lines = int(rule.params()["min_lines"])
    one_sided = ((lines["debit"] > 0) & (lines["credit"] == 0)) | (
        (lines["credit"] > 0) & (lines["debit"] == 0)
    )
    bad_lines = lines[~one_sided]
    counts = lines.groupby("entry_id").size()
    entries = view.t["journal_entries"].set_index("entry_id")
    count = counts.reindex(entries.index, fill_value=0)
    short = count[(count < min_lines) | (count != entries["line_count"])]
    rows = []
    if not bad_lines.empty:
        rows.append(
            pd.DataFrame(
                {
                    "entity_id": bad_lines["entry_id"] + "#" + bad_lines["line_no"].astype("str"),
                    "entity_type": "journal_line",
                    "entry_id": bad_lines["entry_id"],
                    "expected": "one positive side per line",
                    "observed": "debit "
                    + bad_lines["debit"].astype("str")
                    + ", credit "
                    + bad_lines["credit"].astype("str"),
                    "amount_paisa": (bad_lines["debit"] - bad_lines["credit"]).abs(),
                    "evidence": evidence_from(bad_lines, ["account_code", "debit", "credit"]),
                }
            )
        )
    if not short.empty:
        frame = pd.DataFrame(
            {
                "entry_id": short.index,
                "lines": short.to_numpy(),
                "line_count": entries.loc[short.index, "line_count"].to_numpy(),
            }
        )
        rows.append(
            pd.DataFrame(
                {
                    "entity_id": frame["entry_id"],
                    "entry_id": frame["entry_id"],
                    "expected": f">= {min_lines} lines matching the header line_count",
                    "observed": frame["lines"].astype("str")
                    + " lines, header "
                    + frame["line_count"].astype("str"),
                    "evidence": evidence_from(frame, ["lines", "line_count"]),
                }
            )
        )
    out = pd.concat(rows, ignore_index=True) if rows else no_rows()
    return Outcome(out, len(lines))


def ch01_accounts(view: LedgerView, rule: Rule) -> Outcome:
    lines = view.t["journal_lines"]
    accounts = view.t["accounts"].set_index("account_code")
    known = lines["account_code"].isin(accounts.index)
    allowed = lines["account_code"].map(accounts["posting_allowed"]).astype("boolean").fillna(False)
    active = lines["account_code"].map(accounts["state"]).fillna("") == "ACTIVE"
    bad = lines[~(known & allowed & active)]
    if bad.empty:
        return Outcome(no_rows(), len(lines))
    reason = pd.Series("account not in the chart", index=bad.index)
    reason[known[bad.index]] = "account not open for posting"
    rows = pd.DataFrame(
        {
            "entity_id": bad["entry_id"] + "#" + bad["line_no"].astype("str"),
            "entity_type": "journal_line",
            "entry_id": bad["entry_id"],
            "expected": "an active chart account that allows posting",
            "observed": bad["account_code"] + ": " + reason,
            "amount_paisa": bad["debit"] + bad["credit"],
            "evidence": evidence_from(bad, ["account_code", "debit", "credit"]),
        }
    )
    return Outcome(rows, len(lines))


def tb01_rollup(view: LedgerView, rule: Rule) -> Outcome:
    full = view.lines
    full = full.assign(month_start=full["business_date_ad"].dt.to_period("M").dt.to_timestamp())
    keys = ["month_start", "account_code", "branch_code"]
    mine = full.groupby(keys)[["debit", "credit"]].sum()
    theirs = view.t["trial_balance_monthly"].groupby(keys)[["debit", "credit"]].sum()
    diff = mine.merge(
        theirs, left_index=True, right_index=True, how="outer", suffixes=("_journal", "_rollup")
    )
    diff = diff.fillna(0).astype("int64")
    bad = diff[
        (diff["debit_journal"] != diff["debit_rollup"]) | (diff["credit_journal"] != diff["credit_rollup"])
    ]
    if bad.empty:
        return Outcome(no_rows(), len(diff))
    bad = bad.reset_index()
    rows = pd.DataFrame(
        {
            "entity_id": bad["month_start"].dt.strftime("%Y-%m")
            + "/"
            + bad["account_code"]
            + "/"
            + bad["branch_code"],
            "entry_id": "",
            "branch_code": bad["branch_code"],
            "expected": "journal = rollup: Dr "
            + bad["debit_rollup"].astype("str")
            + ", Cr "
            + bad["credit_rollup"].astype("str"),
            "observed": "journal Dr "
            + bad["debit_journal"].astype("str")
            + ", Cr "
            + bad["credit_journal"].astype("str"),
            "amount_paisa": (
                (bad["debit_journal"] - bad["debit_rollup"]).abs()
                + (bad["credit_journal"] - bad["credit_rollup"]).abs()
            ),
            "evidence": evidence_from(
                bad, ["debit_journal", "debit_rollup", "credit_journal", "credit_rollup"]
            ),
        }
    )
    return Outcome(rows, len(diff))
