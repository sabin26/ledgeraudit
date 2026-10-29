"""Inventory: L1-STK-01 (stock ledger = movements; COGS = issue cost - return cost; one issue per invoice
line) and L1-STK-02 (stock never negative)."""

from __future__ import annotations

import pandas as pd

from ledgeraudit.layer1.base import LedgerView, Outcome, evidence_from, no_rows
from ledgeraudit.registry import Rule


def _concat(parts: list[pd.DataFrame]) -> pd.DataFrame:
    parts = [p for p in parts if not p.empty]
    return pd.concat(parts, ignore_index=True) if parts else no_rows()


def stk01_ledger(view: LedgerView, rule: Rule) -> Outcome:
    mov = view.t["inventory_movements"]
    posted = mov[mov["entry_id"] != ""]
    by_entry = posted.groupby("entry_id")["value_delta"].sum()
    cogs_moves = posted[posted["movement_kind"].isin(["ISSUE", "RETURN"])]
    expected_cogs = -cogs_moves.groupby("entry_id")["value_delta"].sum()
    inventory = view.account_net("1200")
    cogs = view.account_net("5000")
    frame = pd.DataFrame(
        {
            "inventory": inventory,
            "movements": by_entry.reindex(inventory.index).fillna(0).astype("int64"),
            "cogs": cogs,
            "expected_cogs": expected_cogs.reindex(inventory.index).fillna(0).astype("int64"),
        }
    )
    bad = frame[
        (frame["inventory"] != frame["movements"]) | (frame["cogs"] != frame["expected_cogs"])
    ].reset_index()
    parts = [
        pd.DataFrame(
            {
                "entity_id": bad["entry_id"],
                "entity_type": "journal_entry",
                "entry_id": bad["entry_id"],
                "expected": "1200 = movement values "
                + bad["movements"].astype("str")
                + "; 5000 = issue - return cost "
                + bad["expected_cogs"].astype("str"),
                "observed": "1200 " + bad["inventory"].astype("str") + "; 5000 " + bad["cogs"].astype("str"),
                "amount_paisa": (bad["inventory"] - bad["movements"]).abs()
                + (bad["cogs"] - bad["expected_cogs"]).abs(),
                "evidence": evidence_from(bad, ["inventory", "movements", "cogs", "expected_cogs"]),
            }
        )
    ]
    unposted = mov[(mov["entry_id"] == "") & ~mov["movement_kind"].str.startswith("TRANSFER")]
    parts.append(
        pd.DataFrame(
            {
                "entity_id": unposted["movement_id"],
                "entity_type": "stock_movement",
                "entry_id": "",
                "expected": "every non-transfer movement posted to the ledger",
                "observed": unposted["movement_kind"] + " with no entry",
                "amount_paisa": unposted["value_delta"].abs(),
                "evidence": evidence_from(unposted, ["item_code", "quantity", "value_delta"]),
            }
        )
    )
    transfers = (
        mov[mov["movement_kind"].str.startswith("TRANSFER")].groupby("transfer_number")["value_delta"].sum()
    )
    unbalanced = transfers[transfers != 0].rename("net").reset_index()
    parts.append(
        pd.DataFrame(
            {
                "entity_id": unbalanced["transfer_number"],
                "entity_type": "transfer",
                "entry_id": "",
                "expected": "transfer out = transfer in",
                "observed": "net " + unbalanced["net"].astype("str"),
                "amount_paisa": unbalanced["net"].abs(),
                "evidence": evidence_from(unbalanced, ["net"]),
            }
        )
    )
    lines = view.invoice_lines
    issues = mov[mov["movement_kind"] == "ISSUE"]
    issue_count = issues.groupby(["invoice_number", "invoice_line_no"]).agg(
        n=("movement_id", "size"), qty=("quantity", "sum"), item=("item_code", "first")
    )
    matched = lines.merge(issue_count, left_on=["invoice_number", "line_no"], right_index=True, how="left")
    wrong = matched[
        (matched["n"].fillna(0) != 1)
        | ((matched["qty"].fillna(0) + matched["quantity"]).abs() > 1e-9)
        | (matched["item"].fillna("") != matched["item_code"])
    ]
    parts.append(
        pd.DataFrame(
            {
                "entity_id": wrong["invoice_number"] + "#" + wrong["line_no"].astype("str"),
                "entity_type": "invoice_line",
                "entry_id": wrong["entry_id"],
                "document_ref": wrong["invoice_number"],
                "expected": "one stock issue of the line's item and quantity",
                "observed": wrong["n"].fillna(0).astype("int64").astype("str")
                + " issue(s), quantity "
                + (-wrong["qty"].fillna(0)).astype("str"),
                "amount_paisa": wrong["total"],
                "evidence": evidence_from(wrong, ["item_code", "quantity", "n", "qty"]),
            }
        )
    )
    orphan_issues = issues[
        ~issues.set_index(["invoice_number", "invoice_line_no"]).index.isin(
            lines.set_index(["invoice_number", "line_no"]).index
        )
    ]
    parts.append(
        pd.DataFrame(
            {
                "entity_id": orphan_issues["movement_id"],
                "entity_type": "stock_movement",
                "entry_id": orphan_issues["entry_id"],
                "expected": "an issue belongs to an invoice line",
                "observed": "issue with no invoice line",
                "amount_paisa": orphan_issues["value_delta"].abs(),
                "evidence": evidence_from(
                    orphan_issues, ["invoice_number", "invoice_line_no", "item_code", "quantity"]
                ),
            }
        )
    )
    total = int(view.account_net("1200").sum())
    if total != int(mov["value_delta"].sum()):
        parts.append(
            pd.DataFrame(
                {
                    "entity_id": ["Inventory 1200"],
                    "entity_type": ["control_account"],
                    "entry_id": [""],
                    "expected": [f"ledger = movements {int(mov['value_delta'].sum())}"],
                    "observed": [f"ledger {total}"],
                    "amount_paisa": [abs(total - int(mov["value_delta"].sum()))],
                    "evidence": [{"ledger": total}],
                }
            )
        )
    return Outcome(_concat(parts), len(frame) + len(lines) + len(mov))


def stk02_negative(view: LedgerView, rule: Rule) -> Outcome:
    tol = float(rule.params()["tolerance"])
    mov = view.t["inventory_movements"].sort_values(["created_at_utc", "movement_id"], kind="stable")
    running = mov.groupby(["warehouse_code", "item_code"])["quantity"].cumsum()
    negative = mov[running < -tol].assign(on_hand=running[running < -tol])
    first = negative.drop_duplicates(["warehouse_code", "item_code"])
    if first.empty:
        return Outcome(no_rows(), len(mov))
    rows = pd.DataFrame(
        {
            "entity_id": first["warehouse_code"] + "/" + first["item_code"] + "@" + first["movement_id"],
            "entity_type": "stock_position",
            "entry_id": first["entry_id"],
            "document_ref": first["invoice_number"],
            "expected": "quantity on hand >= 0",
            "observed": "on hand " + first["on_hand"].round(3).astype("str"),
            "amount_paisa": first["value_delta"].abs(),
            "evidence": evidence_from(
                first, ["warehouse_code", "item_code", "movement_kind", "quantity", "on_hand"]
            ),
        }
    )
    return Outcome(rows, len(mov))
