"""Sales controls and receivables: L1-PRC-01, L1-PAY-01, L1-AR-01, L1-CL-01, L1-ACC-01."""

from __future__ import annotations

import pandas as pd

from ledgeraudit.baseline import credit_exposure
from ledgeraudit.layer1.base import LedgerView, Outcome, evidence_from, no_rows
from ledgeraudit.registry import Rule


def _concat(parts: list[pd.DataFrame]) -> pd.DataFrame:
    parts = [p for p in parts if not p.empty]
    return pd.concat(parts, ignore_index=True) if parts else no_rows()


def prc01_list_price(view: LedgerView, rule: Rule) -> Outcome:
    lv = view.invoice_lines.reset_index(drop=True)
    prices = view.t["item_prices"]
    merged = (
        lv[["invoice_number", "line_no", "item_code", "issued_at_utc"]]
        .reset_index()
        .merge(prices, on="item_code", how="left")
    )
    in_force = (merged["effective_from_utc"] <= merged["issued_at_utc"]) & (
        merged["effective_until_utc"].isna() | (merged["issued_at_utc"] < merged["effective_until_utc"])
    )
    listed = merged[in_force].groupby("index")["unit_price"].agg(lambda s: sorted(set(s)))
    allowed = listed.reindex(lv.index)
    ok = pd.Series(
        [isinstance(a, list) and p in a for a, p in zip(allowed, lv["unit_price"], strict=True)],
        index=lv.index,
    )
    bad = lv[~ok].assign(
        list_prices=allowed[~ok].map(lambda a: ",".join(str(x) for x in a) if isinstance(a, list) else "none")
    )
    if bad.empty:
        return Outcome(no_rows(), len(lv))
    first_list = allowed[~ok].map(lambda a: a[0] if isinstance(a, list) and a else 0).astype("int64")
    rows = pd.DataFrame(
        {
            "entity_id": bad["invoice_number"] + "#" + bad["line_no"].astype("str"),
            "entity_type": "invoice_line",
            "entry_id": bad["entry_id"],
            "document_ref": bad["invoice_number"],
            "expected": "list price in force: " + bad["list_prices"] + " paisa",
            "observed": "unit price " + bad["unit_price"].astype("str") + " paisa",
            "amount_paisa": ((bad["unit_price"] - first_list) * bad["quantity"])
            .abs()
            .round()
            .astype("int64"),
            "evidence": evidence_from(bad, ["item_code", "quantity", "unit_price", "list_prices", "walk_in"]),
        }
    )
    return Outcome(rows, len(lv))


def pay01_settlement(view: LedgerView, rule: Rule) -> Outcome:
    inv = view.t["sales_invoices"]
    alloc = view.t["payment_allocations"].merge(
        view.t["payments"][["payment_entry_id", "entry_id"]], on="payment_entry_id", how="left"
    )
    paid = alloc.groupby("invoice_number")["amount"].sum()
    frame = inv.assign(paid=inv["invoice_number"].map(paid).fillna(0).astype("int64"))
    counter = frame[frame["payment_method"] != "CREDIT"]
    unpaid = counter[counter["paid"] != counter["total_amount"]]
    at_sale = alloc.merge(
        inv[["invoice_number", "entry_id", "payment_method"]],
        on="invoice_number",
        suffixes=("_payment", "_invoice"),
    )
    late = at_sale[
        (at_sale["payment_method"] != "CREDIT") & (at_sale["entry_id_payment"] != at_sale["entry_id_invoice"])
    ]
    over = frame[frame["paid"] > frame["total_amount"]]
    parts = [
        pd.DataFrame(
            {
                "entity_id": unpaid["invoice_number"],
                "entity_type": "invoice",
                "entry_id": unpaid["entry_id"],
                "document_ref": unpaid["invoice_number"],
                "expected": "counter sale paid in full: " + unpaid["total_amount"].astype("str"),
                "observed": "paid " + unpaid["paid"].astype("str"),
                "amount_paisa": (unpaid["total_amount"] - unpaid["paid"]).abs(),
                "evidence": evidence_from(unpaid, ["payment_method", "total_amount", "paid"]),
            }
        ),
        pd.DataFrame(
            {
                "entity_id": late["invoice_number"],
                "entity_type": "invoice",
                "entry_id": late["entry_id_invoice"],
                "document_ref": late["invoice_number"],
                "expected": "counter sale paid at the sale (same entry)",
                "observed": "payment booked in another entry",
                "amount_paisa": late["amount"],
                "evidence": evidence_from(late, ["payment_entry_id", "entry_id_payment"]),
            }
        ),
        pd.DataFrame(
            {
                "entity_id": over["invoice_number"],
                "entity_type": "invoice",
                "entry_id": over["entry_id"],
                "document_ref": over["invoice_number"],
                "expected": "allocations <= invoice total " + over["total_amount"].astype("str"),
                "observed": "allocated " + over["paid"].astype("str"),
                "amount_paisa": over["paid"] - over["total_amount"],
                "evidence": evidence_from(over, ["total_amount", "paid"]),
            }
        ),
    ]
    return Outcome(_concat(parts), len(inv))


def ar01_receivables(view: LedgerView, rule: Rule) -> Outcome:
    t = view.t
    inv = t["sales_invoices"].set_index("invoice_number")
    alloc = t["payment_allocations"].merge(
        t["payments"][["payment_entry_id", "entry_id"]], on="payment_entry_id", how="left"
    )
    paid = alloc.groupby("invoice_number")["amount"].sum()
    credited = t["credit_notes"].groupby("source_invoice_number")["total_amount"].sum()
    recv = t["receivable_balances"].set_index("invoice_number")
    frame = recv.join(inv[["total_amount", "entry_id"]], how="left")
    frame["expected_settled"] = paid.reindex(frame.index).fillna(0) + credited.reindex(frame.index).fillna(0)
    frame["expected_settled"] = frame["expected_settled"].astype("int64")
    bad = frame[
        (frame["settled"] != frame["expected_settled"])
        | (frame["total"] != frame["total_amount"])
        | (frame["open_state"] != (frame["total"] > frame["settled"]))
    ].reset_index()
    parts = [
        pd.DataFrame(
            {
                "entity_id": bad["invoice_number"],
                "entity_type": "receivable",
                "entry_id": bad["entry_id"].fillna(""),
                "document_ref": bad["invoice_number"],
                "expected": "settled = payments + credit notes = "
                + bad["expected_settled"].astype("str")
                + "; total = invoice total",
                "observed": "settled "
                + bad["settled"].astype("str")
                + ", total "
                + bad["total"].astype("str"),
                "amount_paisa": (bad["settled"] - bad["expected_settled"]).abs()
                + (bad["total"] - bad["total_amount"].fillna(0)).abs().astype("int64"),
                "evidence": evidence_from(bad, ["total", "settled", "expected_settled", "open_state"]),
            }
        )
    ]
    missing = inv.index.difference(recv.index)
    if len(missing):
        m = inv.loc[missing].reset_index()
        parts.append(
            pd.DataFrame(
                {
                    "entity_id": m["invoice_number"],
                    "entity_type": "receivable",
                    "entry_id": m["entry_id"],
                    "document_ref": m["invoice_number"],
                    "expected": "a subledger row per invoice",
                    "observed": "missing",
                    "amount_paisa": m["total_amount"],
                    "evidence": evidence_from(m, ["total_amount"]),
                }
            )
        )
    # Control-account drill-down: each entry's 1100 movement = invoices - payments - credit notes it posts.
    effect = (
        pd.concat(
            [
                inv.reset_index()[["entry_id", "total_amount"]].rename(columns={"total_amount": "delta"}),
                alloc[["entry_id", "amount"]].assign(delta=lambda d: -d["amount"])[["entry_id", "delta"]],
                t["credit_notes"][["entry_id", "total_amount"]].assign(delta=lambda d: -d["total_amount"])[
                    ["entry_id", "delta"]
                ],
            ],
            ignore_index=True,
        )
        .groupby("entry_id")["delta"]
        .sum()
    )
    posted = view.account_net("1100")
    diff = pd.DataFrame(
        {"posted": posted, "expected": effect.reindex(posted.index).fillna(0).astype("int64")}
    )
    bad_e = diff[diff["posted"] != diff["expected"]].reset_index()
    parts.append(
        pd.DataFrame(
            {
                "entity_id": bad_e["entry_id"],
                "entity_type": "journal_entry",
                "entry_id": bad_e["entry_id"],
                "expected": "1100 posting = receivable effect of the documents "
                + bad_e["expected"].astype("str"),
                "observed": "1100 posting " + bad_e["posted"].astype("str"),
                "amount_paisa": (bad_e["posted"] - bad_e["expected"]).abs(),
                "evidence": evidence_from(bad_e, ["posted", "expected"]),
            }
        )
    )
    control = int(posted.sum())
    subledger = int((recv["total"] - recv["settled"]).sum())
    if control != subledger:
        parts.append(
            pd.DataFrame(
                {
                    "entity_id": ["AR control 1100"],
                    "entity_type": ["control_account"],
                    "entry_id": [""],
                    "expected": [f"control = open subledger {subledger}"],
                    "observed": [f"control {control}"],
                    "amount_paisa": [abs(control - subledger)],
                    "evidence": [{"control": control, "subledger": subledger}],
                }
            )
        )
    return Outcome(_concat(parts), len(frame) + len(diff))


def cl01_credit_limit(view: LedgerView, rule: Rule) -> Outcome:
    exposure = credit_exposure(view.t)
    over = exposure[exposure["over_limit"]]
    inv = view.t["sales_invoices"]
    walk_in = inv[(inv["payment_method"] == "CREDIT") & inv["walk_in"]]
    parts = [
        pd.DataFrame(
            {
                "entity_id": over["invoice_number"],
                "entity_type": "invoice",
                "entry_id": over["entry_id"],
                "document_ref": over["invoice_number"],
                "expected": "exposure <= credit limit " + over["credit_limit"].astype("str"),
                "observed": "exposure "
                + over["exposure"].astype("str")
                + " ("
                + over["utilisation"].round(2).astype("str")
                + "x)",
                "amount_paisa": over["exposure"] - over["credit_limit"],
                "evidence": evidence_from(over, ["party", "exposure", "credit_limit", "utilisation"]),
            }
        ),
        pd.DataFrame(
            {
                "entity_id": walk_in["invoice_number"],
                "entity_type": "invoice",
                "entry_id": walk_in["entry_id"],
                "document_ref": walk_in["invoice_number"],
                "expected": "credit only to a named customer with a credit limit",
                "observed": "credit sale to the walk-in customer",
                "amount_paisa": walk_in["total_amount"],
                "evidence": evidence_from(walk_in, ["buyer_party_code", "total_amount"]),
            }
        ),
    ]
    return Outcome(_concat(parts), len(exposure) + len(walk_in))


def acc01_cutoff(view: LedgerView, rule: Rule) -> Outcome:
    t = view.t
    dates = view.entries.set_index("entry_id")["business_date_ad"]
    parts = []
    for table, number, date_col, due_col, entity in (
        ("sales_invoices", "invoice_number", "legal_date_ad", "payment_due_on", "invoice"),
        ("credit_notes", "credit_note_number", "legal_date_ad", None, "credit_note"),
        ("purchase_bills", "bill_id", "invoice_date", "due_date", "purchase_bill"),
        ("purchase_expenses", "expense_id", "expense_date", "due_date", "purchase_expense"),
    ):
        docs = t[table]
        entry_date = docs["entry_id"].map(dates)
        differs = entry_date.notna() & (entry_date != docs[date_col])
        mismatch = docs[differs].assign(entry_date=entry_date[differs])
        parts.append(
            pd.DataFrame(
                {
                    "entity_id": mismatch[number],
                    "entity_type": entity,
                    "entry_id": mismatch["entry_id"],
                    "document_ref": mismatch[number],
                    "expected": "entry dated on the document date "
                    + mismatch[date_col].dt.strftime("%Y-%m-%d"),
                    "observed": "entry dated " + mismatch["entry_date"].dt.strftime("%Y-%m-%d"),
                    "evidence": evidence_from(mismatch, [date_col, "entry_date"]),
                }
            )
        )
        if due_col is not None:
            subject = docs if table != "sales_invoices" else docs[docs["payment_method"] == "CREDIT"]
            early = subject[subject[due_col].isna() | (subject[due_col] < subject[date_col])]
            parts.append(
                pd.DataFrame(
                    {
                        "entity_id": early[number],
                        "entity_type": entity,
                        "entry_id": early["entry_id"],
                        "document_ref": early[number],
                        "expected": "due date on or after " + early[date_col].dt.strftime("%Y-%m-%d"),
                        "observed": "due " + early[due_col].dt.strftime("%Y-%m-%d").fillna("missing"),
                        "evidence": evidence_from(early, [date_col, due_col]),
                    }
                )
            )
    evaluated = sum(
        len(t[x]) for x in ("sales_invoices", "credit_notes", "purchase_bills", "purchase_expenses")
    )
    return Outcome(_concat(parts), evaluated)
