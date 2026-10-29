"""Audit-trail and analytics violations V17-V23 (target: Layer 2).

V18-V20 tamper with an already checkpointed day: they run after the auditor's checkpoints are taken
(pipeline.after_checkpoint). V20 and the re-chained V19 re-hash the chain; V18 and the naive V19 do not."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pandas as pd

from ledgeraudit.inject.base import (
    Plan,
    Record,
    Row,
    carrier_rows,
    first_row,
    record,
    row_at,
    take,
)
from ledgeraudit.inject.ops import (
    COMMIT,
    World,
    append_rows,
    hex_digest,
    insert_entry,
    mark_commit_dirty,
    new_events,
    num,
    rewrite_entry,
    set_where,
    utc_text,
    uuid_near,
)
from ledgeraudit.inject.rechain import delete_events
from ledgeraudit.money import apply_rate_scalar

BANK_OF = {"HO": "1010", "PKR": "1010-PKR", "BTL": "1010-BTL"}


def _set_dates(w: World, entry_id: str, day: pd.Timestamp) -> None:
    cal = w["calendar"].set_index("ad_date")
    je = w["journal_entries"]
    w["journal_entries"] = set_where(
        je,
        je["entry_id"] == entry_id,
        business_date_ad=day,
        bs_year=num(cal.loc[day, "bs_year"]),
        bs_month=num(cal.loc[day, "bs_month"]),
        bs_day=num(cal.loc[day, "bs_day"]),
    )


def v17_backdated(world: World, rng: np.random.Generator, plan: Plan) -> tuple[World, list[Record]]:
    w = world.copy()
    log: list[Record] = []
    cal = w["calendar"].set_index("ad_date")
    first_day = w["calendar"]["ad_date"].min()
    # Only entries with a prior VAT period at least 15 days back can be back-dated into one.
    month_starts = w["calendar"].groupby(["bs_year", "bs_month"])["ad_date"].min().sort_values()
    earliest = month_starts.iloc[1] + pd.Timedelta(days=15) if len(month_starts) > 1 else first_day
    eligible = replace(plan, carriers=plan.carriers[pd.to_datetime(plan.carriers["business_date"]) >= earliest])
    for row in carrier_rows(take(w, eligible, rng, n=plan.n * 3)):
        if len(log) >= plan.n:
            break
        original = pd.Timestamp(row.business_date)
        days = max(4, round(float(rng.uniform(15, 60)) * plan.scale))
        new = original - pd.Timedelta(days=days)
        while new >= first_day and (num(cal.loc[new, "bs_month"]) == num(cal.loc[original, "bs_month"])):
            new -= pd.Timedelta(days=1)
        if new < first_day:
            continue
        _set_dates(w, row.entry_id, new)
        shift = new - original
        if row.document_kind == "INVOICE":
            inv = w["sales_invoices"]
            mask = inv["invoice_number"] == row.key_number
            due = inv.loc[mask, "payment_due_on"].iloc[0]
            update: dict[str, object] = {
                "legal_date_ad": new,
                "legal_date_bs": "{}.{:02d}.{:02d}".format(*cal.loc[new, ["bs_year", "bs_month", "bs_day"]]),
            }
            if pd.notna(due):
                update["payment_due_on"] = due + shift
            w["sales_invoices"] = set_where(inv, mask, **update)
            recv = w["receivable_balances"]
            r_mask = recv["invoice_number"] == row.key_number
            w["receivable_balances"] = set_where(recv, r_mask, issued_on=new, due_on=recv.loc[r_mask, "due_on"] + shift)
            mov = w["inventory_movements"]
            w["inventory_movements"] = set_where(mov, mov["invoice_number"] == row.key_number, business_date=new)
        mark_commit_dirty(w, rng, [row.entry_id])
        log.append(
            record(
                plan,
                "back-dated into a prior VAT period",
                entries=[row.entry_id],
                documents=[row.key_number],
                magnitude=int(row.amount),
                days=int(-shift.days),
                original_date=original.strftime("%Y-%m-%d"),
            )
        )
    return w, log


def _commit_event(w: World, entry_id: str) -> pd.Series:
    events = w["audit_events"]
    return events.loc[(events["action_name"] == COMMIT) & (events["resource_id"] == entry_id)].iloc[0]


def _edit_commit(w: World, rng: np.random.Generator, entry_id: str, variant: int) -> tuple[str, str]:
    events = w["audit_events"]
    mask = (events["action_name"] == COMMIT) & (events["resource_id"] == entry_id)
    event = first_row(events.loc[mask])
    if variant == 0:
        field, value = "after_ref", "ird-platform/resolved-posting/v2:sha256:" + hex_digest(rng)
    else:
        field = "actor_id"
        value = "" if event["actor_id"] else "019f6de0-d057-7488-93af-0fdc548c49c2"
    w["audit_events"] = set_where(events, mask, **{field: value})
    return str(event["event_id"]), field


def v18_naive_edit(world: World, rng: np.random.Generator, plan: Plan) -> tuple[World, list[Record]]:
    w = world.copy()
    log: list[Record] = []
    for k, row in enumerate(carrier_rows(take(w, plan, rng))):
        seq = int(_commit_event(w, row.entry_id)["tenant_sequence"])
        event_id, field = _edit_commit(w, rng, row.entry_id, k % 2)
        log.append(
            record(
                plan,
                f"journal.commit {field} edited, not re-hashed",
                entries=[row.entry_id],
                audit=[event_id],
                magnitude=0,
                sequence=seq,
            )
        )
    return w, log


def v19_deleted_commit(
    world: World, rng: np.random.Generator, plan: Plan, *, rechained: bool
) -> tuple[World, list[Record]]:
    w = world.copy()
    log: list[Record] = []
    for row in carrier_rows(take(w, plan, rng)):
        event = _commit_event(w, row.entry_id)
        seq = int(event["tenant_sequence"])
        events, _ = delete_events(w["audit_events"], [seq], renumber_after=rechained)
        w["audit_events"] = events
        if rechained:
            w.pending.dirty_event_ids.add(
                str(
                    events.iloc[min(int(np.searchsorted(events["tenant_sequence"].to_numpy(), seq)), len(events) - 1)][
                        "event_id"
                    ]
                )
            )
        log.append(
            record(
                plan,
                "journal.commit deleted and the chain re-hashed" if rechained else "journal.commit deleted",
                entries=[row.entry_id],
                audit=[str(event["event_id"])],
                magnitude=0,
                sequence=seq,
            )
        )
    return w, log


def v20_full_rehash(world: World, rng: np.random.Generator, plan: Plan) -> tuple[World, list[Record]]:
    w = world.copy()
    log: list[Record] = []
    for k, row in enumerate(carrier_rows(take(w, plan, rng))):
        seq = int(_commit_event(w, row.entry_id)["tenant_sequence"])
        event_id, field = _edit_commit(w, rng, row.entry_id, k % 2)
        w.pending.dirty_event_ids.add(event_id)
        log.append(
            record(
                plan,
                f"journal.commit {field} edited and the chain re-hashed",
                entries=[row.entry_id],
                audit=[event_id],
                magnitude=0,
                sequence=seq,
            )
        )
    return w, log


def _template_on(w: World, rng: np.random.Generator, day: pd.Timestamp, branch: str) -> str:
    je = w["journal_entries"]
    same = je[(je["business_date_ad"] == day) & ~je["harness_burst_day"]]
    pref = same[same["branch_code"] == branch]
    pool = pref if len(pref) else same
    return str(row_at(pool, int(rng.integers(0, len(pool))))["entry_id"])


def _clean_days(w: World, plan: Plan) -> list[pd.Timestamp]:
    je = w["journal_entries"]
    days = je.loc[~je["harness_burst_day"], "business_date_ad"].drop_duplicates().sort_values()
    if plan.split_dates is not None:
        days = days[(days >= plan.split_dates[0]) & (days <= plan.split_dates[1])]
    return list(days)


def new_supplier_payment(
    w: World,
    rng: np.random.Generator,
    plan: Plan,
    template_payment: Row,
    day: pd.Timestamp,
    allocations: list[dict[str, object]],
    amount: int,
) -> tuple[str, str]:
    """A posted supplier payment (allocation entry plus its audit events) on a clean day."""
    branch = str(template_payment["branch_code"])
    template_entry = _template_on(w, rng, day, branch)
    payment_id = uuid_near(rng, template_entry)
    reference = f"PAY-{branch}-{day:%Y-%m-%d}-{payment_id[-6:]}"
    lines = [
        ("2000", amount, 0, "allocated supplier payment"),
        (str(template_payment["funding_account_code"]), 0, amount, "net supplier payment"),
    ]
    entry_id = insert_entry(
        w,
        rng,
        template_entry=template_entry,
        business_date=day,
        kind="SUPPLIER_PAYMENT_ALLOCATION",
        document_id=payment_id,
        rule="builtin-supplier-payment-allocation",
        created_by="USER-01",
        branch=branch,
        lines=lines,
        split=plan.split,
    )
    moment = pd.Timestamp(
        w["journal_entries"].loc[w["journal_entries"]["entry_id"] == entry_id, "entered_at_utc"].iloc[0]
    )
    row = dict(template_payment) | {
        "payment_id": payment_id,
        "payment_date": day,
        "amount": amount,
        "withholding": 0,
        "reference": reference,
        "created_at_utc": moment,
        "entry_id": entry_id,
        "harness_burst_day": False,
    }
    w["supplier_payments"] = append_rows(w["supplier_payments"], [row])
    w["supplier_payment_allocations"] = append_rows(
        w["supplier_payment_allocations"], [a | {"payment_id": payment_id} for a in allocations]
    )
    new_events(
        w,
        rng,
        [
            ("payables.payment.allocate", payment_id, "sha256:"),
            (COMMIT, entry_id, "ird-platform/resolved-posting/v2:sha256:"),
        ],
        moment,
        branch,
    )
    return payment_id, entry_id


def v21_duplicate_payment(world: World, rng: np.random.Generator, plan: Plan) -> tuple[World, list[Record]]:
    w = world.copy()
    log: list[Record] = []
    days = _clean_days(w, plan)
    for row in carrier_rows(take(w, plan, rng)):
        pay_row = first_row(w["supplier_payments"].loc[w["supplier_payments"]["payment_id"] == row.key_number])
        later = [
            d
            for d in days
            if pd.Timestamp(row.business_date) < d <= pd.Timestamp(row.business_date) + pd.Timedelta(days=7)
        ]
        if not later:
            continue
        day = later[int(rng.integers(0, len(later)))]
        alloc = w["supplier_payment_allocations"]
        copies = [r | {"withholding": 0} for r in alloc[alloc["payment_id"] == row.key_number].to_dict("records")]
        payment_id, entry_id = new_supplier_payment(w, rng, plan, pay_row, day, copies, int(pay_row["amount"]))
        log.append(
            record(
                plan,
                "same supplier, branch and amount paid again",
                entries=[entry_id],
                payments=[payment_id],
                documents=[str(pay_row["reference"])],
                magnitude=int(pay_row["amount"]),
                days_after=int((day - pd.Timestamp(row.business_date)).days),
            )
        )
    return w, log


def v22_split(world: World, rng: np.random.Generator, plan: Plan) -> tuple[World, list[Record]]:
    w = world.copy()
    log: list[Record] = []
    days = _clean_days(w, plan)
    threshold = 5_000_000
    for row in carrier_rows(take(w, plan, rng)):
        if row.kind == "rent_expense_ho":
            ex = w["purchase_expenses"]
            e = first_row(ex.loc[ex["expense_id"] == row.key_number])
            half = int(e["subtotal"]) // 2
            rest = int(e["subtotal"]) - half
            w["purchase_expenses"] = set_where(ex, ex["expense_id"] == row.key_number, subtotal=half, total=half)
            rewrite_entry(
                w,
                row.entry_id,
                [("6100", half, 0, str(e["description"])), ("2000", 0, half, "supplier expense payable")],
            )
            expense_id = uuid_near(rng, row.key_number)
            entry_id = insert_entry(
                w,
                rng,
                template_entry=row.entry_id,
                business_date=pd.Timestamp(e["expense_date"]),
                kind="PURCHASE_EXPENSE",
                document_id=expense_id,
                rule="builtin-purchase-expense",
                created_by="USER-01",
                branch=str(e["branch_code"]),
                lines=[
                    ("6100", rest, 0, str(e["description"])),
                    ("2000", 0, rest, "supplier expense payable"),
                ],
                split=plan.split,
            )
            moment = pd.Timestamp(
                w["journal_entries"].loc[w["journal_entries"]["entry_id"] == entry_id, "entered_at_utc"].iloc[0]
            )
            w["purchase_expenses"] = append_rows(
                w["purchase_expenses"],
                [
                    dict(e)
                    | {
                        "expense_id": expense_id,
                        "subtotal": rest,
                        "total": rest,
                        "entry_id": entry_id,
                        "created_at_utc": moment,
                        "supplier_invoice_number": str(e["supplier_invoice_number"]) + "-2",
                    }
                ],
            )
            alloc = w["supplier_payment_allocations"]
            a_mask = alloc["expense_id"] == row.key_number
            touched = [row.entry_id, entry_id]
            if a_mask.any():
                first = first_row(alloc.loc[a_mask])
                rate = int(first["withholding"]) * 10000 // max(int(first["withholding_base"]), 1)
                w["supplier_payment_allocations"] = set_where(
                    alloc,
                    a_mask,
                    payable_total=half,
                    amount=half,
                    withholding_base=half,
                    withholding=apply_rate_scalar(half, rate),
                )
                w["supplier_payment_allocations"] = append_rows(
                    w["supplier_payment_allocations"],
                    [
                        dict(first)
                        | {
                            "expense_id": expense_id,
                            "payable_total": rest,
                            "amount": rest,
                            "withholding_base": rest,
                            "withholding": apply_rate_scalar(rest, rate),
                            "supplier_invoice_number": str(e["supplier_invoice_number"]) + "-2",
                        }
                    ],
                )
                pay_id = str(first["payment_id"])
                pay = w["supplier_payments"]
                tds = int(
                    w["supplier_payment_allocations"]
                    .loc[w["supplier_payment_allocations"]["payment_id"] == pay_id, "withholding"]
                    .sum()
                )
                w["supplier_payments"] = set_where(pay, pay["payment_id"] == pay_id, withholding=tds)
                p = first_row(w["supplier_payments"].loc[w["supplier_payments"]["payment_id"] == pay_id])
                rewrite_entry(
                    w,
                    str(p["entry_id"]),
                    [
                        ("2000", int(p["amount"]), 0, "allocated supplier payment"),
                        (str(p["funding_account_code"]), 0, int(p["amount"]) - tds, "net supplier payment"),
                        ("2110", 0, tds, "supplier income tax withheld"),
                    ],
                )
                touched.append(str(p["entry_id"]))
            new_events(
                w,
                rng,
                [
                    ("purchasing.expense.create", expense_id, "sha256:"),
                    (COMMIT, entry_id, "ird-platform/resolved-posting/v2:sha256:"),
                ],
                moment,
                str(e["branch_code"]),
            )
            mark_commit_dirty(w, rng, touched)
            log.append(
                record(
                    plan,
                    "rent bill split in two just below Rs 50,000",
                    entries=touched,
                    documents=[row.key_number, expense_id],
                    magnitude=int(e["subtotal"]),
                    parts=2,
                )
            )
            continue
        pay_row = first_row(w["supplier_payments"].loc[w["supplier_payments"]["payment_id"] == row.key_number])
        amount = int(pay_row["amount"])
        parts: list[int] = []
        while len(parts) < 3 and sum(parts) + int(0.85 * threshold) < amount:
            part = int(rng.uniform(0.85, 0.999) * threshold)
            if sum(parts) + part >= amount:
                break
            parts.append(part)
        if len(parts) < 2:
            continue
        remainder = amount - sum(parts)
        alloc = w["supplier_payment_allocations"]
        base = alloc.loc[alloc["payment_id"] == row.key_number].iloc[0].to_dict()
        w["supplier_payments"] = set_where(
            w["supplier_payments"], w["supplier_payments"]["payment_id"] == row.key_number, amount=parts[0]
        )
        w["supplier_payment_allocations"] = set_where(alloc, alloc["payment_id"] == row.key_number, amount=parts[0])
        rewrite_entry(
            w,
            row.entry_id,
            [
                ("2000", parts[0], 0, "allocated supplier payment"),
                (str(pay_row["funding_account_code"]), 0, parts[0], "net supplier payment"),
            ],
        )
        later = [
            d
            for d in days
            if pd.Timestamp(row.business_date) <= d <= pd.Timestamp(row.business_date) + pd.Timedelta(days=9)
        ]
        entries, payments = [row.entry_id], [row.key_number]
        for amount_part in [*parts[1:], remainder]:
            day = later[int(rng.integers(0, len(later)))]
            pid, eid = new_supplier_payment(w, rng, plan, pay_row, day, [base | {"amount": amount_part}], amount_part)
            entries.append(eid)
            payments.append(pid)
        mark_commit_dirty(w, rng, [row.entry_id])
        log.append(
            record(
                plan,
                "payment split into parts just below Rs 50,000",
                entries=entries,
                payments=payments,
                magnitude=amount,
                parts=len(parts) + 1,
            )
        )
    return w, log


def v23_manual_revenue(world: World, rng: np.random.Generator, plan: Plan) -> tuple[World, list[Record]]:
    w = world.copy()
    log: list[Record] = []
    days = _clean_days(w, plan)
    for _ in range(plan.n):
        day = days[int(rng.integers(0, len(days)))]
        branch = str(rng.choice(["HO", "PKR", "BTL"]))
        template = _template_on(w, rng, day, branch)
        revenue = plan.model.revenue(rng, plan.scale)
        vat = apply_rate_scalar(revenue, 1300)
        account = "1000" if rng.random() < 0.5 else BANK_OF[branch]
        lines = [
            (account, revenue + vat, 0, "cash settlement" if account == "1000" else "card settlement"),
            ("4000", 0, revenue, "sales revenue"),
            ("2100", 0, vat, "output VAT"),
        ]
        document_id = uuid_near(rng, template)
        entry_id = insert_entry(
            w,
            rng,
            template_entry=template,
            business_date=day,
            kind="MANUAL_JOURNAL",
            document_id=document_id,
            rule="builtin-manual-journal",
            created_by="USER-01",
            branch=branch,
            lines=lines,
            split=plan.split,
        )
        moment = pd.Timestamp(
            w["journal_entries"].loc[w["journal_entries"]["entry_id"] == entry_id, "entered_at_utc"].iloc[0]
        )
        new_events(w, rng, [(COMMIT, entry_id, "ird-platform/resolved-posting/v2:sha256:")], moment, branch)
        log.append(
            record(
                plan,
                "manual journal crediting revenue with 13 % VAT",
                entries=[entry_id],
                documents=[document_id],
                magnitude=revenue + vat,
                account=account,
                entered=utc_text(moment),
            )
        )
    return w, log
