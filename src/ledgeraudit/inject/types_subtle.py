"""Subtle violations V24-V30, designed so that no deterministic rule fires (target: Layer 3)."""

from __future__ import annotations

import numpy as np
import pandas as pd

from ledgeraudit.baseline import credit_exposure
from ledgeraudit.inject.base import (
    Plan,
    Record,
    carrier_rows,
    current_numbers,
    first_row,
    record,
    row_at,
    take,
)
from ledgeraudit.inject.ops import (
    COMMIT,
    World,
    append_rows,
    entry_lines,
    insert_entry,
    invoice,
    mark_commit_dirty,
    new_events,
    next_free_in_series,
    num,
    recompute_invoice,
    refresh_receivables,
    rewrite_entry,
    set_where,
    slot_after,
    stock_headroom,
    uuid_near,
)
from ledgeraudit.inject.types_l1 import recompute_credit_note
from ledgeraudit.money import apply_rate_scalar

WAREHOUSE = {"HO": "MAIN", "PKR": "PKR-MAIN", "BTL": "BTL-MAIN"}
INVOICE_PREFIX = {"HO": "INV-", "PKR": "PKR-INV-", "BTL": "BTL-INV-"}
CN_PREFIX = {"HO": "CN-", "PKR": "PKR-CRE-", "BTL": "BTL-CRE-"}
BANKS = {"HO": "1010", "PKR": "1010-PKR", "BTL": "1010-BTL"}


def _round_qty(qty: float, unit: str) -> float:
    return float(max(1, round(qty))) if unit == "EA" else round(max(qty, 0.5), 2)


def _issue_unit_cost(w: World, warehouse: str, item: str, at: pd.Timestamp) -> int:
    mov = w["inventory_movements"]
    sel = mov[(mov["warehouse_code"] == warehouse) & (mov["item_code"] == item) & (mov["created_at_utc"] < at)]
    qty = float(sel["quantity"].sum())
    return round(int(sel["value_delta"].sum()) / qty) if qty > 1e-9 else 0


def v24_quantities(world: World, rng: np.random.Generator, plan: Plan) -> tuple[World, list[Record]]:
    w = world.copy()
    log: list[Record] = []
    for row in carrier_rows(take(w, plan, rng, n=plan.n * 3)):
        if len(log) >= plan.n:
            break
        il = w["sales_invoice_lines"]
        lines = il[il["invoice_number"] == row.key_number]
        line = row_at(lines, int(rng.integers(0, len(lines))))
        typical = plan.model.median_qty.get((str(line["item_code"]), True), float(line["quantity"]))
        factor = max(2.0, float(rng.uniform(5, 20)) * plan.scale)
        qty = _round_qty(typical * factor, str(line["unit_code"]))
        mov = w["inventory_movements"]
        m_mask = (mov["invoice_number"] == row.key_number) & (mov["invoice_line_no"] == line["line_no"])
        issue = first_row(mov.loc[m_mask])
        room = stock_headroom(
            w, str(issue["warehouse_code"]), str(line["item_code"]), pd.Timestamp(issue["created_at_utc"])
        )
        if qty - float(line["quantity"]) > room - 1e-9 or qty <= float(line["quantity"]):
            continue
        before = int(invoice(w, row.key_number)["total_amount"])
        w["sales_invoice_lines"] = set_where(
            il, (il["invoice_number"] == row.key_number) & (il["line_no"] == line["line_no"]), quantity=qty
        )
        w["inventory_movements"] = set_where(
            mov, m_mask, quantity=-qty, value_delta=-round(qty * int(issue["unit_cost"]))
        )
        recompute_invoice(w, row.key_number, lines=[int(line["line_no"])])
        mark_commit_dirty(w, rng, [row.entry_id])
        log.append(
            record(
                plan,
                "quantity far above the item's typical walk-in quantity",
                entries=[row.entry_id],
                documents=[row.key_number],
                lines=[f"{row.key_number}#{int(line['line_no'])}"],
                magnitude=int(invoice(w, row.key_number)["total_amount"]) - before,
                typical_quantity=typical,
                quantity=qty,
                factor=round(qty / max(typical, 1e-9), 2),
            )
        )
    return w, log


def v25_account_combination(world: World, rng: np.random.Generator, plan: Plan) -> tuple[World, list[Record]]:
    """Balanced reclassifications within documented entries: an expense posted to the wrong expense account,
    a receipt banked in another branch's account, or a counter sale settled to an account that does not
    match its payment method. (A manual journal Dr Rent / Cr Inventory would trip L1-STK-01 and L2-AT-03
    here.)"""
    w = world.copy()
    log: list[Record] = []
    for row in carrier_rows(take(w, plan, rng)):
        lines = entry_lines(w, row.entry_id)
        if row.kind == "expense":
            old = next(a for a, _, _, _ in lines if a in ("6100", "6200"))
            new = "6300"
            variant = "expense posted to an unrelated expense account"
        elif row.kind == "receipt":
            old = lines[0][0]
            new = str(rng.choice([b for b in BANKS.values() if b != old]))
            variant = "receipt banked in another branch's account"
        else:
            old = lines[0][0]
            new = BANKS[str(row.branch_code)] if old == "1000" else "1000"
            variant = "counter sale settled to an account that does not match the payment method"
        lines = [(new if a == old else a, d, c, t) for a, d, c, t in lines]
        rewrite_entry(w, row.entry_id, lines)
        mark_commit_dirty(w, rng, [row.entry_id])
        log.append(
            record(
                plan,
                variant,
                entries=[row.entry_id],
                documents=[row.key_number],
                magnitude=int(lines[0][1] or lines[0][2]),
                from_account=old,
                to_account=new,
            )
        )
    return w, log


def v26_discounts(world: World, rng: np.random.Generator, plan: Plan) -> tuple[World, list[Record]]:
    w = world.copy()
    log: list[Record] = []
    pool = plan.carriers[~plan.carriers["key"].isin(plan.used)]
    groups = [g for _, g in pool.groupby("group") if len(g) >= 3]
    order = rng.permutation(len(groups))
    for gi in order[: plan.n]:
        group = groups[int(gi)]
        k = min(len(group), int(rng.integers(3, 7)))
        chosen = current_numbers(w, group.sample(n=k, random_state=int(rng.integers(0, 2**31 - 1))))
        rate = float(rng.uniform(0.03, 0.12)) * plan.scale
        entries: list[str] = []
        total_discount = 0
        for row in carrier_rows(chosen):
            il = w["sales_invoice_lines"]
            mask = il["invoice_number"] == row.key_number
            discount = np.round(il.loc[mask, "gross"] * rate).astype("int64")
            total_discount += int(discount.sum())
            w["sales_invoice_lines"] = set_where(il, mask, discount=discount)
            recompute_invoice(w, row.key_number, lines=il.loc[mask, "line_no"].astype(int).tolist())
            entries.append(row.entry_id)
            plan.used.add(row.entry_id)
        mark_commit_dirty(w, rng, entries)
        log.append(
            record(
                plan,
                f"discounts concentrated on one {chosen['group_kind'].iloc[0]}",
                entries=entries,
                documents=chosen["key_number"].tolist(),
                magnitude=total_discount,
                rate=round(rate, 4),
                group=str(chosen["group"].iloc[0]),
            )
        )
    return w, log


def _over_limit(w: World, party: str) -> set[str]:
    exposure = credit_exposure(w)
    return set(exposure.loc[(exposure["party"] == party) & exposure["over_limit"], "invoice_number"])


def v27_round_receipts(world: World, rng: np.random.Generator, plan: Plan) -> tuple[World, list[Record]]:
    w = world.copy()
    log: list[Record] = []
    for row in carrier_rows(take(w, plan, rng, n=plan.n * 3)):
        if len(log) >= plan.n:
            break
        pay = w["payments"]
        p = first_row(pay.loc[pay["entry_id"] == row.entry_id])
        amount = int(p["amount"])
        units = [u for u in (10_000_000, 5_000_000, 1_000_000, 500_000, 100_000) if amount >= 2 * u]
        if not units:
            continue
        unit = units[0]
        new = (amount // unit) * unit
        if new <= 0 or new == amount:
            continue
        party = str(row.party)
        before = _over_limit(w, party)
        trial = w.copy()
        trial["payments"] = set_where(pay, pay["payment_entry_id"] == p["payment_entry_id"], amount=new)
        alloc = trial["payment_allocations"]
        trial["payment_allocations"] = set_where(alloc, alloc["payment_entry_id"] == p["payment_entry_id"], amount=new)
        cr = trial["customer_receipts"]
        trial["customer_receipts"] = set_where(cr, cr["entry_id"] == row.entry_id, amount=new)
        lines = [(a, new if d else 0, new if c else 0, t) for a, d, c, t in entry_lines(trial, row.entry_id)]
        rewrite_entry(trial, row.entry_id, lines)
        refresh_receivables(trial, [str(row.key_number)])
        if _over_limit(trial, party) != before:
            continue
        w = trial
        mark_commit_dirty(w, rng, [row.entry_id])
        log.append(
            record(
                plan,
                "receipt rounded to a round amount",
                entries=[row.entry_id],
                documents=[str(row.key_number)],
                magnitude=amount - new,
                unit_paisa=unit,
            )
        )
    return w, log


def create_credit_invoice(
    w: World,
    rng: np.random.Generator,
    plan: Plan,
    party: str,
    branch: str,
    day: pd.Timestamp,
    items: list[tuple[str, float]],
) -> tuple[str, str] | None:
    """A complete credit sale (document, lines, stock issues, posting, receivable, audit events), or None
    when stock or the customer's credit limit would be breached."""
    je = w["journal_entries"]
    same_day = je[(je["business_date_ad"] == day) & (je["branch_code"] == branch) & ~je["harness_burst_day"]]
    if same_day.empty:
        return None
    template_entry = str(row_at(same_day, int(rng.integers(0, len(same_day))))["entry_id"])
    inv_all = w["sales_invoices"]
    template = first_row(inv_all[(inv_all["payment_method"] == "CREDIT") & ~inv_all["walk_in"]])
    parties = w["parties"].set_index("party_code")
    prices = w["item_prices"]
    wholesale = prices[prices["price_list_code"] == "WHOLESALE"].set_index("item_code")["unit_price"]
    item_meta = w["items"].set_index("item_code")
    issued, _ = slot_after(w, rng, template_entry, "INVOICE")
    created = issued - pd.Timedelta(seconds=float(rng.uniform(5, 25)))
    warehouse = WAREHOUSE[branch]
    rows, moves, taxable, exempt, vat, cost = [], [], 0, 0, 0, 0
    for no, (item, qty) in enumerate(items, start=1):
        if item not in wholesale.index or stock_headroom(w, warehouse, item, issued) < qty:
            return None
        price = int(wholesale[item])
        gross = round(qty * price)
        category = str(item_meta.loc[item, "tax_category_code"])
        line_vat = apply_rate_scalar(gross, 1300) if category == "VAT13" else 0
        unit_cost = _issue_unit_cost(w, warehouse, item, issued)
        value = round(qty * unit_cost)
        rows.append(
            {
                "line_no": no,
                "item_code": item,
                "item_kind": "GOOD",
                "unit_code": str(item_meta.loc[item, "unit_code"]),
                "quantity": qty,
                "unit_price": price,
                "gross": gross,
                "discount": 0,
                "taxable": gross,
                "vat": line_vat,
                "total": gross + line_vat,
                "tax_category_code": category,
            }
        )
        moves.append((no, item, qty, unit_cost, value))
        taxable += gross if category == "VAT13" else 0
        exempt += gross if category != "VAT13" else 0
        vat += line_vat
        cost += value
    total = taxable + exempt + vat
    prefix = INVOICE_PREFIX[branch]
    trial = w.copy()
    seq = next_free_in_series(trial, prefix, day)
    number = f"{prefix}{seq}"
    invoice_id = uuid_near(rng, template_entry)
    lines = [("1100", total, 0, "customer receivable"), ("4000", 0, taxable + exempt, "sales revenue")]
    if vat:
        lines.append(("2100", 0, vat, "output VAT"))
    lines += [("1200", 0, cost, "inventory relief"), ("5000", cost, 0, "cost of sale")]
    entry_id = insert_entry(
        trial,
        rng,
        template_entry=template_entry,
        business_date=day,
        kind="INVOICE",
        document_id=invoice_id,
        rule="builtin-invoice",
        created_by="SYSTEM:accounting-posting/v1",
        branch=branch,
        lines=lines,
        split=plan.split,
        entered_at=issued,
    )
    party_row = parties.loc[party]
    due = day + pd.Timedelta(days=num(party_row["payment_terms_days"]))
    cal = trial["calendar"].set_index("ad_date")
    trial["sales_invoices"] = append_rows(
        trial["sales_invoices"],
        [
            dict(template)
            | {
                "invoice_number": number,
                "invoice_id": invoice_id,
                "branch_code": branch,
                "legal_date_ad": day,
                "legal_date_bs": "{}.{:02d}.{:02d}".format(*cal.loc[day, ["bs_year", "bs_month", "bs_day"]]),
                "buyer_party_code": party,
                "walk_in": False,
                "buyer_pan_token": str(party_row["pan_token"]),
                "buyer_vat_registration": str(party_row["vat_registration"]),
                "payment_method": "CREDIT",
                "payment_due_on": due,
                "total_sales": total,
                "discount": 0,
                "taxable_sales_vat": taxable,
                "vat": vat,
                "tax_exempted_sales": exempt,
                "total_amount": total,
                "created_at_utc": created,
                "prepared_at_utc": created,
                "issued_at_utc": issued,
                "entry_id": entry_id,
                "harness_burst_day": False,
            }
        ],
    )
    trial["sales_invoice_lines"] = append_rows(
        trial["sales_invoice_lines"], [r | {"invoice_number": number} for r in rows]
    )
    inventory_line = len(lines) - 1
    trial["inventory_movements"] = append_rows(
        trial["inventory_movements"],
        [
            {
                "movement_id": uuid_near(rng, entry_id),
                "business_date": day,
                "warehouse_code": warehouse,
                "item_code": item,
                "movement_kind": "ISSUE",
                "quantity": -qty,
                "value_delta": -value,
                "unit_cost": unit_cost,
                "invoice_number": number,
                "invoice_line_no": no,
                "credit_note_number": "",
                "goods_receipt_line_id": "",
                "transfer_number": "",
                "entry_id": entry_id,
                "entry_line_no": inventory_line,
                "created_at_utc": issued,
                "harness_burst_day": False,
            }
            for no, item, qty, unit_cost, value in moves
        ],
    )
    trial["receivable_balances"] = append_rows(
        trial["receivable_balances"],
        [
            {
                "invoice_number": number,
                "branch_code": branch,
                "buyer_party_code": party,
                "issued_on": day,
                "due_on": due,
                "total": total,
                "settled": 0,
                "last_settled_on": pd.NaT,
                "open_state": True,
            }
        ],
    )
    if _over_limit(trial, party) - _over_limit(w, party) - {number}:
        return None
    if number in _over_limit(trial, party):
        return None
    new_events(
        trial,
        rng,
        [
            (
                "sales.order.reserve-credit",
                uuid_near(rng, invoice_id),
                "ird-platform/retail-sale-authority/v2:",
            ),
            ("billing.invoice.prepare", invoice_id, ""),
            ("accounting.post.accept", uuid_near(rng, invoice_id), "accounting-posting:v1:accepted::"),
            ("cbms.bill.accept", uuid_near(rng, invoice_id), ""),
            ("artifact.original.authorize", uuid_near(rng, invoice_id), ""),
        ],
        created,
        branch,
    )
    new_events(
        trial,
        rng,
        [
            ("billing.invoice.issue", invoice_id, ""),
            (COMMIT, entry_id, "ird-platform/resolved-posting/v2:sha256:"),
            ("artifact.original.generate", uuid_near(rng, invoice_id), ""),
        ],
        issued,
        branch,
    )
    w.clear()
    w.update(trial)
    w.pending = trial.pending
    return number, entry_id


def create_full_return(w: World, rng: np.random.Generator, plan: Plan, number: str, day: pd.Timestamp) -> str | None:
    """A one-line credit note returning the whole of a single-line invoice."""
    inv = invoice(w, number)
    branch = str(inv["branch_code"])
    je = w["journal_entries"]
    same_day = je[(je["business_date_ad"] == day) & (je["branch_code"] == branch) & ~je["harness_burst_day"]]
    if same_day.empty:
        return None
    template_entry = str(row_at(same_day, int(rng.integers(0, len(same_day))))["entry_id"])
    issued, _ = slot_after(w, rng, template_entry, "CREDIT_NOTE")
    created = issued - pd.Timedelta(seconds=float(rng.uniform(5, 15)))
    line = first_row(w["sales_invoice_lines"][w["sales_invoice_lines"]["invoice_number"] == number])
    issue = w["inventory_movements"][
        (w["inventory_movements"]["invoice_number"] == number) & (w["inventory_movements"]["movement_kind"] == "ISSUE")
    ].iloc[0]
    template = w["credit_notes"].iloc[0]
    prefix = CN_PREFIX[branch]
    seq = next_free_in_series(w, prefix, day, credit_notes=True)
    cn_number = f"{prefix}{seq}"
    cn_id = uuid_near(rng, template_entry)
    entry_id = insert_entry(
        w,
        rng,
        template_entry=template_entry,
        business_date=day,
        kind="CREDIT_NOTE",
        document_id=cn_id,
        rule="builtin-credit-note",
        created_by="SYSTEM:accounting-posting/v1",
        branch=branch,
        lines=[
            ("4000", 1, 0, "credit-note revenue reversal"),
            ("1100", 0, 1, "credit-note receivable credit"),
        ],
        split=plan.split,
        entered_at=issued,
    )
    cal = w["calendar"].set_index("ad_date")
    w["credit_notes"] = append_rows(
        w["credit_notes"],
        [
            dict(template)
            | {
                "credit_note_number": cn_number,
                "credit_note_id": cn_id,
                "source_invoice_number": number,
                "branch_code": branch,
                "legal_date_ad": day,
                "legal_date_bs": "{}.{:02d}.{:02d}".format(*cal.loc[day, ["bs_year", "bs_month", "bs_day"]]),
                "created_at_utc": created,
                "issued_at_utc": issued,
                "entry_id": entry_id,
                "harness_burst_day": False,
            }
        ],
    )
    w["credit_note_lines"] = append_rows(
        w["credit_note_lines"],
        [
            {
                "credit_note_number": cn_number,
                "line_no": 1,
                "source_invoice_line_no": int(line["line_no"]),
                "item_code": str(line["item_code"]),
                "quantity": float(line["quantity"]),
                "restock_disposition": "RESTOCK",
                "taxable": int(line["taxable"]),
                "vat": int(line["vat"]),
                "total": int(line["total"]),
            }
        ],
    )
    w["inventory_movements"] = append_rows(
        w["inventory_movements"],
        [
            {
                "movement_id": uuid_near(rng, entry_id),
                "business_date": day,
                "warehouse_code": str(issue["warehouse_code"]),
                "item_code": str(line["item_code"]),
                "movement_kind": "RETURN",
                "quantity": float(line["quantity"]),
                "value_delta": -int(issue["value_delta"]),
                "unit_cost": int(issue["unit_cost"]),
                "invoice_number": "",
                "invoice_line_no": pd.NA,
                "credit_note_number": cn_number,
                "goods_receipt_line_id": "",
                "transfer_number": "",
                "entry_id": entry_id,
                "entry_line_no": 4,
                "created_at_utc": issued,
                "harness_burst_day": False,
            }
        ],
    )
    recompute_credit_note(w, cn_number)
    new_events(
        w,
        rng,
        [
            ("billing.credit-note.prepare", cn_id, ""),
            ("accounting.post.accept", uuid_near(rng, cn_id), "accounting-posting:v1:accepted::"),
        ],
        created,
        branch,
    )
    new_events(
        w,
        rng,
        [
            ("billing.credit-note.issue", cn_id, ""),
            (COMMIT, entry_id, "ird-platform/resolved-posting/v2:sha256:"),
            ("billing.credit-note.bill-return.complete", cn_id, ""),
        ],
        issued,
        branch,
    )
    return entry_id


def _month_windows(w: World, plan: Plan) -> list[tuple[list[pd.Timestamp], list[pd.Timestamp]]]:
    """(last clean days of a BS month, first clean days of the next) inside the split."""
    je = w["journal_entries"]
    days = je.loc[~je["harness_burst_day"], ["business_date_ad", "bs_year", "bs_month"]].drop_duplicates(
        "business_date_ad"
    )
    if plan.split_dates is not None:
        days = days[
            (days["business_date_ad"] >= plan.split_dates[0]) & (days["business_date_ad"] <= plan.split_dates[1])
        ]
    days = days.sort_values("business_date_ad")
    months = [g["business_date_ad"].tolist() for _, g in days.groupby(["bs_year", "bs_month"], sort=False)]
    return [(months[i][-2:], months[i + 1][:3]) for i in range(len(months) - 1)] + (
        [(months[-1][-2:], [])] if months else []
    )


def _typical_item(w: World, rng: np.random.Generator, plan: Plan, party: str, branch: str) -> tuple[str, float] | None:
    inv = w["sales_invoices"]
    history = w["sales_invoice_lines"].merge(
        inv.loc[inv["buyer_party_code"] == party, ["invoice_number"]], on="invoice_number"
    )
    pool = (
        history if len(history) else w["sales_invoice_lines"].sample(n=50, random_state=int(rng.integers(0, 2**31 - 1)))
    )
    row = row_at(pool, int(rng.integers(0, len(pool))))
    qty = plan.model.median_qty.get((str(row["item_code"]), False), float(row["quantity"]))
    return str(row["item_code"]), _round_qty(qty, str(row["unit_code"]))


def v28_cutoff_pattern(world: World, rng: np.random.Generator, plan: Plan) -> tuple[World, list[Record]]:
    w = world.copy()
    log: list[Record] = []
    windows = [(end, start) for end, start in _month_windows(w, plan) if end and start]
    customers = plan.carriers
    attempts = 0
    while len(log) < plan.n and attempts < plan.n * 20 and windows and len(customers):
        attempts += 1
        end_days, start_days = windows[int(rng.integers(0, len(windows)))]
        cust = row_at(customers, int(rng.integers(0, len(customers))))
        item = _typical_item(w, rng, plan, str(cust["key"]), str(cust["branch_code"]))
        if item is None:
            continue
        sale_day = end_days[int(rng.integers(0, len(end_days)))]
        trial = w.copy()
        made = create_credit_invoice(trial, rng, plan, str(cust["key"]), str(cust["branch_code"]), sale_day, [item])
        if made is None:
            continue
        number, entry_id = made
        cn_entry = create_full_return(trial, rng, plan, number, start_days[int(rng.integers(0, len(start_days)))])
        if cn_entry is None:
            continue
        w = trial
        log.append(
            record(
                plan,
                "credit sale at a month end reversed early the next month",
                entries=[entry_id, cn_entry],
                documents=[number],
                magnitude=int(invoice(w, number)["total_amount"]),
                customer=str(cust["key"]),
            )
        )
    return w, log


def v29_dormant_sales(world: World, rng: np.random.Generator, plan: Plan) -> tuple[World, list[Record]]:
    w = world.copy()
    log: list[Record] = []
    windows = [end for end, _ in _month_windows(w, plan) if end]
    attempts = 0
    while len(log) < plan.n and attempts < plan.n * 20 and windows:
        attempts += 1
        end_days = windows[int(rng.integers(0, len(windows)))]
        day = end_days[int(rng.integers(0, len(end_days)))]
        inv = w["sales_invoices"]
        active = inv.loc[
            (inv["legal_date_ad"] > day - pd.Timedelta(days=60)) & (inv["legal_date_ad"] <= day),
            "buyer_party_code",
        ]
        dormant = plan.carriers[~plan.carriers["key"].isin(set(active))]
        if dormant.empty:
            continue
        cust = row_at(dormant, int(rng.integers(0, len(dormant))))
        lines: list[tuple[str, float]] = []
        for _ in range(int(rng.integers(1, 4))):
            item = _typical_item(w, rng, plan, str(cust["key"]), str(cust["branch_code"]))
            if item and item[0] not in [i for i, _ in lines]:
                lines.append(item)
        made = create_credit_invoice(w, rng, plan, str(cust["key"]), str(cust["branch_code"]), day, lines)
        if made is None:
            continue
        number, entry_id = made
        log.append(
            record(
                plan,
                "credit sale to a dormant customer just before the period end",
                entries=[entry_id],
                documents=[number],
                magnitude=int(invoice(w, number)["total_amount"]),
                customer=str(cust["key"]),
            )
        )
    return w, log


def v30_cost_creep(world: World, rng: np.random.Generator, plan: Plan) -> tuple[World, list[Record]]:
    w = world.copy()
    log: list[Record] = []
    for row in carrier_rows(take(w, plan, rng)):
        factor = 1 + float(rng.uniform(0.15, 0.6)) * plan.scale
        bill_lines = w["purchase_bill_lines"][w["purchase_bill_lines"]["bill_id"] == row.key_number]
        grl = w["goods_receipt_lines"]
        gr_lines = grl[grl["goods_receipt_line_id"].isin(bill_lines["goods_receipt_line_id"])]
        pol = w["purchase_order_lines"]
        po_mask = pol["purchase_order_line_id"].isin(gr_lines["purchase_order_line_id"])
        new_cost = np.round(pol.loc[po_mask, "unit_cost"] * factor).astype("int64")
        cost_of = dict(zip(pol.loc[po_mask, "purchase_order_line_id"], new_cost, strict=True))
        po = pol.loc[po_mask].assign(unit_cost=new_cost)
        po["subtotal"] = np.round(po["quantity"] * po["unit_cost"]).astype("int64")
        taxed = po["tax"] > 0
        po["tax"] = np.where(taxed, [apply_rate_scalar(int(s), 1300) for s in po["subtotal"]], 0)
        po["total"] = po["subtotal"] + po["tax"]
        pol = pol.copy()
        pol.loc[po_mask, ["unit_cost", "subtotal", "tax", "total"]] = po[["unit_cost", "subtotal", "tax", "total"]]
        w["purchase_order_lines"] = pol
        gl = gr_lines.copy()
        gl["subtotal"] = [
            round(q * cost_of[p]) for q, p in zip(gl["quantity"], gl["purchase_order_line_id"], strict=True)
        ]
        gl["total"] = gl["subtotal"]
        grl = grl.copy()
        grl.loc[gl.index, ["subtotal", "total"]] = gl[["subtotal", "total"]]
        w["goods_receipt_lines"] = grl
        new_sub = dict(zip(gl["goods_receipt_line_id"], gl["subtotal"], strict=True))
        mov = w["inventory_movements"]
        m_mask = mov["goods_receipt_line_id"].isin(new_sub)
        mv = mov.loc[m_mask].copy()
        mv["value_delta"] = mv["goods_receipt_line_id"].map(new_sub).astype("int64")
        mv["unit_cost"] = np.round(mv["value_delta"] / mv["quantity"]).astype("int64")
        mov = mov.copy()
        mov.loc[m_mask, ["value_delta", "unit_cost"]] = mv[["value_delta", "unit_cost"]]
        w["inventory_movements"] = mov
        bl = w["purchase_bill_lines"].copy()
        b_mask = bl["bill_id"] == row.key_number
        bl.loc[b_mask, "accrued_subtotal"] = bl.loc[b_mask, "goods_receipt_line_id"].map(new_sub).astype("int64")
        bl.loc[b_mask, "billed_subtotal"] = bl.loc[b_mask, "accrued_subtotal"]
        tax = [
            apply_rate_scalar(int(s), 1300) if c == "TAXABLE_DOMESTIC" else 0
            for s, c in zip(bl.loc[b_mask, "billed_subtotal"], bl.loc[b_mask, "tax_classification"], strict=True)
        ]
        bl.loc[b_mask, ["expected_tax", "billed_tax", "claimable_tax"]] = np.column_stack([tax, tax, tax])
        bl.loc[b_mask, "billed_total"] = bl.loc[b_mask, "billed_subtotal"] + bl.loc[b_mask, "billed_tax"]
        w["purchase_bill_lines"] = bl
        sub, tax_total = int(bl.loc[b_mask, "billed_subtotal"].sum()), int(bl.loc[b_mask, "billed_tax"].sum())
        w["purchase_bills"] = set_where(
            w["purchase_bills"],
            w["purchase_bills"]["bill_id"] == row.key_number,
            accrued_subtotal=sub,
            subtotal=sub,
            tax=tax_total,
            total=sub + tax_total,
        )
        posting = [("2010", sub, 0, "clear received-not-invoiced accrual")]
        if tax_total:
            posting.append(("1210", tax_total, 0, "purchase bill input VAT"))
        posting.append(("2000", 0, sub + tax_total, "supplier bill payable"))
        rewrite_entry(w, row.entry_id, posting)
        gr_ids = gl["goods_receipt_id"].unique().tolist()
        touched = [row.entry_id]
        for gr_id in gr_ids:
            gr = w["goods_receipts"]
            gr_total = int(
                w["goods_receipt_lines"].loc[w["goods_receipt_lines"]["goods_receipt_id"] == gr_id, "subtotal"].sum()
            )
            w["goods_receipts"] = set_where(gr, gr["goods_receipt_id"] == gr_id, total=gr_total)
            gr_entry = str(gr.loc[gr["goods_receipt_id"] == gr_id, "entry_id"].iloc[0])
            rewrite_entry(
                w,
                gr_entry,
                [
                    ("1200", gr_total, 0, "physical purchase receipt"),
                    ("2010", 0, gr_total, "goods received not invoiced"),
                ],
            )
            touched.append(gr_entry)
        alloc = w["supplier_payment_allocations"]
        a_mask = alloc["bill_id"] == row.key_number
        if a_mask.any():
            pay_id = str(alloc.loc[a_mask, "payment_id"].iloc[0])
            old = int(alloc.loc[a_mask, "amount"].iloc[0])
            w["supplier_payment_allocations"] = set_where(
                alloc, a_mask, payable_total=sub + tax_total, amount=sub + tax_total, withholding_base=sub
            )
            pay = w["supplier_payments"]
            p_mask = pay["payment_id"] == pay_id
            new_amount = int(pay.loc[p_mask, "amount"].iloc[0]) - old + sub + tax_total
            w["supplier_payments"] = set_where(pay, p_mask, amount=new_amount)
            p = first_row(w["supplier_payments"].loc[p_mask])
            rewrite_entry(
                w,
                str(p["entry_id"]),
                [
                    ("2000", new_amount, 0, "allocated supplier payment"),
                    (str(p["funding_account_code"]), 0, new_amount, "net supplier payment"),
                ],
            )
            touched.append(str(p["entry_id"]))
        mark_commit_dirty(w, rng, touched)
        log.append(
            record(
                plan,
                "purchase-order unit costs above the item's history, documents consistent",
                entries=touched,
                documents=[row.key_number],
                magnitude=sub - int(row.amount),
                factor=round(factor, 4),
            )
        )
    return w, log


__all__ = ["BANKS", "refresh_receivables"]
