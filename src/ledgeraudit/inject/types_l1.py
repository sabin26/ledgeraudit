"""Rule-detectable violations V01-V16 (target: Layer 1)."""

from __future__ import annotations

import math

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
    World,
    entry_lines,
    invoice,
    mark_commit_dirty,
    num,
    recompute_invoice,
    refresh_receivables,
    rewrite_entry,
    set_where,
    shift_series,
    split_number,
    uuid_near,
)
from ledgeraudit.money import apply_rate, apply_rate_scalar

UNKNOWN_ACCOUNTS = ("4100", "4010", "6400", "1400")
WRONG_VAT_BP = (1000, 1100, 1200, 1400, 1500)
WRONG_RENT_TDS_BP = (150, 500, 1500)


def _bounded(value: float, upper: int) -> int:
    return max(1, min(round(value), upper))


def v01_unbalanced(world: World, rng: np.random.Generator, plan: Plan) -> tuple[World, list[Record]]:
    w = world.copy()
    log: list[Record] = []
    target = {"INVOICE": "4000", "MANUAL_JOURNAL": None, "PURCHASE_BILL": "2000"}
    for row in carrier_rows(take(w, plan, rng)):
        lines = entry_lines(w, row.entry_id)
        account = target.get(row.document_kind) or lines[0][0]
        i = next(k for k, line in enumerate(lines) if line[0] == account)
        a, d, c, text = lines[i]
        current = d or c
        delta = _bounded(plan.model.amount(rng, account, plan.scale), int(current * 0.9))
        sign = 1 if rng.random() < 0.5 else -1
        lines[i] = (a, d + sign * delta if d else 0, c + sign * delta if c else 0, text)
        rewrite_entry(w, row.entry_id, lines)
        mark_commit_dirty(w, rng, [row.entry_id])
        log.append(
            record(
                plan,
                "line amount changed",
                entries=[row.entry_id],
                documents=[row.document_id],
                magnitude=delta,
                account=account,
                sign=sign,
            )
        )
    return w, log


def v02_invalid_account(world: World, rng: np.random.Generator, plan: Plan) -> tuple[World, list[Record]]:
    w = world.copy()
    log: list[Record] = []
    for k, row in enumerate(carrier_rows(take(w, plan, rng))):
        lines = entry_lines(w, row.entry_id)
        i = next(j for j, line in enumerate(lines) if line[0] == "4000")
        if k % 2 == 0:
            code, variant = str(rng.choice(UNKNOWN_ACCOUNTS)), "account not in the chart"
        else:
            code, variant = "1500", "account closed for posting"
            w["accounts"] = set_where(w["accounts"], w["accounts"]["account_code"] == code, posting_allowed=False)
        _a, d, c, text = lines[i]
        lines[i] = (code, d, c, text)
        rewrite_entry(w, row.entry_id, lines)
        mark_commit_dirty(w, rng, [row.entry_id])
        log.append(
            record(
                plan,
                variant,
                entries=[row.entry_id],
                documents=[row.document_id],
                magnitude=d + c,
                account=code,
            )
        )
    return w, log


def _vat13_line(w: World, number: str, rng: np.random.Generator) -> Row:
    il = w["sales_invoice_lines"]
    rows = il[(il["invoice_number"] == number) & (il["tax_category_code"] == "VAT13")]
    return row_at(rows, int(rng.integers(0, len(rows))))


def v03_wrong_vat(world: World, rng: np.random.Generator, plan: Plan) -> tuple[World, list[Record]]:
    w = world.copy()
    log: list[Record] = []
    for k, row in enumerate(carrier_rows(take(w, plan, rng))):
        line = _vat13_line(w, row.key_number, rng)
        if k % 2 == 0:
            rate = int(rng.choice(WRONG_VAT_BP))
            vat, variant = apply_rate_scalar(int(line["taxable"]), rate), f"rate {rate / 100:.0f} %"
        else:
            nudge = int(rng.integers(2, 100)) * (1 if rng.random() < 0.5 else -1)
            vat, variant = max(0, int(line["vat"]) + round(nudge * plan.scale)), "rounding manipulation"
        il = w["sales_invoice_lines"]
        mask = (il["invoice_number"] == row.key_number) & (il["line_no"] == line["line_no"])
        w["sales_invoice_lines"] = set_where(il, mask, vat=vat)
        recompute_invoice(w, row.key_number, lines=[int(line["line_no"])], keep_vat=True)
        mark_commit_dirty(w, rng, [row.entry_id])
        log.append(
            record(
                plan,
                variant,
                entries=[row.entry_id],
                documents=[row.key_number],
                lines=[f"{row.key_number}#{int(line['line_no'])}"],
                magnitude=vat - int(line["vat"]),
            )
        )
    return w, log


def v04_ledger_register(world: World, rng: np.random.Generator, plan: Plan) -> tuple[World, list[Record]]:
    w = world.copy()
    log: list[Record] = []
    for row in carrier_rows(take(w, plan, rng)):
        lines = entry_lines(w, row.entry_id)
        i_vat = next(j for j, line in enumerate(lines) if line[0] == "2100")
        i_rev = next(j for j, line in enumerate(lines) if line[0] == "4000")
        vat = lines[i_vat][2]
        delta = _bounded(vat * rng.uniform(0.1, 0.9) * plan.scale, vat - 1)
        lines[i_vat] = ("2100", 0, vat - delta, lines[i_vat][3])
        lines[i_rev] = ("4000", 0, lines[i_rev][2] + delta, lines[i_rev][3])
        rewrite_entry(w, row.entry_id, lines)
        mark_commit_dirty(w, rng, [row.entry_id])
        log.append(
            record(
                plan,
                "VAT moved to revenue",
                entries=[row.entry_id],
                documents=[row.key_number],
                magnitude=delta,
            )
        )
    return w, log


def v05_exempt_vat(world: World, rng: np.random.Generator, plan: Plan) -> tuple[World, list[Record]]:
    w = world.copy()
    log: list[Record] = []
    for row in carrier_rows(take(w, plan, rng)):
        il = w["sales_invoice_lines"]
        rows = il[il["invoice_number"] == row.key_number]
        exempt = rows[rows["tax_category_code"] == "EXEMPT"]
        if len(exempt) and (rng.random() < 0.5 or len(exempt) == len(rows)):
            line = row_at(exempt, int(rng.integers(0, len(exempt))))
            vat, variant = apply_rate_scalar(int(line["taxable"]), 1300), "VAT on an EXEMPT line"
        else:
            taxed = rows[rows["tax_category_code"] == "VAT13"]
            line = row_at(taxed, int(rng.integers(0, len(taxed))))
            vat, variant = 0, "no VAT on a VAT13 line"
        mask = (il["invoice_number"] == row.key_number) & (il["line_no"] == line["line_no"])
        w["sales_invoice_lines"] = set_where(il, mask, vat=vat)
        recompute_invoice(w, row.key_number, lines=[int(line["line_no"])], keep_vat=True)
        mark_commit_dirty(w, rng, [row.entry_id])
        log.append(
            record(
                plan,
                variant,
                entries=[row.entry_id],
                documents=[row.key_number],
                lines=[f"{row.key_number}#{int(line['line_no'])}"],
                magnitude=vat - int(line["vat"]),
            )
        )
    return w, log


def v06_buyer_pan(world: World, rng: np.random.Generator, plan: Plan) -> tuple[World, list[Record]]:
    w = world.copy()
    log: list[Record] = []
    for row in carrier_rows(take(w, plan, rng)):
        inv = w["sales_invoices"]
        w["sales_invoices"] = set_where(inv, inv["invoice_number"] == row.key_number, buyer_pan_token="")
        mark_commit_dirty(w, rng, [row.entry_id])
        log.append(
            record(
                plan,
                "buyer PAN removed",
                entries=[row.entry_id],
                documents=[row.key_number],
                magnitude=int(invoice(w, row.key_number)["total_amount"]),
            )
        )
    return w, log


def v07_numbering(world: World, rng: np.random.Generator, plan: Plan) -> tuple[World, list[Record]]:
    """A gap before an invoice: it and every later number in its series move up by 1-5."""
    w = world.copy()
    log: list[Record] = []
    for row in carrier_rows(take(w, plan, rng)):
        number = str(invoice_by_entry(w, row.entry_id)["invoice_number"])
        prefix, seq = split_number(number)
        width = 1 if rng.random() < 0.6 else int(rng.integers(2, 6))
        shift_series(w, prefix, seq, width)
        mark_commit_dirty(w, rng, [row.entry_id])
        log.append(
            record(
                plan,
                "number gap" if width == 1 else "block of numbers skipped",
                entries=[row.entry_id],
                documents=[f"{prefix}{seq + width}"],
                magnitude=0,
                gap=width,
                original=number,
            )
        )
    return w, log


def invoice_by_entry(w: World, entry_id: str) -> pd.Series:
    inv = w["sales_invoices"]
    return inv.loc[inv["entry_id"] == entry_id].iloc[0]


def recompute_credit_note(w: World, number: str) -> None:
    """CN header and posting from its lines and return movements; refresh the source invoice's receivable."""
    lines = w["credit_note_lines"][w["credit_note_lines"]["credit_note_number"] == number]
    cn = first_row(w["credit_notes"].loc[w["credit_notes"]["credit_note_number"] == number])
    vat, total = int(lines["vat"].sum()), int(lines["total"].sum())
    taxable = int(lines["taxable"].sum())
    w["credit_notes"] = set_where(
        w["credit_notes"],
        w["credit_notes"]["credit_note_number"] == number,
        taxable_sales_vat=taxable if vat else 0,
        tax_exempted_sales=0 if vat else taxable,
        vat=vat,
        total_amount=total,
        total_sales=total,
    )
    mov = w["inventory_movements"]
    cost = int(mov.loc[(mov["credit_note_number"] == number) & (mov["movement_kind"] == "RETURN"), "value_delta"].sum())
    posting = [("4000", taxable, 0, "credit-note revenue reversal")]
    if vat:
        posting.append(("2100", vat, 0, "credit-note output VAT reversal"))
    posting += [
        ("1100", 0, total, "credit-note receivable credit"),
        ("1200", cost, 0, "credit-note restock"),
        ("5000", 0, cost, "credit-note cost reversal"),
    ]
    rewrite_entry(w, str(cn["entry_id"]), posting)
    w["inventory_movements"] = set_where(
        mov,
        (mov["credit_note_number"] == number) & (mov["movement_kind"] == "RETURN"),
        entry_line_no=len(posting) - 1,
    )
    refresh_receivables(w, [str(cn["source_invoice_number"])])


def v08_credit_note(world: World, rng: np.random.Generator, plan: Plan) -> tuple[World, list[Record]]:
    w = world.copy()
    log: list[Record] = []
    variants = ["exceeds its invoice", "predates its invoice", "no source invoice"]
    for k, row in enumerate(carrier_rows(take(w, plan, rng))):
        variant = variants[k % 3] if row.gap_days <= 2 else variants[(k % 2) * 2]
        cn = first_row(w["credit_notes"].loc[w["credit_notes"]["credit_note_number"] == row.key_number])
        source = str(cn["source_invoice_number"])
        magnitude = 0
        if variant == "exceeds its invoice":
            cnl = w["credit_note_lines"]
            line = first_row(cnl.loc[cnl["credit_note_number"] == row.key_number])
            il = w["sales_invoice_lines"]
            src = il.loc[(il["invoice_number"] == source) & (il["line_no"] == line["source_invoice_line_no"])].iloc[0]
            qty = float(src["quantity"]) * float(rng.uniform(1.2, 2.0) * plan.scale + (1 - plan.scale))
            qty = max(qty, float(src["quantity"]) + 1)
            taxable = round(int(src["taxable"]) * qty / float(src["quantity"]))
            vat = apply_rate_scalar(taxable, 1300) if src["tax_category_code"] == "VAT13" else 0
            magnitude = taxable + vat - int(line["total"])
            w["credit_note_lines"] = set_where(
                cnl,
                cnl["credit_note_number"] == row.key_number,
                quantity=qty,
                taxable=taxable,
                vat=vat,
                total=taxable + vat,
            )
            mov = w["inventory_movements"]
            m_mask = (mov["credit_note_number"] == row.key_number) & (mov["movement_kind"] == "RETURN")
            unit = int(mov.loc[m_mask, "unit_cost"].iloc[0])
            w["inventory_movements"] = set_where(mov, m_mask, quantity=qty, value_delta=round(qty * unit))
            recompute_credit_note(w, row.key_number)
        elif variant == "predates its invoice":
            new_date = pd.Timestamp(row.invoice_date) - pd.Timedelta(days=1)
            cal = w["calendar"].set_index("ad_date")
            w["credit_notes"] = set_where(
                w["credit_notes"],
                w["credit_notes"]["credit_note_number"] == row.key_number,
                legal_date_ad=new_date,
                legal_date_bs="{}.{:02d}.{:02d}".format(*cal.loc[new_date, ["bs_year", "bs_month", "bs_day"]]),
            )
            je = w["journal_entries"]
            w["journal_entries"] = set_where(
                je,
                je["entry_id"] == row.entry_id,
                business_date_ad=new_date,
                bs_year=num(cal.loc[new_date, "bs_year"]),
                bs_month=num(cal.loc[new_date, "bs_month"]),
                bs_day=num(cal.loc[new_date, "bs_day"]),
            )
            mov = w["inventory_movements"]
            w["inventory_movements"] = set_where(
                mov, mov["credit_note_number"] == row.key_number, business_date=new_date
            )
            magnitude = int(cn["total_amount"])
        else:
            prefix, _ = split_number(source)
            ghost = f"{prefix}{int(rng.integers(90_000, 99_999))}"
            w["credit_notes"] = set_where(
                w["credit_notes"],
                w["credit_notes"]["credit_note_number"] == row.key_number,
                source_invoice_number=ghost,
            )
            refresh_receivables(w, [source])
            magnitude = int(cn["total_amount"])
        mark_commit_dirty(w, rng, [row.entry_id])
        log.append(
            record(
                plan,
                variant,
                entries=[row.entry_id],
                documents=[row.key_number],
                magnitude=magnitude,
                source_invoice=source,
            )
        )
    return w, log


def _payment_posting(w: World, payment_id: str) -> None:
    pay = first_row(w["supplier_payments"].loc[w["supplier_payments"]["payment_id"] == payment_id])
    gross, tds = int(pay["amount"]), int(pay["withholding"])
    lines = [
        ("2000", gross, 0, "allocated supplier payment"),
        (str(pay["funding_account_code"]), 0, gross - tds, "net supplier payment"),
    ]
    if tds:
        lines.append(("2110", 0, tds, "supplier income tax withheld"))
    rewrite_entry(w, str(pay["entry_id"]), lines)


def v09_rent_tds(world: World, rng: np.random.Generator, plan: Plan) -> tuple[World, list[Record]]:
    w = world.copy()
    log: list[Record] = []
    for k, row in enumerate(carrier_rows(take(w, plan, rng))):
        alloc = w["supplier_payment_allocations"]
        a_mask = alloc["payment_id"] == row.key_number
        base = int(alloc.loc[a_mask, "withholding_base"].sum())
        before = int(alloc.loc[a_mask, "withholding"].sum())
        if k % 2 == 0:
            rate, variant = 0, "TDS omitted"
            w["supplier_payments"] = set_where(
                w["supplier_payments"],
                w["supplier_payments"]["payment_id"] == row.key_number,
                withholding=0,
                withholding_rule="EXEMPT_PAYMENT",
                withholding_basis="Goods and utility supplies from a VAT-registered supplier",
            )
            w["supplier_payment_allocations"] = set_where(alloc, a_mask, withholding=0)
        else:
            rate = int(rng.choice(WRONG_RENT_TDS_BP))
            variant = f"TDS at {rate / 100:g} %"
            amounts = apply_rate(alloc.loc[a_mask, "withholding_base"], rate)
            w["supplier_payment_allocations"] = set_where(alloc, a_mask, withholding=amounts)
            w["supplier_payments"] = set_where(
                w["supplier_payments"],
                w["supplier_payments"]["payment_id"] == row.key_number,
                withholding=int(np.sum(amounts)),
            )
        _payment_posting(w, row.key_number)
        mark_commit_dirty(w, rng, [row.entry_id])
        after_tds = int(
            w["supplier_payment_allocations"]
            .loc[w["supplier_payment_allocations"]["payment_id"] == row.key_number, "withholding"]
            .sum()
        )
        log.append(
            record(
                plan,
                variant,
                entries=[row.entry_id],
                payments=[row.key_number],
                magnitude=before - after_tds,
                base=base,
                rate_bp=rate,
            )
        )
    return w, log


def v10_input_vat(world: World, rng: np.random.Generator, plan: Plan) -> tuple[World, list[Record]]:
    w = world.copy()
    log: list[Record] = []
    for row in carrier_rows(take(w, plan, rng)):
        if row.kind == "rent_expense":
            ex = w["purchase_expenses"]
            e = first_row(ex.loc[ex["expense_id"] == row.key_number])
            tax = apply_rate_scalar(int(e["subtotal"]), 1300)
            total = int(e["subtotal"]) + tax
            w["purchase_expenses"] = set_where(
                ex, ex["expense_id"] == row.key_number, tax=tax, total=total, claimable_tax=tax
            )
            rewrite_entry(
                w,
                row.entry_id,
                [
                    ("6100", int(e["subtotal"]), 0, str(e["description"])),
                    ("1210", tax, 0, "purchase expense input VAT"),
                    ("2000", 0, total, "supplier expense payable"),
                ],
            )
            alloc = w["supplier_payment_allocations"]
            a_mask = alloc["expense_id"] == row.key_number
            touched = [row.entry_id]
            if a_mask.any():
                payment_id = str(alloc.loc[a_mask, "payment_id"].iloc[0])
                w["supplier_payment_allocations"] = set_where(alloc, a_mask, payable_total=total, amount=total)
                pay = w["supplier_payments"]
                p_mask = pay["payment_id"] == payment_id
                w["supplier_payments"] = set_where(pay, p_mask, amount=int(pay.loc[p_mask, "amount"].iloc[0]) + tax)
                _payment_posting(w, payment_id)
                touched.append(str(pay.loc[p_mask, "entry_id"].iloc[0]))
            mark_commit_dirty(w, rng, touched)
            log.append(
                record(
                    plan,
                    "input VAT on an exempt (non-claimable) rent expense",
                    entries=touched,
                    documents=[row.key_number],
                    magnitude=tax,
                )
            )
        else:
            bills = w["purchase_bills"]
            w["purchase_bills"] = set_where(bills, bills["bill_id"] == row.key_number, supplier_pan_token="")
            mark_commit_dirty(w, rng, [row.entry_id])
            tax = int(bills.loc[bills["bill_id"] == row.key_number, "tax"].iloc[0])
            log.append(
                record(
                    plan,
                    "input VAT with no supplier PAN",
                    entries=[row.entry_id],
                    documents=[row.key_number],
                    magnitude=tax,
                )
            )
    return w, log


def v11_missing_cogs(world: World, rng: np.random.Generator, plan: Plan) -> tuple[World, list[Record]]:
    w = world.copy()
    log: list[Record] = []
    for row in carrier_rows(take(w, plan, rng)):
        lines = entry_lines(w, row.entry_id)
        cost = next(line[1] for line in lines if line[0] == "5000")
        rewrite_entry(w, row.entry_id, [line for line in lines if line[0] not in ("1200", "5000")])
        mark_commit_dirty(w, rng, [row.entry_id])
        log.append(
            record(
                plan,
                "COGS and inventory relief dropped",
                entries=[row.entry_id],
                documents=[row.key_number],
                magnitude=cost,
            )
        )
    return w, log


def v12_cutoff(world: World, rng: np.random.Generator, plan: Plan) -> tuple[World, list[Record]]:
    w = world.copy()
    log: list[Record] = []
    cal = w["calendar"].set_index("ad_date")
    for k, row in enumerate(carrier_rows(take(w, plan, rng))):
        inv = w["sales_invoices"]
        mask = inv["invoice_number"] == row.key_number
        legal = pd.Timestamp(row.invoice_date)
        if k % 2 == 0 or row.payment_method != "CREDIT":
            days = int(row.days_to_month_end) + int(rng.integers(1, 3))
            new = legal + pd.Timedelta(days=days)
            if new not in cal.index:
                new = legal - pd.Timedelta(days=int(rng.integers(1, 4)))
            bs = "{}.{:02d}.{:02d}".format(*cal.loc[new, ["bs_year", "bs_month", "bs_day"]])
            update: dict[str, object] = {"legal_date_ad": new, "legal_date_bs": bs}
            due = inv.loc[mask, "payment_due_on"].iloc[0]
            if pd.notna(due) and due < new:
                update["payment_due_on"] = new + (due - legal)
            w["sales_invoices"] = set_where(inv, mask, **update)
            recv = w["receivable_balances"]
            r_update: dict[str, object] = {"issued_on": new}
            if "payment_due_on" in update:
                r_update["due_on"] = update["payment_due_on"]
            w["receivable_balances"] = set_where(recv, recv["invoice_number"] == row.key_number, **r_update)
            variant, shift = "invoice dated outside its entry's period", (new - legal).days
        else:
            shift = -int(rng.integers(1, 16))
            due = legal + pd.Timedelta(days=shift)
            w["sales_invoices"] = set_where(inv, mask, payment_due_on=due)
            recv = w["receivable_balances"]
            w["receivable_balances"] = set_where(recv, recv["invoice_number"] == row.key_number, due_on=due)
            variant = "due date before invoice date"
        mark_commit_dirty(w, rng, [row.entry_id])
        log.append(
            record(
                plan,
                variant,
                entries=[row.entry_id],
                documents=[row.key_number],
                magnitude=int(invoice(w, row.key_number)["total_amount"]),
                days=shift,
            )
        )
    return w, log


def v13_off_list_price(world: World, rng: np.random.Generator, plan: Plan) -> tuple[World, list[Record]]:
    w = world.copy()
    log: list[Record] = []
    for row in carrier_rows(take(w, plan, rng)):
        il = w["sales_invoice_lines"]
        rows = il[il["invoice_number"] == row.key_number]
        line = row_at(rows, int(rng.integers(0, len(rows))))
        factor = 1 + (float(rng.uniform(1.1, 3.0)) - 1) * plan.scale
        price = round(int(line["unit_price"]) * factor)
        before = int(invoice(w, row.key_number)["total_amount"])
        mask = (il["invoice_number"] == row.key_number) & (il["line_no"] == line["line_no"])
        w["sales_invoice_lines"] = set_where(il, mask, unit_price=price)
        recompute_invoice(w, row.key_number, lines=[int(line["line_no"])])
        mark_commit_dirty(w, rng, [row.entry_id])
        log.append(
            record(
                plan,
                "price above list",
                entries=[row.entry_id],
                documents=[row.key_number],
                lines=[f"{row.key_number}#{int(line['line_no'])}"],
                magnitude=int(invoice(w, row.key_number)["total_amount"]) - before,
                factor=round(factor, 4),
            )
        )
    return w, log


def v14_three_way(world: World, rng: np.random.Generator, plan: Plan) -> tuple[World, list[Record]]:
    w = world.copy()
    log: list[Record] = []
    for k, row in enumerate(carrier_rows(take(w, plan, rng))):
        bl = w["purchase_bill_lines"]
        rows = bl[bl["bill_id"] == row.key_number]
        line = row_at(rows, int(rng.integers(0, len(rows))))
        mask = (bl["bill_id"] == row.key_number) & (bl["line_no"] == line["line_no"])
        if k % 2 == 0:
            extra = max(1.0, math.ceil(float(line["quantity"]) * rng.uniform(0.05, 0.5) * plan.scale))
            qty = float(line["quantity"]) + extra
            unit = int(line["billed_subtotal"]) / float(line["quantity"])
            subtotal = round(qty * unit)
            tax = apply_rate_scalar(subtotal, 1300) if line["tax_classification"] == "TAXABLE_DOMESTIC" else 0
            w["purchase_bill_lines"] = set_where(
                bl,
                mask,
                quantity=qty,
                billed_subtotal=subtotal,
                expected_tax=tax,
                billed_tax=tax,
                claimable_tax=tax,
                billed_total=subtotal + tax,
            )
            grl = w["goods_receipt_lines"]
            w["goods_receipt_lines"] = set_where(
                grl, grl["goods_receipt_line_id"] == line["goods_receipt_line_id"], billed_quantity=qty
            )
            lines_all = w["purchase_bill_lines"][w["purchase_bill_lines"]["bill_id"] == row.key_number]
            accrued, billed = (
                int(lines_all["accrued_subtotal"].sum()),
                int(lines_all["billed_subtotal"].sum()),
            )
            tax_total = int(lines_all["billed_tax"].sum())
            bills = w["purchase_bills"]
            w["purchase_bills"] = set_where(
                bills,
                bills["bill_id"] == row.key_number,
                subtotal=billed,
                tax=tax_total,
                total=billed + tax_total,
            )
            posting = [
                ("2010", accrued, 0, "clear received-not-invoiced accrual"),
                ("5110", billed - accrued, 0, "purchase price variance"),
            ]
            if tax_total:
                posting.append(("1210", tax_total, 0, "purchase bill input VAT"))
            posting.append(("2000", 0, billed + tax_total, "supplier bill payable"))
            rewrite_entry(w, row.entry_id, posting)
            variant, magnitude = "billed more than received", subtotal - int(line["billed_subtotal"])
        else:
            w["purchase_bill_lines"] = set_where(
                bl, mask, goods_receipt_line_id=uuid_near(rng, str(line["goods_receipt_line_id"]))
            )
            variant, magnitude = "bill line without a goods receipt", int(line["billed_total"])
        mark_commit_dirty(w, rng, [row.entry_id])
        log.append(
            record(
                plan,
                variant,
                entries=[row.entry_id],
                documents=[row.key_number],
                lines=[f"{row.key_number}#{int(line['line_no'])}"],
                magnitude=magnitude,
            )
        )
    return w, log


def v15_stock_ledger(world: World, rng: np.random.Generator, plan: Plan) -> tuple[World, list[Record]]:
    w = world.copy()
    log: list[Record] = []
    for k, row in enumerate(carrier_rows(take(w, plan, rng))):
        mov = w["inventory_movements"]
        issues = mov[(mov["invoice_number"] == row.key_number) & (mov["movement_kind"] == "ISSUE")]
        issue = row_at(issues, int(rng.integers(0, len(issues))))
        if k % 2 == 0:
            delta = _bounded(
                abs(int(issue["value_delta"])) * rng.uniform(0.05, 0.5) * plan.scale,
                abs(int(issue["value_delta"])),
            )
            w["inventory_movements"] = set_where(
                mov, mov["movement_id"] == issue["movement_id"], value_delta=int(issue["value_delta"]) + delta
            )
            variant, magnitude, moved = (
                "movement value differs from the ledger",
                delta,
                [str(issue["movement_id"])],
            )
        else:
            on_hand = float(
                mov[
                    (mov["warehouse_code"] == issue["warehouse_code"])
                    & (mov["item_code"] == issue["item_code"])
                    & (mov["created_at_utc"] <= issue["created_at_utc"])
                ]["quantity"].sum()
            )
            qty = math.ceil(max(on_hand, 0) + 1 + rng.integers(1, 10))
            value = -round(qty * int(issue["unit_cost"]))
            new_id = uuid_near(rng, str(issue["movement_id"]))
            fake = dict(issue) | {"movement_id": new_id, "quantity": -float(qty), "value_delta": value}
            w["inventory_movements"] = pd.concat(
                [mov, pd.DataFrame([fake]).astype(mov.dtypes.to_dict())], ignore_index=True
            )
            lines = entry_lines(w, row.entry_id)
            lines = [(a, d - value if a == "5000" else d, c - value if a == "1200" else c, t) for a, d, c, t in lines]
            rewrite_entry(w, row.entry_id, lines)
            variant, magnitude, moved = "fictitious issue drives stock negative", -value, [new_id]
        mark_commit_dirty(w, rng, [row.entry_id])
        log.append(
            record(
                plan,
                variant,
                entries=[row.entry_id],
                documents=[row.key_number],
                movements=moved,
                magnitude=magnitude,
            )
        )
    return w, log


def v16_receivables(world: World, rng: np.random.Generator, plan: Plan) -> tuple[World, list[Record]]:
    w = world.copy()
    log: list[Record] = []
    for row in carrier_rows(take(w, plan, rng)):
        if row.kind == "credit_invoice":
            recv = w["receivable_balances"]
            mask = recv["invoice_number"] == row.key_number
            total, settled = int(recv.loc[mask, "total"].iloc[0]), int(recv.loc[mask, "settled"].iloc[0])
            delta = _bounded(total * rng.uniform(0.05, 0.5) * plan.scale, total)
            new = settled + delta if settled + delta <= total else max(0, settled - delta)
            w["receivable_balances"] = set_where(recv, mask, settled=new, open_state=total > new)
            variant, magnitude = "subledger settled amount altered", abs(new - settled)
        else:
            lines = entry_lines(w, row.entry_id)
            ar = next(line for line in lines if line[0] == "1100")
            delta = _bounded(ar[2] * rng.uniform(0.05, 0.5) * plan.scale, ar[2] - 1)
            lines = [(a, d - delta if a != "1100" else d, c - delta if a == "1100" else c, t) for a, d, c, t in lines]
            rewrite_entry(w, row.entry_id, lines)
            variant, magnitude = "receipt posting differs from its allocation", delta
        mark_commit_dirty(w, rng, [row.entry_id])
        log.append(record(plan, variant, entries=[row.entry_id], documents=[row.key_number], magnitude=magnitude))
    return w, log
