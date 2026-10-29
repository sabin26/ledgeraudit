"""The 39 baseline checks of extraction/verify.py, ported to the typed tables, plus the natural screening
facts of DATASET.md (known artefacts item 3).

Passing all 39 on the raw export is the evidence that the negative class is clean. The screening facts are
findings about the simulated business, never labels.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
import pandas as pd

from ledgeraudit.layer2 import chain
from ledgeraudit.money import apply_rate

Tables = dict[str, pd.DataFrame]


@dataclass(frozen=True)
class CheckResult:
    check_id: str
    group: str
    name: str
    passed: bool
    detail: str = ""


def _ledger(t: Tables) -> pd.DataFrame:
    return t["journal_lines"].merge(
        t["journal_entries"][["entry_id", "business_date_ad", "branch_code", "document_kind"]], on="entry_id"
    )


def ledger_checks(t: Tables) -> list[CheckResult]:
    entries, lines = t["journal_entries"], t["journal_lines"]
    sums = lines.groupby("entry_id")[["debit", "credit"]].sum()
    unbalanced = int((sums["debit"] != sums["credit"]).sum())
    merged = entries.set_index("entry_id").join(sums)
    counts = lines.groupby("entry_id").size().reindex(merged.index)
    one_sided = ((lines["debit"] > 0) ^ (lines["credit"] > 0)).all()
    accounts = set(t["accounts"]["account_code"])
    full = _ledger(t)
    full["month_start"] = full["business_date_ad"].dt.to_period("M").dt.to_timestamp()
    mine = full.groupby(["month_start", "account_code", "branch_code"])[["debit", "credit"]].sum()
    theirs = (
        t["trial_balance_monthly"]
        .groupby(["month_start", "account_code", "branch_code"])[["debit", "credit"]]
        .sum()
    )
    diff = mine.merge(
        theirs, left_index=True, right_index=True, how="outer", suffixes=("_journal", "_rollup")
    ).fillna(0)
    bad = diff[
        (diff["debit_journal"] != diff["debit_rollup"]) | (diff["credit_journal"] != diff["credit_rollup"])
    ]
    return [
        CheckResult(
            "B01",
            "ledger",
            "every entry balances (debits = credits)",
            unbalanced == 0,
            f"{len(sums)} entries, {unbalanced} unbalanced",
        ),
        CheckResult(
            "B02",
            "ledger",
            "line sums equal entry totals",
            bool(
                (merged["debit_total"] == merged["debit"]).all()
                and (merged["credit_total"] == merged["credit"]).all()
            ),
        ),
        CheckResult("B03", "ledger", "line counts match", bool((merged["line_count"] == counts).all())),
        CheckResult("B04", "ledger", "each line is one-sided", bool(one_sided)),
        CheckResult(
            "B05",
            "ledger",
            "every line uses a chart account",
            bool(lines["account_code"].isin(accounts).all()),
        ),
        CheckResult(
            "B06",
            "ledger",
            "system monthly trial balance equals the journal (AD months)",
            bad.empty,
            f"{len(diff)} cells, {len(bad)} differ",
        ),
    ]


def invoice_series(numbers: pd.Series) -> pd.DataFrame:
    parts = numbers.str.extract(r"^(.*?)(\d+)$")
    return pd.DataFrame({"series": parts[0], "seq": parts[1].astype("int64")}, index=numbers.index)


def numbering_gaps(numbers: pd.Series) -> int:
    parts = invoice_series(numbers)
    gaps = 0
    for _, group in parts.groupby("series"):
        seqs = group["seq"]
        gaps += int(seqs.max() - seqs.min() + 1 - seqs.nunique())
    return gaps


def sales_checks(t: Tables, vat_rate_bp: int) -> list[CheckResult]:
    inv, lines = t["sales_invoices"], t["sales_invoice_lines"]
    vat_gap = (inv["vat"] - apply_rate(inv["taxable_sales_vat"], vat_rate_bp)).abs()
    total_gap = inv["total_amount"] - (inv["taxable_sales_vat"] + inv["vat"] + inv["tax_exempted_sales"])
    series = invoice_series(inv["invoice_number"])
    gaps = numbering_gaps(inv["invoice_number"])
    full = _ledger(t)
    vat_lines = full[full["account_code"] == "2100"]
    expected_vat = int(inv["vat"].sum() - t["credit_notes"]["vat"].sum())
    ledger_vat = int(vat_lines["credit"].sum() - vat_lines["debit"].sum())
    line_sums = lines.groupby("invoice_number")[["taxable", "vat", "total", "discount"]].sum()
    head = inv.set_index("invoice_number")
    line_sums = line_sums.reindex(head.index)
    sums_ok = (
        (line_sums["taxable"] == head["taxable_sales_vat"] + head["tax_exempted_sales"]).all()
        and (line_sums["vat"] == head["vat"]).all()
        and (line_sums["total"] == head["total_amount"]).all()
        and (line_sums["discount"] == head["discount"]).all()
    )
    exempt = lines[lines["tax_category_code"] == "EXEMPT"]
    vat13 = lines[lines["tax_category_code"] == "VAT13"]
    inv_entries = inv.merge(t["journal_entries"][["entry_id", "business_date_ad"]], on="entry_id")
    calendar_days = set(t["calendar"]["ad_date"])
    return [
        CheckResult(
            "B07",
            "sales and VAT",
            "invoice VAT = 13% of taxable (±1 paisa)",
            bool((vat_gap <= 1).all()),
            f"max gap {int(vat_gap.max())} paisa",
        ),
        CheckResult(
            "B08",
            "sales and VAT",
            "invoice total = taxable + VAT + exempt",
            bool((total_gap == 0).all()),
            f"{int((total_gap != 0).sum())} differ",
        ),
        CheckResult(
            "B09",
            "sales and VAT",
            "invoice numbers are gapless per series",
            gaps == 0,
            f"{series['series'].nunique()} series, {gaps} gaps",
        ),
        CheckResult(
            "B10",
            "sales and VAT",
            "VAT payable account = invoice VAT − credit-note VAT",
            ledger_vat == expected_vat,
        ),
        CheckResult(
            "B13",
            "sales and VAT",
            "invoice lines sum to the header (taxable, VAT, total, discount)",
            bool(sums_ok),
        ),
        CheckResult(
            "B14",
            "sales and VAT",
            "line taxable = gross − discount",
            bool((lines["taxable"] == lines["gross"] - lines["discount"]).all()),
        ),
        CheckResult(
            "B15",
            "sales and VAT",
            "EXEMPT lines carry no VAT; VAT13 lines carry VAT",
            bool((exempt["vat"] == 0).all() and (vat13["vat"] > 0).all()),
        ),
        CheckResult(
            "B16",
            "sales and VAT",
            "invoice entries are dated on the invoice legal date",
            bool((inv_entries["business_date_ad"] == inv_entries["legal_date_ad"]).all()),
        ),
        CheckResult(
            "B17",
            "sales and VAT",
            "every business date is in the FY 2083/84 calendar",
            bool(t["journal_entries"]["business_date_ad"].isin(calendar_days).all()),
        ),
    ]


def tds_checks(t: Tables, rent_rate_bp: int) -> list[CheckResult]:
    pay, alloc = t["supplier_payments"], t["supplier_payment_allocations"]
    rent_ids = pay.loc[pay["withholding_rule"] == "RESIDENT_RENT", "payment_id"]
    rent = alloc[alloc["payment_id"].isin(rent_ids)]
    by_payment = alloc.groupby("payment_id")["withholding"].sum()
    return [
        CheckResult(
            "B11",
            "TDS",
            "rent TDS = 10% of the withholding base",
            bool((rent["withholding"] * 10000 == rent["withholding_base"] * rent_rate_bp).all()),
            f"{len(rent)} rent allocations",
        ),
        CheckResult(
            "B12",
            "TDS",
            "payment TDS = sum of its allocations' TDS",
            bool(
                (
                    pay.set_index("payment_id")["withholding"] == by_payment.reindex(pay["payment_id"]).values
                ).all()
            ),
        ),
    ]


def money_in_checks(t: Tables) -> list[CheckResult]:
    inv, alloc, recv, cn = (
        t["sales_invoices"],
        t["payment_allocations"],
        t["receivable_balances"],
        t["credit_notes"],
    )
    paid = alloc.groupby("invoice_number")["amount"].sum()
    counter = inv[inv["payment_method"] != "CREDIT"].set_index("invoice_number")
    cn_by_invoice = cn.groupby("source_invoice_number")["total_amount"].sum()
    expected_settled = (
        paid.reindex(recv["invoice_number"]).fillna(0).to_numpy()
        + cn_by_invoice.reindex(recv["invoice_number"]).fillna(0).to_numpy()
    )
    full = _ledger(t)
    ar = full[full["account_code"] == "1100"]
    open_receivable = int((recv["total"] - recv["settled"]).sum())
    return [
        CheckResult(
            "B18",
            "money in",
            "counter sales are paid in full",
            bool((paid.reindex(counter.index).fillna(0) == counter["total_amount"]).all()),
        ),
        CheckResult(
            "B19",
            "money in",
            "receivable settled = payments + credit notes on the invoice",
            bool((recv["settled"].to_numpy() == expected_settled).all()),
        ),
        CheckResult(
            "B20",
            "money in",
            "AR control account (1100) = open receivables in the subledger",
            int(ar["debit"].sum() - ar["credit"].sum()) == open_receivable,
            f"NPR {open_receivable / 100:,.2f}",
        ),
        CheckResult(
            "B21",
            "money in",
            "receivable open_state matches the balance",
            bool(((recv["total"] > recv["settled"]) == recv["open_state"]).all()),
        ),
    ]


def stock_checks(t: Tables) -> list[CheckResult]:
    mov, inv_lines = t["inventory_movements"], t["sales_invoice_lines"]
    full = _ledger(t)
    inventory = full[full["account_code"] == "1200"]
    issues = mov[mov["movement_kind"] == "ISSUE"]
    cogs = full[full["account_code"] == "5000"]
    issue_cost = int(-issues["value_delta"].sum())
    returned_cost = int(mov.loc[mov["movement_kind"] == "RETURN", "value_delta"].sum())
    transfers = mov[mov["movement_kind"].str.startswith("TRANSFER")]
    running = (
        mov.sort_values(["created_at_utc", "movement_id"], kind="stable")
        .groupby(["warehouse_code", "item_code"])["quantity"]
        .cumsum()
    )
    negative = int((running < -1e-9).sum())
    return [
        CheckResult(
            "B22",
            "stock",
            "inventory ledger (1200) = sum of stock movement values",
            int(inventory["debit"].sum() - inventory["credit"].sum()) == int(mov["value_delta"].sum()),
        ),
        CheckResult(
            "B23",
            "stock",
            "one stock issue per invoice line",
            len(issues) == len(inv_lines)
            and not issues.duplicated(["invoice_number", "invoice_line_no"]).any(),
        ),
        CheckResult(
            "B24",
            "stock",
            "COGS (5000) = cost of issues − cost of returns",
            int(cogs["debit"].sum() - cogs["credit"].sum()) == issue_cost - returned_cost,
        ),
        CheckResult(
            "B25",
            "stock",
            "inter-branch transfers net to zero value",
            int(transfers["value_delta"].sum()) == 0,
        ),
        CheckResult(
            "B26", "stock", "stock never goes negative", negative == 0, f"{negative} negative positions"
        ),
    ]


def purchase_checks(t: Tables) -> list[CheckResult]:
    pol, grl, pbl = t["purchase_order_lines"], t["goods_receipt_lines"], t["purchase_bill_lines"]
    m_bill = pbl.merge(grl, on="goods_receipt_line_id", suffixes=("_bill", "_gr"))
    m_po = grl.merge(pol, on="purchase_order_line_id", suffixes=("_gr", "_po"))
    return [
        CheckResult(
            "B27",
            "purchases",
            "every bill line matches a goods-receipt line",
            bool(pbl["goods_receipt_line_id"].isin(grl["goods_receipt_line_id"]).all()),
        ),
        CheckResult(
            "B28",
            "purchases",
            "every goods-receipt line belongs to a PO line",
            bool(grl["purchase_order_line_id"].isin(pol["purchase_order_line_id"]).all()),
        ),
        CheckResult(
            "B29",
            "purchases",
            "billed quantity = received quantity",
            bool((m_bill["quantity_bill"] == m_bill["quantity_gr"]).all()),
        ),
        CheckResult(
            "B30",
            "purchases",
            "received quantity ≤ ordered quantity",
            bool((m_po["quantity_gr"] <= m_po["quantity_po"] + 1e-9).all()),
        ),
    ]


def returns_checks(t: Tables) -> list[CheckResult]:
    cn, inv, inv_lines = t["credit_notes"], t["sales_invoices"], t["sales_invoice_lines"]
    cnl = t["credit_note_lines"].merge(
        cn[["credit_note_number", "source_invoice_number"]], on="credit_note_number"
    )
    cnl = cnl.merge(
        inv_lines[["invoice_number", "line_no", "quantity"]],
        left_on=["source_invoice_number", "source_invoice_line_no"],
        right_on=["invoice_number", "line_no"],
        suffixes=("_ret", "_inv"),
    )
    dates = cn.merge(
        inv[["invoice_number", "legal_date_ad"]],
        left_on="source_invoice_number",
        right_on="invoice_number",
        suffixes=("", "_inv"),
    )
    return [
        CheckResult(
            "B31",
            "returns",
            "returned quantity ≤ invoiced quantity",
            bool((cnl["quantity_ret"] <= cnl["quantity_inv"]).all()),
        ),
        CheckResult(
            "B32",
            "returns",
            "credit notes are dated on or after their invoice",
            bool((dates["legal_date_ad"] >= dates["legal_date_ad_inv"]).all()),
        ),
    ]


def pseudonym_checks(t: Tables) -> list[CheckResult]:
    parties = t["parties"]
    indexed = parties.set_index("party_code")
    bills, inv = t["purchase_bills"], t["sales_invoices"]
    token_ok = (
        bills["supplier_pan_token"] == indexed.loc[bills["supplier_party_code"], "pan_token"].values
    ).all()
    token_ok &= (inv["buyer_pan_token"] == indexed.loc[inv["buyer_party_code"], "pan_token"].values).all()
    return [
        CheckResult(
            "B33",
            "pseudonymisation",
            "party codes are unique and present",
            bool(parties["party_code"].ne("").all() and parties["party_code"].is_unique),
        ),
        CheckResult("B34", "pseudonymisation", "PAN tokens agree across files", bool(token_ok)),
        CheckResult(
            "B35",
            "pseudonymisation",
            "PAN tokens are unique per party",
            bool(parties.loc[parties["pan_token"] != "", "pan_token"].is_unique),
        ),
    ]


def audit_checks(t: Tables) -> list[CheckResult]:
    audit = t["audit_events"]
    recomputed = chain.recompute(audit)
    broken_hash = int((recomputed != audit["event_hash"].to_numpy()).sum())
    previous = np.concatenate([[chain.ZERO_HASH], audit["event_hash"].to_numpy()[:-1]])
    broken_link = int((audit["prior_chain_hash"].to_numpy() != previous).sum())
    seq = audit["tenant_sequence"]
    committed = set(audit.loc[audit["action_name"] == "journal.commit", "resource_id"])
    missing = len(set(t["journal_entries"]["entry_id"]) - committed)
    return [
        CheckResult(
            "B36",
            "audit trail",
            "audit event hashes recompute",
            broken_hash == 0,
            f"{len(audit)} events, {broken_hash} mismatches",
        ),
        CheckResult(
            "B37",
            "audit trail",
            "audit chain links are unbroken",
            broken_link == 0,
            f"{broken_link} broken links",
        ),
        CheckResult(
            "B38",
            "audit trail",
            "audit sequence is contiguous from 1",
            bool((seq.diff().dropna() == 1).all() and seq.iloc[0] == 1),
        ),
        CheckResult(
            "B39",
            "audit trail",
            "every journal entry has a journal.commit audit event",
            missing == 0,
            f"{missing} without",
        ),
    ]


def run_checks(t: Tables, vat_rate_bp: int = 1300, rent_rate_bp: int = 1000) -> pd.DataFrame:
    groups: list[Callable[[], list[CheckResult]]] = [
        lambda: ledger_checks(t),
        lambda: sales_checks(t, vat_rate_bp),
        lambda: tds_checks(t, rent_rate_bp),
        lambda: money_in_checks(t),
        lambda: stock_checks(t),
        lambda: purchase_checks(t),
        lambda: returns_checks(t),
        lambda: pseudonym_checks(t),
        lambda: audit_checks(t),
    ]
    results = [r for group in groups for r in group()]
    frame = pd.DataFrame([r.__dict__ for r in results]).sort_values("check_id", kind="stable")
    return frame.reset_index(drop=True)


def info_facts(t: Tables) -> pd.DataFrame:
    """The INFO lines of verify.py."""
    prices = t["item_prices"]
    listed = set(zip(prices["item_code"], prices["unit_price"], strict=True))
    lines = t["sales_invoice_lines"]
    at_list = sum((i, p) in listed for i, p in zip(lines["item_code"], lines["unit_price"], strict=True))
    regressions = int((t["audit_events"]["entered_at"].diff().dt.total_seconds() < 0).sum())
    return pd.DataFrame(
        [
            {"fact": "invoice lines priced at a list price", "value": f"{at_list}/{len(lines)}"},
            {"fact": "audit events entered earlier than their predecessor", "value": str(regressions)},
        ]
    )


def credit_exposure(t: Tables) -> pd.DataFrame:
    """Per credit sale to a named customer: the customer's exposure after the sale (open credit invoices −
    payments − credit notes, in time order) against the credit limit (DATASET.md item 3).

    A sale is placed at its creation time, when the system reserves credit (`sales.order.reserve-credit`);
    this reproduces DATASET.md's 1,380 of 5,286. The walk-in customer has no credit account and is reported
    separately (INV-2).
    """
    inv = t["sales_invoices"]
    credit = inv[(inv["payment_method"] == "CREDIT") & ~inv["walk_in"]][
        ["invoice_number", "buyer_party_code", "created_at_utc", "total_amount", "entry_id"]
    ]
    events = [
        credit.rename(
            columns={"buyer_party_code": "party", "created_at_utc": "at", "total_amount": "delta"}
        ).assign(kind="sale")[["party", "at", "delta", "kind", "invoice_number", "entry_id"]]
    ]
    alloc = t["payment_allocations"].merge(
        credit[["invoice_number", "buyer_party_code"]], on="invoice_number"
    )
    events.append(
        alloc.assign(
            party=alloc["buyer_party_code"],
            at=alloc["created_at_utc"],
            delta=-alloc["amount"],
            kind="payment",
            entry_id="",
        )[["party", "at", "delta", "kind", "invoice_number", "entry_id"]]
    )
    cn = t["credit_notes"].merge(
        credit[["invoice_number", "buyer_party_code"]],
        left_on="source_invoice_number",
        right_on="invoice_number",
    )
    events.append(
        cn.assign(
            party=cn["buyer_party_code"],
            at=cn["issued_at_utc"],
            delta=-cn["total_amount"],
            kind="credit_note",
            entry_id="",
        )[["party", "at", "delta", "kind", "invoice_number", "entry_id"]]
    )
    stream = pd.concat(events, ignore_index=True)
    order = {"payment": 0, "credit_note": 1, "sale": 2}
    stream["order"] = stream["kind"].map(order)
    stream = stream.sort_values(["party", "at", "order", "invoice_number"], kind="stable")
    stream["exposure"] = stream.groupby("party")["delta"].cumsum()
    sales = stream[stream["kind"] == "sale"].merge(
        t["parties"][["party_code", "credit_limit"]], left_on="party", right_on="party_code"
    )
    sales["over_limit"] = sales["exposure"] > sales["credit_limit"]
    sales["utilisation"] = np.where(
        sales["credit_limit"] > 0, sales["exposure"] / sales["credit_limit"].clip(lower=1), np.inf
    )
    return sales[
        ["invoice_number", "entry_id", "party", "at", "exposure", "credit_limit", "over_limit", "utilisation"]
    ]


def screening_facts(t: Tables, contract_threshold_paisa: int = 5_000_000) -> pd.DataFrame:
    """Natural screening findings in the raw export (DATASET.md item 3). Findings, never labels."""
    inv = t["sales_invoices"]
    walk_in_credit = inv[(inv["payment_method"] == "CREDIT") & inv["walk_in"]]["invoice_number"].tolist()
    prices = t["item_prices"]
    listed = set(zip(prices["item_code"], prices["unit_price"], strict=True))
    lines = t["sales_invoice_lines"]
    off_list = sum((i, p) not in listed for i, p in zip(lines["item_code"], lines["unit_price"], strict=True))
    po = t["purchase_orders"]
    sp = t["supplier_payments"]
    goods = sp[sp["withholding_rule"] == "EXEMPT_PAYMENT"]
    no_tds = goods[goods["withholding"] == 0]
    bills = t["purchase_bills"]
    no_pan = bills[(bills["supplier_pan_token"] == "") & (bills["tax"] > 0)]
    exposure = credit_exposure(t)
    over = exposure[exposure["over_limit"]]
    finite = over.loc[np.isfinite(over["utilisation"]), "utilisation"]
    rows = [
        ("credit sale to the walk-in customer", ", ".join(walk_in_credit), len(walk_in_credit)),
        ("invoice lines not at a list price", f"{off_list} of {len(lines)}", off_list),
        (
            "purchase orders approved by their creator",
            f"{int(po['approved_by_creator'].sum())} of {len(po)}",
            int(po["approved_by_creator"].sum()),
        ),
        ("goods payments without TDS", f"{len(no_tds)} of {len(goods)}", len(no_tds)),
        (
            "goods payments without TDS above Rs 50,000 on their own",
            str(int((no_tds["amount"] > contract_threshold_paisa).sum())),
            int((no_tds["amount"] > contract_threshold_paisa).sum()),
        ),
        (
            "bills claiming input VAT with no supplier PAN",
            f"{len(no_pan)} bills, NPR {no_pan['tax'].sum() / 100:,.2f} input VAT, "
            f"suppliers {sorted(no_pan['supplier_party_code'].unique())}",
            len(no_pan),
        ),
        (
            "credit sales to named customers taking exposure above the credit limit",
            f"{len(over)} of {len(exposure)}; max {finite.max():.1f}x the limit",
            len(over),
        ),
    ]
    return pd.DataFrame(rows, columns=["finding", "detail", "count"])
