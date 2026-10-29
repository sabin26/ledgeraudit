"""Positive and negative cases for every Layer 1 rule on the hand-built mini-ledger."""

import pandas as pd
import pytest

from ledgeraudit.layer1.base import LedgerView
from ledgeraudit.layer1.engine import RULES, run_layer1
from ledgeraudit.registry import load_registry

Tables = dict[str, pd.DataFrame]
REGISTRY = load_registry()
# Rules that fire on the clean fixture by design (natural, interpretive findings).
NATURAL = {"L1-VAT-08", "L1-TDS-03"}


def fire(tables: Tables, rule_id: str) -> pd.DataFrame:
    return RULES[rule_id](LedgerView(tables), REGISTRY[rule_id]).rows


def credit_invoice(t: Tables) -> pd.Series:
    inv = t["sales_invoices"]
    return inv[inv["payment_method"] == "CREDIT"].iloc[0]


def cash_invoice(t: Tables) -> pd.Series:
    inv = t["sales_invoices"]
    return inv[inv["payment_method"] == "CASH"].iloc[0]


def set_cell(t: Tables, table: str, mask: pd.Series, column: str, value: object) -> None:
    frame = t[table].copy()
    frame.loc[mask, column] = value
    t[table] = frame


def test_clean_fixture_raises_only_natural_findings(ledger: Tables) -> None:
    result = run_layer1(ledger, REGISTRY)
    assert set(result.findings["rule_id"]) <= NATURAL
    assert set(result.coverage["rule_id"]) == set(RULES)


def test_de01_unbalanced_entry(ledger: Tables) -> None:
    lines = ledger["journal_lines"]
    target = lines.index[(lines["debit"] > 0)][0]
    set_cell(ledger, "journal_lines", lines.index == target, "debit", lines.loc[target, "debit"] + 100)
    rows = fire(ledger, "L1-DE-01")
    assert rows["entry_id"].tolist() == [lines.loc[target, "entry_id"]]


def test_de02_two_sided_line_and_single_line_entry(ledger: Tables) -> None:
    lines = ledger["journal_lines"]
    set_cell(ledger, "journal_lines", lines.index == 0, "credit", 5)
    assert lines.loc[0, "entry_id"] in set(fire(ledger, "L1-DE-02")["entry_id"])
    entry = lines.loc[lines["entry_id"] != lines.loc[0, "entry_id"], "entry_id"].iloc[0]
    ledger["journal_lines"] = ledger["journal_lines"][
        ~((ledger["journal_lines"]["entry_id"] == entry) & (ledger["journal_lines"]["line_no"] > 1))
    ]
    assert entry in set(fire(ledger, "L1-DE-02")["entry_id"])


def test_ch01_unknown_and_closed_accounts(ledger: Tables) -> None:
    lines = ledger["journal_lines"]
    set_cell(ledger, "journal_lines", lines.index == 3, "account_code", "9999")
    assert fire(ledger, "L1-CH-01")["entry_id"].tolist() == [lines.loc[3, "entry_id"]]
    set_cell(ledger, "accounts", ledger["accounts"]["account_code"] == "6200", "posting_allowed", False)
    assert len(fire(ledger, "L1-CH-01")) > 1


def test_tb01_rollup_mismatch(ledger: Tables) -> None:
    tb = ledger["trial_balance_monthly"]
    set_cell(ledger, "trial_balance_monthly", tb.index == 0, "debit", tb.loc[0, "debit"] + 1)
    rows = fire(ledger, "L1-TB-01")
    assert len(rows) == 1 and rows["entry_id"].iloc[0] == ""


def test_vat01_wrong_rate(ledger: Tables) -> None:
    inv = credit_invoice(ledger)
    lines = ledger["sales_invoice_lines"]
    line = (lines["invoice_number"] == inv["invoice_number"]) & (lines["tax_category_code"] == "VAT13")
    first = lines.index[line][0]
    set_cell(ledger, "sales_invoice_lines", lines.index == first, "vat", lines.loc[first, "vat"] + 50)
    rows = fire(ledger, "L1-VAT-01")
    assert set(rows["entry_id"]) == {inv["entry_id"]}
    assert (rows["entity_type"] == "invoice_line").any()


def test_vat02_header_total(ledger: Tables) -> None:
    inv = cash_invoice(ledger)
    mask = ledger["sales_invoices"]["invoice_number"] == inv["invoice_number"]
    set_cell(ledger, "sales_invoices", mask, "total_amount", inv["total_amount"] + 1)
    assert set(fire(ledger, "L1-VAT-02")["entry_id"]) == {inv["entry_id"]}


def test_vat03_vat_on_exempt_line(ledger: Tables) -> None:
    lines = ledger["sales_invoice_lines"]
    exempt = lines.index[lines["tax_category_code"] == "EXEMPT"]
    if len(exempt) == 0:
        pytest.skip("fixture seed has no exempt line")
    set_cell(ledger, "sales_invoice_lines", lines.index == exempt[0], "vat", 100)
    rows = fire(ledger, "L1-VAT-03")
    assert rows["document_ref"].tolist() == [lines.loc[exempt[0], "invoice_number"]]


def test_vat04_ledger_register_mismatch(ledger: Tables) -> None:
    inv = credit_invoice(ledger)
    lines = ledger["journal_lines"]
    vat_line = (lines["entry_id"] == inv["entry_id"]) & (lines["account_code"] == "2100")
    rev_line = (lines["entry_id"] == inv["entry_id"]) & (lines["account_code"] == "4000")
    set_cell(ledger, "journal_lines", vat_line, "credit", lines.loc[vat_line, "credit"] - 100)
    set_cell(ledger, "journal_lines", rev_line, "credit", lines.loc[rev_line, "credit"] + 100)
    rows = fire(ledger, "L1-VAT-04")
    assert inv["entry_id"] in set(rows["entry_id"])
    assert (rows["entity_type"] == "vat_period").any()


def test_vat05_input_vat_without_pan(ledger: Tables) -> None:
    bills = ledger["purchase_bills"]
    taxed = bills.index[bills["tax"] > 0][0]
    set_cell(ledger, "purchase_bills", bills.index == taxed, "supplier_pan_token", "")
    assert fire(ledger, "L1-VAT-05")["entry_id"].tolist() == [bills.loc[taxed, "entry_id"]]


def test_vat06_buyer_pan_removed(ledger: Tables) -> None:
    inv = ledger["sales_invoices"]
    registered = inv.index[inv["buyer_vat_registration"] == "VAT_REGISTERED"][0]
    set_cell(ledger, "sales_invoices", inv.index == registered, "buyer_pan_token", "")
    assert fire(ledger, "L1-VAT-06")["entry_id"].tolist() == [inv.loc[registered, "entry_id"]]


def test_vat07_abbreviated_invoice_over_limit(ledger: Tables) -> None:
    assert fire(ledger, "L1-VAT-07").empty
    inv = ledger["sales_invoices"]
    big = inv.index[inv["taxable_sales_vat"] > 1_000_000]
    if len(big) == 0:
        set_cell(ledger, "sales_invoices", inv.index == 0, "taxable_sales_vat", 2_000_000)
        big = pd.Index([0])
    set_cell(
        ledger,
        "sales_invoices",
        ledger["sales_invoices"].index == big[0],
        "document_kind",
        "ABBREVIATED_TAX_INVOICE",
    )
    assert len(fire(ledger, "L1-VAT-07")) == 1


def test_vat08_electricity_rate_is_interpretive(ledger: Tables) -> None:
    rows = fire(ledger, "L1-VAT-08")
    assert len(rows) == 4
    ex = ledger["purchase_expenses"]
    power = ex["expense_account_code"] == "6200"
    set_cell(ledger, "purchase_expenses", power, "tax", (ex.loc[power, "subtotal"] * 500 + 5000) // 10000)
    assert fire(ledger, "L1-VAT-08").empty


def test_num01_gap_and_duplicate(ledger: Tables) -> None:
    inv = ledger["sales_invoices"]
    set_cell(ledger, "sales_invoices", inv["invoice_number"] == "INV-2", "invoice_number", "INV-9")
    rows = fire(ledger, "L1-NUM-01")
    assert "INV-9" in set(rows["document_ref"])
    inv = ledger["sales_invoices"]
    set_cell(ledger, "sales_invoices", inv["invoice_number"] == "INV-9", "invoice_number", "INV-1")
    rows = fire(ledger, "L1-NUM-01")
    assert (rows["observed"] == "number used more than once").sum() == 2


def test_cn01_early_and_excess_returns(ledger: Tables) -> None:
    cn = ledger["credit_notes"].iloc[0]
    set_cell(
        ledger, "credit_notes", ledger["credit_notes"].index == 0, "legal_date_ad", pd.Timestamp("2026-07-17")
    )
    assert cn["entry_id"] in set(fire(ledger, "L1-CN-01")["entry_id"])
    set_cell(ledger, "credit_note_lines", ledger["credit_note_lines"].index == 0, "quantity", 1000.0)
    rows = fire(ledger, "L1-CN-01")
    assert rows["observed"].str.startswith("returned").any()
    set_cell(ledger, "credit_notes", ledger["credit_notes"].index == 0, "source_invoice_number", "INV-404")
    assert fire(ledger, "L1-CN-01")["observed"].str.contains("not found").any()


def test_prc01_off_list_price(ledger: Tables) -> None:
    lines = ledger["sales_invoice_lines"]
    set_cell(ledger, "sales_invoice_lines", lines.index == 0, "unit_price", lines.loc[0, "unit_price"] * 2)
    rows = fire(ledger, "L1-PRC-01")
    assert rows["document_ref"].tolist() == [lines.loc[0, "invoice_number"]]


def test_pay01_counter_sale_underpaid(ledger: Tables) -> None:
    inv = cash_invoice(ledger)
    alloc = ledger["payment_allocations"]
    mask = alloc["invoice_number"] == inv["invoice_number"]
    set_cell(ledger, "payment_allocations", mask, "amount", alloc.loc[mask, "amount"] - 100)
    assert fire(ledger, "L1-PAY-01")["entry_id"].tolist() == [inv["entry_id"]]


def test_ar01_subledger_and_control_breaks(ledger: Tables) -> None:
    inv = credit_invoice(ledger)
    recv = ledger["receivable_balances"]
    mask = recv["invoice_number"] == inv["invoice_number"]
    set_cell(ledger, "receivable_balances", mask, "settled", recv.loc[mask, "settled"] + 100)
    assert inv["entry_id"] in set(fire(ledger, "L1-AR-01")["entry_id"])


def test_ar01_receipt_posting_break(ledger: Tables) -> None:
    receipt = ledger["customer_receipts"].iloc[0]
    lines = ledger["journal_lines"]
    ar = (lines["entry_id"] == receipt["entry_id"]) & (lines["account_code"] == "1100")
    cash = (lines["entry_id"] == receipt["entry_id"]) & (lines["account_code"] != "1100")
    set_cell(ledger, "journal_lines", ar, "credit", lines.loc[ar, "credit"] - 100)
    set_cell(ledger, "journal_lines", cash, "debit", lines.loc[cash, "debit"] - 100)
    assert receipt["entry_id"] in set(fire(ledger, "L1-AR-01")["entry_id"])


def test_cl01_credit_limit_and_walk_in(ledger: Tables) -> None:
    inv = credit_invoice(ledger)
    parties = ledger["parties"]
    set_cell(ledger, "parties", parties["party_code"] == inv["buyer_party_code"], "credit_limit", 1)
    assert inv["entry_id"] in set(fire(ledger, "L1-CL-01")["entry_id"])


def test_acc01_entry_off_invoice_date_and_early_due_date(ledger: Tables) -> None:
    inv = credit_invoice(ledger)
    je = ledger["journal_entries"]
    set_cell(
        ledger,
        "journal_entries",
        je["entry_id"] == inv["entry_id"],
        "business_date_ad",
        inv["legal_date_ad"] + pd.Timedelta(days=3),
    )
    assert fire(ledger, "L1-ACC-01")["entry_id"].tolist() == [inv["entry_id"]]
    set_cell(
        ledger, "journal_entries", je["entry_id"] == inv["entry_id"], "business_date_ad", inv["legal_date_ad"]
    )
    mask = ledger["sales_invoices"]["invoice_number"] == inv["invoice_number"]
    set_cell(ledger, "sales_invoices", mask, "payment_due_on", inv["legal_date_ad"] - pd.Timedelta(days=1))
    assert fire(ledger, "L1-ACC-01")["observed"].str.startswith("due").any()


def test_stk01_movement_value_and_missing_issue(ledger: Tables) -> None:
    mov = ledger["inventory_movements"]
    issue = mov.index[mov["movement_kind"] == "ISSUE"][0]
    set_cell(
        ledger, "inventory_movements", mov.index == issue, "value_delta", mov.loc[issue, "value_delta"] - 10
    )
    assert mov.loc[issue, "entry_id"] in set(fire(ledger, "L1-STK-01")["entry_id"])


def test_stk01_missing_issue(ledger: Tables) -> None:
    mov = ledger["inventory_movements"]
    issue = mov.index[mov["movement_kind"] == "ISSUE"][0]
    ledger["inventory_movements"] = mov.drop(index=issue)
    assert mov.loc[issue, "entry_id"] in set(fire(ledger, "L1-STK-01")["entry_id"])


def test_stk02_negative_stock(ledger: Tables) -> None:
    mov = ledger["inventory_movements"]
    issue = mov.index[mov["movement_kind"] == "ISSUE"][0]
    set_cell(ledger, "inventory_movements", mov.index == issue, "quantity", -10_000.0)
    rows = fire(ledger, "L1-STK-02")
    assert rows["entry_id"].tolist() == [mov.loc[issue, "entry_id"]]


def test_pur01_billed_more_than_received(ledger: Tables) -> None:
    lines = ledger["purchase_bill_lines"]
    set_cell(ledger, "purchase_bill_lines", lines.index == 0, "quantity", lines.loc[0, "quantity"] + 5)
    bill = ledger["purchase_bills"].set_index("bill_id").loc[lines.loc[0, "bill_id"]]
    assert set(fire(ledger, "L1-PUR-01")["entry_id"]) == {bill["entry_id"]}


def test_pur01_bill_without_goods_receipt(ledger: Tables) -> None:
    lines = ledger["purchase_bill_lines"]
    set_cell(ledger, "purchase_bill_lines", lines.index == 1, "goods_receipt_line_id", "missing")
    assert fire(ledger, "L1-PUR-01")["observed"].str.startswith("no goods-receipt line").any()


def test_tds01_wrong_rate_and_version(ledger: Tables) -> None:
    alloc = ledger["supplier_payment_allocations"]
    rent = alloc.index[alloc["withholding"] > 0][0]
    set_cell(
        ledger,
        "supplier_payment_allocations",
        alloc.index == rent,
        "withholding",
        alloc.loc[rent, "withholding"] // 2,
    )
    rows = fire(ledger, "L1-TDS-01")
    assert len(rows) == 1 and rows["rule_version"].iloc[0] == 2


def test_tds01_historic_version_applies_to_old_dates(ledger: Tables) -> None:
    pay = ledger["supplier_payments"]
    set_cell(
        ledger,
        "supplier_payments",
        pay["withholding_rule"] == "RESIDENT_RENT",
        "payment_date",
        pd.Timestamp("2005-01-01"),
    )
    rows = fire(ledger, "L1-TDS-01")
    assert len(rows) == (pay["withholding_rule"] == "RESIDENT_RENT").sum()
    assert set(rows["rule_version"]) == {1} and set(rows["verification"]) == {"unverified"}
    assert rows["expected"].str.contains("15.0 %").all()
    set_cell(
        ledger,
        "supplier_payments",
        pay["withholding_rule"] == "RESIDENT_RENT",
        "payment_date",
        pd.Timestamp("2001-01-01"),
    )
    outcome = RULES["L1-TDS-01"](LedgerView(ledger), REGISTRY["L1-TDS-01"])
    assert outcome.rows.empty and outcome.not_applicable == (pay["withholding_rule"] == "RESIDENT_RENT").sum()


def test_tds02_payment_and_allocation_disagree(ledger: Tables) -> None:
    pay = ledger["supplier_payments"]
    rent = pay.index[pay["withholding"] > 0][0]
    set_cell(ledger, "supplier_payments", pay.index == rent, "withholding", pay.loc[rent, "withholding"] + 1)
    assert fire(ledger, "L1-TDS-02")["entry_id"].tolist() == [pay.loc[rent, "entry_id"]]


def test_tds03_goods_payment_over_threshold(ledger: Tables) -> None:
    rows = fire(ledger, "L1-TDS-03")
    assert len(rows) == 1
    alloc = ledger["supplier_payment_allocations"]
    goods = alloc["bill_id"] != ""
    set_cell(ledger, "supplier_payment_allocations", goods, "withholding", 1)
    assert fire(ledger, "L1-TDS-03").empty


def test_tds04_deposits_when_records_exist(ledger: Tables) -> None:
    outcome = RULES["L1-TDS-04"](LedgerView(ledger), REGISTRY["L1-TDS-04"])
    assert outcome.evaluated == 0 and "not testable" in outcome.note
    ledger["tds_deposits"] = pd.DataFrame(
        {"bs_period": ["2083-04"], "deposited_on": [pd.Timestamp("2026-10-01")], "amount_paisa": [1]}
    )
    rows = RULES["L1-TDS-04"](LedgerView(ledger), REGISTRY["L1-TDS-04"]).rows
    assert len(rows) >= 1


def test_fa01_depreciation_when_assets_exist(ledger: Tables) -> None:
    assert RULES["L1-FA-01"](LedgerView(ledger), REGISTRY["L1-FA-01"]).evaluated == 0
    ledger["fixed_assets"] = pd.DataFrame(
        {
            "asset_pool": ["B", "C"],
            "opening_wdv_paisa": [1_000_000, 500_000],
            "rate_bp": [2500, 2000],
            "depreciation_paisa": [250_000, 90_000],
        }
    )
    rows = RULES["L1-FA-01"](LedgerView(ledger), REGISTRY["L1-FA-01"]).rows
    assert rows["entity_id"].tolist() == ["C"]


def test_every_rule_has_a_test() -> None:
    names = {n for n in globals() if n.startswith("test_")}
    for rule_id in RULES:
        token = rule_id.split("-", 1)[1].replace("-", "").lower()
        assert any(token in n.replace("_", "") for n in names), rule_id
