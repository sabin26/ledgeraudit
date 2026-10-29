"""Carrier pools: the clean entities of one split that each violation type can be injected into.

Every pool has `key` (the entry id, or the party code for customer pools), `entry_id` and `key_number`
(the document number or id the injector edits)."""

from __future__ import annotations

import pandas as pd

from ledgeraudit import calendar

Tables = dict[str, pd.DataFrame]


def build_pools(t: Tables, entries: set[str]) -> dict[str, pd.DataFrame]:
    je = t["journal_entries"]
    je = je[je["entry_id"].isin(entries)]
    inv = t["sales_invoices"]
    inv = inv[inv["entry_id"].isin(entries)]
    inv = calendar.annotate(inv, "legal_date_ad", t["calendar"])
    il = t["sales_invoice_lines"]
    cats = il.groupby("invoice_number")["tax_category_code"].agg(set)
    base_inv = pd.DataFrame(
        {
            "key": inv["entry_id"],
            "entry_id": inv["entry_id"],
            "key_number": inv["invoice_number"],
            "document_id": inv["invoice_id"],
            "document_kind": "INVOICE",
            "business_date": inv["legal_date_ad"],
            "invoice_date": inv["legal_date_ad"],
            "payment_method": inv["payment_method"],
            "branch_code": inv["branch_code"],
            "amount": inv["total_amount"],
            "days_to_month_end": inv["days_to_month_end"],
            "party": inv["buyer_party_code"],
            "kind": "invoice",
            "has_vat13": inv["invoice_number"].map(lambda n: "VAT13" in cats.get(n, set())),
            "vat": inv["vat"],
            "registered": (inv["buyer_vat_registration"] == "VAT_REGISTERED") & (inv["buyer_pan_token"] != ""),
            "seq": inv["invoice_number"].str.extract(r"(\d+)$")[0].astype("int64"),
        }
    ).reset_index(drop=True)
    paid = set(t["payment_allocations"]["invoice_number"])
    returned = set(t["credit_notes"]["source_invoice_number"])
    base_inv["has_credit_note"] = base_inv["key_number"].isin(returned)
    base_inv["unsettled"] = ~base_inv["key_number"].isin(paid | returned)
    counter = base_inv[base_inv["payment_method"] != "CREDIT"]
    credit = base_inv[(base_inv["payment_method"] == "CREDIT") & ~inv["walk_in"].to_numpy()]
    alloc = t["payment_allocations"]
    receipts = je[je["document_kind"] == "MANUAL_JOURNAL"][
        ["entry_id", "document_id", "business_date_ad", "debit_total", "branch_code"]
    ]
    receipts = receipts.merge(
        alloc[["payment_entry_id", "invoice_number"]],
        left_on="document_id",
        right_on="payment_entry_id",
        how="inner",
    )
    receipts = receipts.merge(
        t["sales_invoices"][["invoice_number", "buyer_party_code"]], on="invoice_number", how="left"
    )
    receipts = pd.DataFrame(
        {
            "key": receipts["entry_id"],
            "entry_id": receipts["entry_id"],
            "key_number": receipts["invoice_number"],
            "document_id": receipts["document_id"],
            "document_kind": "MANUAL_JOURNAL",
            "business_date": receipts["business_date_ad"],
            "amount": receipts["debit_total"],
            "branch_code": receipts["branch_code"],
            "party": receipts["buyer_party_code"],
            "kind": "receipt",
        }
    )
    bills = t["purchase_bills"]
    bills = bills[bills["entry_id"].isin(entries)]
    bill_pool = pd.DataFrame(
        {
            "key": bills["entry_id"],
            "entry_id": bills["entry_id"],
            "key_number": bills["bill_id"],
            "document_id": bills["bill_id"],
            "document_kind": "PURCHASE_BILL",
            "business_date": bills["invoice_date"],
            "amount": bills["subtotal"],
            "tax": bills["tax"],
            "kind": "bill",
            "branch_code": bills["branch_code"],
        }
    )
    cn = t["credit_notes"]
    cn = cn[cn["entry_id"].isin(entries)].merge(
        t["sales_invoices"][["invoice_number", "legal_date_ad"]],
        left_on="source_invoice_number",
        right_on="invoice_number",
        suffixes=("", "_inv"),
    )
    cn_pool = pd.DataFrame(
        {
            "key": cn["entry_id"],
            "entry_id": cn["entry_id"],
            "key_number": cn["credit_note_number"],
            "document_id": cn["credit_note_id"],
            "document_kind": "CREDIT_NOTE",
            "business_date": cn["legal_date_ad"],
            "invoice_date": cn["legal_date_ad_inv"],
            "gap_days": (cn["legal_date_ad"] - cn["legal_date_ad_inv"]).dt.days,
            "amount": cn["total_amount"],
        }
    )
    sp = t["supplier_payments"]
    sp = sp[sp["entry_id"].isin(entries)]
    spa = t["supplier_payment_allocations"]
    n_alloc = spa.groupby("payment_id").size()
    has_bill = set(spa.loc[spa["bill_id"] != "", "payment_id"])
    sp_pool = pd.DataFrame(
        {
            "key": sp["entry_id"],
            "entry_id": sp["entry_id"],
            "key_number": sp["payment_id"],
            "document_id": sp["payment_id"],
            "document_kind": "SUPPLIER_PAYMENT_ALLOCATION",
            "business_date": sp["payment_date"],
            "amount": sp["amount"],
            "rule": sp["withholding_rule"],
            "allocations": sp["payment_id"].map(n_alloc).fillna(0).astype("int64"),
            "goods": sp["payment_id"].isin(has_bill),
            "kind": "payment",
            "branch_code": sp["branch_code"],
        }
    )
    ex = t["purchase_expenses"]
    ex = ex[ex["entry_id"].isin(entries)]
    ex_pool = pd.DataFrame(
        {
            "key": ex["entry_id"],
            "entry_id": ex["entry_id"],
            "key_number": ex["expense_id"],
            "document_id": ex["expense_id"],
            "document_kind": "PURCHASE_EXPENSE",
            "business_date": ex["expense_date"],
            "amount": ex["subtotal"],
            "account": ex["expense_account_code"],
            "branch_code": ex["branch_code"],
            "kind": "expense",
        }
    )
    entries_any = pd.DataFrame(
        {
            "key": je["entry_id"],
            "entry_id": je["entry_id"],
            "key_number": je["document_id"],
            "document_id": je["document_id"],
            "document_kind": je["document_kind"],
            "business_date": je["business_date_ad"],
            "amount": je["debit_total"],
        }
    )
    rent_ho = ex_pool[(ex_pool["account"] == "6100") & (ex_pool["branch_code"] == "HO")].assign(kind="rent_expense_ho")
    goods = sp_pool[(sp_pool["rule"] == "EXEMPT_PAYMENT") & sp_pool["goods"]]
    mid = goods[(goods["allocations"] == 1) & (goods["amount"] >= 8_500_000) & (goods["amount"] < 30_000_000)]
    counter_groups = counter.assign(
        group=counter["branch_code"] + "|" + counter["business_date"].dt.to_period("M").astype("str"),
        group_kind="branch",
    )
    # A discount on a credit invoice already paid or returned would over-settle it; use open invoices only.
    open_credit = credit[credit["unsettled"]]
    credit_groups = open_credit.assign(group=open_credit["party"], group_kind="customer")
    parties = t["parties"]
    named = parties[
        (parties["party_kind"] == "CUSTOMER")
        & (parties["party_code"] != "SYS-CUSTOMER")
        & (parties["credit_limit"] > 0)
    ]
    home = t["sales_invoices"].groupby("buyer_party_code")["branch_code"].agg(lambda s: s.value_counts().index[0])
    customers = pd.DataFrame(
        {
            "key": named["party_code"],
            "entry_id": "",
            "key_number": named["party_code"],
            "branch_code": named["party_code"].map(home).fillna("HO"),
        }
    )
    return {
        "entries_v01": entries_any[entries_any["document_kind"].isin(["INVOICE", "MANUAL_JOURNAL", "PURCHASE_BILL"])],
        "entries_any": entries_any,
        "invoices": base_inv,
        "invoices_numbered": base_inv[base_inv["seq"] > 1],
        # Moving an invoice's date could put it after one of its credit notes.
        "invoices_no_cn": base_inv[~base_inv["has_credit_note"]],
        "counter_invoices": counter,
        "counter_vat13": counter[counter["has_vat13"]],
        "invoices_with_vat": base_inv[base_inv["vat"] > 1],
        "registered_buyers": base_inv[base_inv["registered"]],
        "credit_notes": cn_pool,
        "rent_payments": sp_pool[sp_pool["rule"] == "RESIDENT_RENT"],
        "input_vat": pd.concat(
            [
                ex_pool[ex_pool["account"] == "6100"].assign(kind="rent_expense"),
                bill_pool[bill_pool["tax"] > 0],
            ],
            ignore_index=True,
        ),
        "bills": bill_pool,
        "receivables": pd.concat([credit.assign(kind="credit_invoice"), receipts], ignore_index=True),
        "backdatable": pd.concat([counter, receipts], ignore_index=True),
        "goods_payments": goods,
        "splittable": pd.concat([mid, rent_ho], ignore_index=True),
        "none": entries_any.iloc[0:0],
        "reclassifiable": pd.concat([ex_pool, receipts, counter.assign(kind="counter")], ignore_index=True),
        "discount_groups": pd.concat([credit_groups, counter_groups], ignore_index=True),
        "receipts": receipts,
        "customers": customers,
    }
