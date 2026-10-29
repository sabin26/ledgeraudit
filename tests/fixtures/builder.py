"""A hand-built, internally consistent mini-ledger in the export's exact file format.

The builder mirrors the source system's posting patterns (DATASET.md and the export itself): invoice
entries post settlement / revenue / VAT / inventory relief / COGS; customer receipts are manual journals;
credit notes reverse revenue, VAT, receivable and cost; purchases run PO -> goods receipt -> bill with
GRNI clearing; rent payments withhold 10 % TDS; every document carries its audit events in a valid hash
chain. Rows are emitted as text, as in the CSV files, and typed through `ledgeraudit.io.type_table`, so
tests exercise the same loading path as the real data. All 39 baseline checks pass on a built ledger.
"""

from __future__ import annotations

import datetime as dt
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

from ledgeraudit.io import type_table
from ledgeraudit.layer2 import chain
from ledgeraudit.money import apply_rate_scalar, format_npr
from ledgeraudit.schema import SPECS

_HEADERS: dict[str, str] = {
    "accounts": "account_code,account_name,account_type,account_role,normal_balance,parent_account_code,posting_allowed,state",
    "branches": "branch_code,display_name,is_head_office",
    "warehouses": "warehouse_code,display_name,branch_code,state",
    "calendar": "ad_date,bs_year,bs_month,bs_day,fiscal_year_label,fiscal_year_start,fiscal_year_end",
    "tax_categories": "category_code,display_name,rate_basis_points,state",
    "parties": "party_code,party_kind,vat_registration,pan_token,city,payment_terms_days,credit_limit,state,created_at_utc",
    "items": "item_code,item_kind,display_name,category_code,category_name,brand_name,unit_code,tax_category_code,inventory_tracked,state",
    "item_prices": "price_list_code,item_code,unit_price,effective_from_utc,effective_until_utc",
    "daily_invoice_counts": "day,invoices,robust_z,harness_burst_day",
    "journal_entries": "entry_id,voucher_seq,business_date_ad,bs_year,bs_month,bs_day,fiscal_year,system_fiscal_year_label,entered_at_utc,entered_at_npt,branch_code,document_kind,document_id,posting_rule_code,reversal_of_entry_id,created_by,debit_total,credit_total,line_count,harness_burst_day",
    "journal_lines": "entry_id,line_no,account_code,currency,debit,credit,description",
    "trial_balance_monthly": "month_start,account_code,branch_code,debit,credit,line_count",
    "sales_invoices": "invoice_number,invoice_id,branch_code,document_kind,state,legal_date_ad,legal_date_bs,buyer_party_code,walk_in,buyer_pan_token,buyer_vat_registration,payment_method,payment_due_on,total_sales,discount,taxable_sales_vat,vat,tax_exempted_sales,export_sales,excise,total_amount,cbms_sync_state,is_realtime_snapshot,created_at_utc,prepared_at_utc,issued_at_utc,entry_id,harness_burst_day",
    "sales_invoice_lines": "invoice_number,line_no,item_code,item_kind,unit_code,quantity,unit_price,gross,discount,taxable,vat,total,tax_category_code",
    "credit_notes": "credit_note_number,credit_note_id,source_invoice_number,branch_code,adjustment_kind,state,legal_date_ad,legal_date_bs,reason_for_return,total_sales,taxable_sales_vat,vat,tax_exempted_sales,total_amount,cbms_sync_state,created_at_utc,issued_at_utc,entry_id,harness_burst_day",
    "credit_note_lines": "credit_note_number,line_no,source_invoice_line_no,item_code,quantity,restock_disposition,taxable,vat,total",
    "payments": "payment_entry_id,entry_kind,provider_code,amount,state,booked_at_utc,reversed_payment_entry_id,entry_id",
    "payment_allocations": "payment_entry_id,invoice_number,amount,bank_charges,exchange_difference,created_at_utc",
    "receivable_balances": "invoice_number,branch_code,buyer_party_code,issued_on,due_on,total,settled,last_settled_on,open_state",
    "customer_receipts": "receipt_number,branch_code,customer_party_code,amount,entry_kind,provider_code,booked_at_utc,created_at_utc,entry_id",
    "purchase_orders": "purchase_order_id,order_number,branch_code,supplier_party_code,state,subtotal,tax,total,expected_on,created_at_utc,approved_at_utc,approved_by_creator",
    "purchase_order_lines": "purchase_order_id,line_no,purchase_order_line_id,item_code,quantity,unit_cost,subtotal,tax,total",
    "goods_receipts": "goods_receipt_id,receipt_number,purchase_order_id,warehouse_code,receipt_date,state,total,supplier_challan_number,created_at_utc,entry_id,harness_burst_day",
    "goods_receipt_lines": "goods_receipt_id,line_no,goods_receipt_line_id,purchase_order_line_id,quantity,billed_quantity,subtotal,tax,total",
    "purchase_bills": "bill_id,branch_code,supplier_party_code,supplier_pan_token,supplier_invoice_number,invoice_date,due_date,accrued_subtotal,subtotal,tax,total,match_state,state,created_at_utc,entry_id,harness_burst_day",
    "purchase_bill_lines": "bill_id,line_no,goods_receipt_line_id,quantity,accrued_subtotal,billed_subtotal,expected_tax,billed_tax,billed_total,match_state,tax_classification,input_credit,claimable_tax",
    "purchase_expenses": "expense_id,branch_code,supplier_party_code,supplier_pan_token,supplier_invoice_number,expense_date,due_date,description,expense_account_code,subtotal,tax,total,tax_classification,input_credit,claimable_tax,state,created_at_utc,entry_id",
    "supplier_payments": "payment_id,branch_code,supplier_party_code,supplier_pan_token,funding_account_code,payment_date,amount,withholding_rule,withholding_basis,contract_total,withholding,reference,state,created_at_utc,entry_id",
    "supplier_payment_allocations": "payment_id,bill_id,expense_id,supplier_invoice_number,payable_total,amount,withholding_base,withholding",
    "inventory_movements": "movement_id,business_date,warehouse_code,item_code,movement_kind,quantity,value_delta,unit_cost,invoice_number,invoice_line_no,credit_note_number,goods_receipt_line_id,transfer_number,entry_id,entry_line_no,created_at_utc,harness_burst_day",
    "inventory_transfer_lines": "transfer_number,source_warehouse_code,destination_warehouse_code,requested_on,state,shipped_at_utc,received_at_utc,line_no,item_code,quantity,shipped_value,unit_cost",
    "audit_events": "tenant_sequence,event_id,tenant_id,branch_id,actor_id,service_principal,session_id,request_id,command_id,action_name,resource_kind,resource_id,result_code,reason_text,policy_version,before_ref,after_ref,entered_at_utc,originating_host,release_id,prior_chain_hash,event_hash",
}
COLUMNS: dict[str, list[str]] = {name: header.split(",") for name, header in _HEADERS.items()}

ACCOUNTS = [
    ("1000", "Cash on Hand", "ASSET", "cash", "DEBIT"),
    ("1010", "Bank", "ASSET", "bank", "DEBIT"),
    ("1010-BTL", "Bank Butwal Branch", "ASSET", "bank", "DEBIT"),
    ("1010-PKR", "Bank Pokhara Branch", "ASSET", "bank", "DEBIT"),
    ("1100", "Accounts Receivable", "ASSET", "accounts_receivable", "DEBIT"),
    ("1200", "Inventory", "ASSET", "inventory_asset", "DEBIT"),
    ("1210", "Input VAT", "ASSET", "input_vat", "DEBIT"),
    ("1215", "Input VAT to Apportion", "ASSET", "input_vat_shared", "DEBIT"),
    ("1220", "Supplier Credits", "ASSET", "supplier_credits", "DEBIT"),
    ("1500", "Fixed Assets", "ASSET", "fixed_asset", "DEBIT"),
    ("1510", "Accumulated Depreciation", "ASSET", "accumulated_depreciation", "DEBIT"),
    ("2000", "Accounts Payable", "LIABILITY", "accounts_payable", "CREDIT"),
    ("2010", "Goods Received Not Invoiced", "LIABILITY", "goods_received_not_invoiced", "CREDIT"),
    ("2100", "VAT Payable", "LIABILITY", "vat_payable", "CREDIT"),
    ("2110", "Withholding Tax Payable", "LIABILITY", "withholding_tax_payable", "CREDIT"),
    ("3000", "Opening Balance Equity", "EQUITY", "opening_equity", "CREDIT"),
    ("4000", "Sales Revenue", "REVENUE", "sales_revenue", "CREDIT"),
    ("4200", "Inventory Adjustment Gain", "REVENUE", "inventory_adjustment_gain", "CREDIT"),
    ("5000", "Cost of Goods Sold", "EXPENSE", "cost_of_goods_sold", "DEBIT"),
    ("5100", "Purchases", "EXPENSE", "purchase_expense", "DEBIT"),
    ("5110", "Purchase Price Variance", "EXPENSE", "purchase_price_variance", "DEBIT"),
    ("5120", "Inventory Adjustment Loss", "EXPENSE", "inventory_adjustment_loss", "DEBIT"),
    ("5130", "Bank Charges", "EXPENSE", "bank_charges", "DEBIT"),
    ("5140", "Exchange Gain or Loss", "EXPENSE", "exchange_difference", "DEBIT"),
    ("5150", "VAT Not Claimable", "EXPENSE", "non_claimable_vat", "DEBIT"),
    ("5200", "Depreciation", "EXPENSE", "depreciation_expense", "DEBIT"),
    ("5210", "Gain or Loss on Asset Disposal", "EXPENSE", "asset_disposal", "DEBIT"),
    ("6100", "Rent", "EXPENSE", "ledger.6100", "DEBIT"),
    ("6200", "Electricity", "EXPENSE", "ledger.6200", "DEBIT"),
    ("6300", "Transport", "EXPENSE", "ledger.6300", "DEBIT"),
]
# FY 2083/84 BS month lengths from calendar.csv, starting 2026-07-17 (Shrawan 2083).
BS_MONTHS = [
    (2083, 4, 31),
    (2083, 5, 31),
    (2083, 6, 31),
    (2083, 7, 30),
    (2083, 8, 29),
    (2083, 9, 30),
    (2083, 10, 29),
    (2083, 11, 30),
    (2083, 12, 30),
    (2084, 1, 31),
    (2084, 2, 32),
    (2084, 3, 31),
]
FY_START = dt.date(2026, 7, 17)
BRANCHES = {
    "HO": ("Head Office", "MAIN", "1010"),
    "PKR": ("Pokhara Branch", "PKR-MAIN", "1010-PKR"),
    "BTL": ("Butwal Branch", "BTL-MAIN", "1010-BTL"),
}
TENANT = "019f6de0-d057-743d-9e37-2cd28c3def7f"
USER = "019f6de0-d057-7488-93af-0fdc548c49c2"
BRANCH_IDS = {
    "HO": "019f6de0-d057-7465-b5b3-cea086b2636f",
    "PKR": "019f6de4-2f72-7363-974f-e8a5c7b57043",
    "BTL": "019f6de7-7c30-7641-b9f0-f657253d4909",
}
POSTING = "accounting-posting/v1"


def _qty(q: float) -> str:
    text = f"{q:.3f}".rstrip("0").rstrip(".")
    return text or "0"


def _ts(moment: dt.datetime) -> str:
    return moment.strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def calendar_rows() -> list[dict[str, Any]]:
    rows, day = [], FY_START
    for year, month, length in BS_MONTHS:
        for d in range(1, length + 1):
            rows.append(
                {
                    "ad_date": day.isoformat(),
                    "bs_year": str(year),
                    "bs_month": str(month),
                    "bs_day": str(d),
                    "fiscal_year_label": "2083/84",
                    "fiscal_year_start": "1" if day == FY_START else "0",
                    "fiscal_year_end": "1" if (year, month, d) == (2084, 3, 31) else "0",
                }
            )
            day += dt.timedelta(days=1)
    return rows


def bs_of(day: dt.date) -> tuple[int, int, int]:
    offset = (day - FY_START).days
    for year, month, length in BS_MONTHS:
        if offset < length:
            return year, month, offset + 1
        offset -= length
    raise ValueError(f"{day} is outside FY 2083/84")


@dataclass
class Item:
    code: str
    tax: str
    unit: str
    retail: int
    wholesale: int
    category: str = "CAT01"


@dataclass
class MiniLedger:
    """Build with operations, then call `tables()`."""

    seed: int = 0
    burst_days: tuple[dt.date, ...] = ()
    rows: dict[str, list[dict[str, Any]]] = field(default_factory=lambda: defaultdict(list))

    def __post_init__(self) -> None:
        self.rng = np.random.default_rng(self.seed)
        self._uuid_ms = 1_790_000_000_000
        self._clock: dict[dt.date, dt.datetime] = {}
        self._voucher = 0
        self._numbers: dict[str, int] = defaultdict(int)
        self._events: list[dict[str, str]] = []
        self.stock: dict[tuple[str, str], tuple[float, int]] = defaultdict(lambda: (0.0, 0))
        self.items: dict[str, Item] = {}
        self.parties: dict[str, dict[str, Any]] = {}
        self.invoices: dict[str, dict[str, Any]] = {}
        self.settled: dict[str, int] = defaultdict(int)
        self.doc_amounts: dict[str, tuple[int, int, str]] = {}
        self._line_amounts: list[tuple[str, str, int, int]] = []
        self.last_settled: dict[str, dt.date] = {}
        self._reference_data()

    # ----------------------------------------------------------------- identifiers and time
    def uuid(self) -> str:
        """A version-7 UUID with a monotone millisecond prefix, like the system's identifiers."""
        self._uuid_ms += int(self.rng.integers(1, 40))
        rand_a = int(self.rng.integers(0, 1 << 12))
        rand_b = int(self.rng.integers(0, 1 << 62, dtype=np.int64))
        value = (self._uuid_ms << 80) | (0x7 << 76) | (rand_a << 64) | (0b10 << 62) | rand_b
        text = f"{value:032x}"
        return f"{text[:8]}-{text[8:12]}-{text[12:16]}-{text[16:20]}-{text[20:]}"

    def hexdigest(self) -> str:
        return "".join(f"{int(x):02x}" for x in self.rng.integers(0, 256, 32))

    def tick(self, day: dt.date, seconds: float = 1.0) -> dt.datetime:
        base = self._clock.get(day, dt.datetime.combine(day, dt.time(3, 15), dt.UTC))
        moment = base + dt.timedelta(seconds=seconds, microseconds=int(self.rng.integers(1, 999_999)))
        self._clock[day] = moment
        return moment

    # ----------------------------------------------------------------- reference data
    def _reference_data(self) -> None:
        r = self.rows
        for code, name, kind, role, normal in ACCOUNTS:
            r["accounts"].append(
                {
                    "account_code": code,
                    "account_name": name,
                    "account_type": kind,
                    "account_role": role,
                    "normal_balance": normal,
                    "parent_account_code": "",
                    "posting_allowed": "1",
                    "state": "ACTIVE",
                }
            )
        for code, (name, wh, _) in BRANCHES.items():
            r["branches"].append(
                {"branch_code": code, "display_name": name, "is_head_office": str(int(code == "HO"))}
            )
            r["warehouses"].append(
                {
                    "warehouse_code": wh,
                    "display_name": f"{name} store",
                    "branch_code": code,
                    "state": "ACTIVE",
                }
            )
        r["warehouses"].append(
            {
                "warehouse_code": "SECONDARY",
                "display_name": "Secondary Warehouse",
                "branch_code": "HO",
                "state": "ACTIVE",
            }
        )
        r["calendar"] = calendar_rows()
        r["tax_categories"] = [
            {
                "category_code": "EXEMPT",
                "display_name": "Tax Exempt",
                "rate_basis_points": "0",
                "state": "ACTIVE",
            },
            {
                "category_code": "VAT13",
                "display_name": "VAT 13%",
                "rate_basis_points": "1300",
                "state": "ACTIVE",
            },
        ]
        created = _ts(dt.datetime(2026, 7, 17, 2, 24, 1, 152166, dt.UTC))
        self.add_party("SYS-CUSTOMER", "CUSTOMER", "", "", 0, 0, created)
        self.add_party("SYS-SUPPLIER", "SUPPLIER", "", "", 0, 0, created)
        for i in range(1, 7):
            vat = "VAT_REGISTERED" if i % 2 else "NOT_VAT_REGISTERED"
            self.add_party(
                f"C{i:05d}",
                "CUSTOMER",
                vat,
                f"5{i:08d}" if vat == "VAT_REGISTERED" else "",
                30,
                50_000_000,
                created,
            )
        self.add_party("S0001", "SUPPLIER", "VAT_REGISTERED", "057005693", 7, 0, created)
        self.add_party("S0002", "SUPPLIER", "VAT_REGISTERED", "046799147", 7, 0, created)
        self.add_party("S0003", "SUPPLIER", "VAT_REGISTERED", "741045296", 45, 0, created)
        for i in range(1, 11):
            tax = "EXEMPT" if i == 10 else "VAT13"
            unit = "M" if i == 9 else "EA"
            wholesale = int(self.rng.integers(5_000, 400_000))
            self.add_item(Item(f"HW-{i:05d}", tax, unit, retail=wholesale * 115 // 100, wholesale=wholesale))

    def add_party(
        self, code: str, kind: str, vat: str, pan: str, terms: int, limit: int, created: str
    ) -> None:
        row = {
            "party_code": code,
            "party_kind": kind,
            "vat_registration": vat,
            "pan_token": pan,
            "city": "Pokhara",
            "payment_terms_days": str(terms),
            "credit_limit": format_npr(limit),
            "state": "ACTIVE",
            "created_at_utc": created,
        }
        self.parties[code] = row
        self.rows["parties"].append(row)

    def add_item(self, item: Item) -> None:
        self.items[item.code] = item
        self.rows["items"].append(
            {
                "item_code": item.code,
                "item_kind": "GOOD",
                "display_name": f"item {item.code}",
                "category_code": item.category,
                "category_name": "Pipes and fittings",
                "brand_name": "",
                "unit_code": item.unit,
                "tax_category_code": item.tax,
                "inventory_tracked": "1",
                "state": "ACTIVE",
            }
        )
        for plist, price in (("RETAIL-NPR", item.retail), ("WHOLESALE", item.wholesale)):
            self.rows["item_prices"].append(
                {
                    "price_list_code": plist,
                    "item_code": item.code,
                    "unit_price": format_npr(price),
                    "effective_from_utc": "2026-07-16T00:00:00.000000Z",
                    "effective_until_utc": "",
                }
            )

    # ----------------------------------------------------------------- posting helpers
    def event(
        self,
        at: dt.datetime,
        action: str,
        kind: str,
        resource: str,
        result: str,
        *,
        branch: str = "",
        actor: bool = False,
        principal: str = "",
        reason: str = "",
        after_prefix: str = "sha256:",
    ) -> None:
        self._events.append(
            {
                "event_id": self.uuid(),
                "tenant_id": TENANT,
                "branch_id": BRANCH_IDS.get(branch, ""),
                "actor_id": USER if actor else "",
                "service_principal": principal,
                "session_id": "",
                "request_id": self.uuid(),
                "command_id": self.uuid(),
                "action_name": action,
                "resource_kind": kind,
                "resource_id": resource,
                "result_code": result,
                "reason_text": reason,
                "policy_version": "1",
                "before_ref": "",
                "after_ref": after_prefix + self.hexdigest(),
                "entered_at_utc": _ts(at),
                "originating_host": "perf-node",
                "release_id": "development",
            }
        )

    def entry(
        self,
        day: dt.date,
        at: dt.datetime,
        branch: str,
        kind: str,
        document_id: str,
        rule: str,
        lines: list[tuple[str, int, int, str]],
        user: bool,
    ) -> str:
        entry_id = self.uuid()
        self._voucher += 1
        year, month, d = bs_of(day)
        debit = sum(ln[1] for ln in lines)
        credit = sum(ln[2] for ln in lines)
        npt = at + dt.timedelta(hours=5, minutes=45)
        self.rows["journal_entries"].append(
            {
                "entry_id": entry_id,
                "voucher_seq": str(self._voucher),
                "business_date_ad": day.isoformat(),
                "bs_year": str(year),
                "bs_month": str(month),
                "bs_day": str(d),
                "fiscal_year": "2083/84",
                "system_fiscal_year_label": "DEMO-2026",
                "entered_at_utc": _ts(at),
                "entered_at_npt": npt.strftime("%Y-%m-%dT%H:%M:%S.%f") + "+05:45",
                "branch_code": branch,
                "document_kind": kind,
                "document_id": document_id,
                "posting_rule_code": rule,
                "reversal_of_entry_id": "",
                "created_by": "USER-01" if user else "SYSTEM:accounting-posting/v1",
                "debit_total": format_npr(debit),
                "credit_total": format_npr(credit),
                "line_count": str(len(lines)),
                "harness_burst_day": str(int(day in self.burst_days)),
            }
        )
        for no, (account, dr, cr, text) in enumerate(lines, start=1):
            self._line_amounts.append((entry_id, account, dr, cr))
            self.rows["journal_lines"].append(
                {
                    "entry_id": entry_id,
                    "line_no": str(no),
                    "account_code": account,
                    "currency": "NPR",
                    "debit": format_npr(dr),
                    "credit": format_npr(cr),
                    "description": text,
                }
            )
        return entry_id

    def next_number(self, series: str) -> int:
        self._numbers[series] += 1
        return self._numbers[series]

    def _move(
        self,
        day: dt.date,
        at: dt.datetime,
        warehouse: str,
        item: str,
        kind: str,
        qty: float,
        value: int,
        **refs: str,
    ) -> str:
        on_hand, stock_value = self.stock[(warehouse, item)]
        unit = round(abs(value) / abs(qty)) if qty else 0
        self.stock[(warehouse, item)] = (on_hand + qty, stock_value + value)
        movement = self.uuid()
        row = {
            "movement_id": movement,
            "business_date": day.isoformat(),
            "warehouse_code": warehouse,
            "item_code": item,
            "movement_kind": kind,
            "quantity": _qty(qty),
            "value_delta": format_npr(value),
            "unit_cost": format_npr(unit),
            "invoice_number": "",
            "invoice_line_no": "",
            "credit_note_number": "",
            "goods_receipt_line_id": "",
            "transfer_number": "",
            "entry_id": "",
            "entry_line_no": "",
            "created_at_utc": _ts(at),
            "harness_burst_day": str(int(day in self.burst_days)),
        }
        row.update(refs)
        self.rows["inventory_movements"].append(row)
        return movement

    def issue_value(self, warehouse: str, item: str, qty: float) -> int:
        on_hand, value = self.stock[(warehouse, item)]
        if on_hand < qty - 1e-9:
            raise ValueError(f"not enough {item} in {warehouse}")
        return round(value * qty / on_hand)

    # ----------------------------------------------------------------- business operations
    def purchase(self, day: dt.date, branch: str, supplier: str, lines: list[tuple[str, float, int]]) -> str:
        """PO -> goods receipt (Dr 1200 / Cr 2010) -> bill (Dr 2010, Dr 1210 / Cr 2000). Returns the bill id."""
        at = self.tick(day)
        warehouse = BRANCHES[branch][1]
        po_id, gr_id, bill_id = self.uuid(), self.uuid(), self.uuid()
        number = self.next_number("PO")
        po_lines, sub_total, tax_total = [], 0, 0
        for no, (item, qty, unit_cost) in enumerate(lines, start=1):
            subtotal = round(qty * unit_cost)
            tax = apply_rate_scalar(subtotal, 1300) if self.items[item].tax == "VAT13" else 0
            po_lines.append((no, self.uuid(), item, qty, unit_cost, subtotal, tax))
            sub_total += subtotal
            tax_total += tax
        self.rows["purchase_orders"].append(
            {
                "purchase_order_id": po_id,
                "order_number": f"PO-DEMO-2026-{number:04d}",
                "branch_code": branch,
                "supplier_party_code": supplier,
                "state": "RECEIVED",
                "subtotal": format_npr(sub_total),
                "tax": format_npr(tax_total),
                "total": format_npr(sub_total + tax_total),
                "expected_on": day.isoformat(),
                "created_at_utc": _ts(at),
                "approved_at_utc": _ts(at + dt.timedelta(seconds=0.3)),
                "approved_by_creator": "1",
            }
        )
        self.event(at, "purchasing.order.create", "purchase_order", po_id, "DRAFT", actor=True)
        self.event(
            at, "purchasing.order.approve", "purchase_order", po_id, "APPROVED", actor=True, branch=branch
        )
        at = self.tick(day)
        gr_entry_lines = [
            ("1200", sub_total, 0, "physical purchase receipt"),
            ("2010", 0, sub_total, "goods received not invoiced"),
        ]
        gr_entry = self.entry(
            day,
            at,
            branch,
            "PURCHASE_STOCK_RECEIPT",
            gr_id,
            "builtin-purchase-stock-receipt",
            gr_entry_lines,
            user=True,
        )
        self.rows["goods_receipts"].append(
            {
                "goods_receipt_id": gr_id,
                "receipt_number": f"GR-DEMO-2026-{number:04d}",
                "purchase_order_id": po_id,
                "warehouse_code": warehouse,
                "receipt_date": day.isoformat(),
                "state": "POSTED",
                "total": format_npr(sub_total),
                "supplier_challan_number": "",
                "created_at_utc": _ts(at),
                "entry_id": gr_entry,
                "harness_burst_day": str(int(day in self.burst_days)),
            }
        )
        self.event(at, "purchasing.stock_receipt.post", "goods_receipt", gr_id, "POSTED", actor=True)
        self.event(
            at,
            "journal.commit",
            "journal_group",
            gr_entry,
            "COMMITTED",
            actor=True,
            after_prefix="ird-platform/resolved-posting/v2:sha256:",
        )
        bill_lines = []
        for no, po_line, item, qty, unit_cost, subtotal, tax in po_lines:
            self.rows["purchase_order_lines"].append(
                {
                    "purchase_order_id": po_id,
                    "line_no": str(no),
                    "purchase_order_line_id": po_line,
                    "item_code": item,
                    "quantity": _qty(qty),
                    "unit_cost": format_npr(unit_cost),
                    "subtotal": format_npr(subtotal),
                    "tax": format_npr(tax),
                    "total": format_npr(subtotal + tax),
                }
            )
            gr_line = self.uuid()
            self.rows["goods_receipt_lines"].append(
                {
                    "goods_receipt_id": gr_id,
                    "line_no": str(no),
                    "goods_receipt_line_id": gr_line,
                    "purchase_order_line_id": po_line,
                    "quantity": _qty(qty),
                    "billed_quantity": _qty(qty),
                    "subtotal": format_npr(subtotal),
                    "tax": format_npr(0),
                    "total": format_npr(subtotal),
                }
            )
            self._move(
                day,
                at,
                warehouse,
                item,
                "RECEIPT",
                qty,
                subtotal,
                goods_receipt_line_id=gr_line,
                entry_id=gr_entry,
                entry_line_no="1",
            )
            bill_lines.append((no, gr_line, qty, subtotal, tax))
        at = self.tick(day)
        supplier_row = self.parties[supplier]
        entry_lines = [("2010", sub_total, 0, "clear received-not-invoiced accrual")]
        if tax_total:
            entry_lines.append(("1210", tax_total, 0, "purchase bill input VAT"))
        entry_lines.append(("2000", 0, sub_total + tax_total, "supplier bill payable"))
        bill_entry = self.entry(
            day, at, branch, "PURCHASE_BILL", bill_id, "builtin-purchase-bill", entry_lines, user=True
        )
        self.rows["purchase_bills"].append(
            {
                "bill_id": bill_id,
                "branch_code": branch,
                "supplier_party_code": supplier,
                "supplier_pan_token": supplier_row["pan_token"],
                "supplier_invoice_number": f"SI-{bill_id[-12:]}",
                "invoice_date": day.isoformat(),
                "due_date": (day + dt.timedelta(days=45)).isoformat(),
                "accrued_subtotal": format_npr(sub_total),
                "subtotal": format_npr(sub_total),
                "tax": format_npr(tax_total),
                "total": format_npr(sub_total + tax_total),
                "match_state": "MATCHED",
                "state": "POSTED",
                "created_at_utc": _ts(at),
                "entry_id": bill_entry,
                "harness_burst_day": str(int(day in self.burst_days)),
            }
        )
        for no, gr_line, qty, subtotal, tax in bill_lines:
            klass = "TAXABLE_DOMESTIC" if tax else "EXEMPT"
            self.rows["purchase_bill_lines"].append(
                {
                    "bill_id": bill_id,
                    "line_no": str(no),
                    "goods_receipt_line_id": gr_line,
                    "quantity": _qty(qty),
                    "accrued_subtotal": format_npr(subtotal),
                    "billed_subtotal": format_npr(subtotal),
                    "expected_tax": format_npr(tax),
                    "billed_tax": format_npr(tax),
                    "billed_total": format_npr(subtotal + tax),
                    "match_state": "MATCHED",
                    "tax_classification": klass,
                    "input_credit": "FULL",
                    "claimable_tax": format_npr(tax),
                }
            )
        self.doc_amounts[bill_id] = (sub_total + tax_total, sub_total, f"SI-{bill_id[-12:]}")
        self.event(at, "payables.bill.post", "purchase_bill", bill_id, "MATCHED", actor=True)
        self.event(
            at,
            "journal.commit",
            "journal_group",
            bill_entry,
            "COMMITTED",
            actor=True,
            after_prefix="ird-platform/resolved-posting/v2:sha256:",
        )
        return bill_id

    def sale(
        self, day: dt.date, branch: str, customer: str, lines: list[tuple[str, float]], method: str
    ) -> str:
        """A tax invoice; CASH / TENDERED are paid at the sale, CREDIT posts to receivables."""
        at = self.tick(day)
        walk_in = customer == "SYS-CUSTOMER"
        prefix = {"HO": "INV-", "PKR": "PKR-INV-", "BTL": "BTL-INV-"}[branch]
        number = f"{prefix}{self.next_number(prefix)}"
        invoice_id, warehouse = self.uuid(), BRANCHES[branch][1]
        party = self.parties[customer]
        taxable = exempt = vat = cost = 0
        built = []
        for no, (code, qty) in enumerate(lines, start=1):
            item = self.items[code]
            price = item.retail if walk_in else item.wholesale
            gross = round(qty * price)
            line_vat = apply_rate_scalar(gross, 1300) if item.tax == "VAT13" else 0
            issue = self.issue_value(warehouse, code, qty)
            built.append((no, item, qty, price, gross, line_vat, issue))
            if item.tax == "VAT13":
                taxable += gross
            else:
                exempt += gross
            vat += line_vat
            cost += issue
        total = taxable + exempt + vat
        if method == "CREDIT":
            settle = ("1100", "customer receivable")
            self.event(
                at,
                "sales.order.reserve-credit",
                "sales_order",
                self.uuid(),
                "RESERVED",
                actor=True,
                branch=branch,
                after_prefix="ird-platform/retail-sale-authority/v2:",
            )
        else:
            settle = (
                ("1000", "cash settlement") if method == "CASH" else (BRANCHES[branch][2], "card settlement")
            )
            self.event(
                at,
                "retail.sale.reserve",
                "sales_order",
                self.uuid(),
                "RESERVED",
                actor=True,
                branch=branch,
                after_prefix="ird-platform/retail-sale-authority/v2:",
            )
        self.event(
            at, "billing.invoice.prepare", "invoice", invoice_id, "PREPARED", actor=True, branch=branch
        )
        self.event(
            at,
            "accounting.post.accept",
            "accounting_posting_submission",
            self.uuid(),
            "ACCEPTED",
            principal=POSTING,
            after_prefix="accounting-posting:v1:accepted::",
        )
        self.event(
            at,
            "cbms.bill.accept",
            "cbms_payload",
            self.uuid(),
            "ACCEPTED",
            actor=True,
            branch=branch,
            reason="ACCEPTED",
        )
        artifact = self.uuid()
        issued = self.tick(day, 0.5)
        self.event(issued, "artifact.original.authorize", "artifact", artifact, "ELIGIBLE", principal=POSTING)
        entry_lines = [(settle[0], total, 0, settle[1]), ("4000", 0, taxable + exempt, "sales revenue")]
        if vat:
            entry_lines.append(("2100", 0, vat, "output VAT"))
        entry_lines += [("1200", 0, cost, "inventory relief"), ("5000", cost, 0, "cost of sale")]
        inventory_line = str(len(entry_lines) - 1)
        entry_id = self.entry(
            day, issued, branch, "INVOICE", invoice_id, "builtin-invoice", entry_lines, user=False
        )
        self.event(issued, "billing.invoice.issue", "invoice", invoice_id, "ISSUED", principal=POSTING)
        self.event(
            issued,
            "journal.commit",
            "journal_group",
            entry_id,
            "COMMITTED",
            principal=POSTING,
            after_prefix="ird-platform/resolved-posting/v2:sha256:",
        )
        self.event(
            issued,
            "artifact.original.generate",
            "artifact",
            artifact,
            "GENERATED",
            principal="ARTIFACT_RENDERER_V2",
            after_prefix="artifact-original:v2:sha256:",
        )
        due = day + dt.timedelta(days=int(party["payment_terms_days"]) or 30) if method == "CREDIT" else None
        self.rows["sales_invoices"].append(
            {
                "invoice_number": number,
                "invoice_id": invoice_id,
                "branch_code": branch,
                "document_kind": "TAX_INVOICE",
                "state": "ISSUED",
                "legal_date_ad": day.isoformat(),
                "legal_date_bs": "{}.{:02d}.{:02d}".format(*bs_of(day)),
                "buyer_party_code": customer,
                "walk_in": str(int(walk_in)),
                "buyer_pan_token": party["pan_token"],
                "buyer_vat_registration": party["vat_registration"],
                "payment_method": method,
                "payment_due_on": due.isoformat() if due else "",
                "total_sales": format_npr(total),
                "discount": format_npr(0),
                "taxable_sales_vat": format_npr(taxable),
                "vat": format_npr(vat),
                "tax_exempted_sales": format_npr(exempt),
                "export_sales": format_npr(0),
                "excise": format_npr(0),
                "total_amount": format_npr(total),
                "cbms_sync_state": "ACCEPTED",
                "is_realtime_snapshot": "1",
                "created_at_utc": _ts(at),
                "prepared_at_utc": _ts(at),
                "issued_at_utc": _ts(issued),
                "entry_id": entry_id,
                "harness_burst_day": str(int(day in self.burst_days)),
            }
        )
        for no, item, qty, price, gross, line_vat, issue in built:
            self.rows["sales_invoice_lines"].append(
                {
                    "invoice_number": number,
                    "line_no": str(no),
                    "item_code": item.code,
                    "item_kind": "GOOD",
                    "unit_code": item.unit,
                    "quantity": _qty(qty),
                    "unit_price": format_npr(price),
                    "gross": format_npr(gross),
                    "discount": format_npr(0),
                    "taxable": format_npr(gross),
                    "vat": format_npr(line_vat),
                    "total": format_npr(gross + line_vat),
                    "tax_category_code": item.tax,
                }
            )
            self._move(
                day,
                issued,
                warehouse,
                item.code,
                "ISSUE",
                -qty,
                -issue,
                invoice_number=number,
                invoice_line_no=str(no),
                entry_id=entry_id,
                entry_line_no=inventory_line,
            )
        self.invoices[number] = {
            "branch": branch,
            "customer": customer,
            "day": day,
            "total": total,
            "due": due,
            "entry_id": entry_id,
            "lines": built,
            "method": method,
        }
        if method != "CREDIT":
            provider = "CASH_DESK" if method == "CASH" else "NABIL"
            self._payment(issued, entry_id, number, total, provider, day)
        return number

    def _payment(
        self,
        at: dt.datetime,
        entry_id: str,
        invoice: str,
        amount: int,
        provider: str,
        day: dt.date,
        payment_id: str | None = None,
    ) -> str:
        payment_id = payment_id or self.uuid()
        self.rows["payments"].append(
            {
                "payment_entry_id": payment_id,
                "entry_kind": "RECEIPT",
                "provider_code": provider,
                "amount": format_npr(amount),
                "state": "BOOKED",
                "booked_at_utc": _ts(at),
                "reversed_payment_entry_id": "",
                "entry_id": entry_id,
            }
        )
        self.rows["payment_allocations"].append(
            {
                "payment_entry_id": payment_id,
                "invoice_number": invoice,
                "amount": format_npr(amount),
                "bank_charges": "0.00",
                "exchange_difference": "0.00",
                "created_at_utc": _ts(at),
            }
        )
        self.settled[invoice] += amount
        self.last_settled[invoice] = day + dt.timedelta(days=1) if provider == "CASH_DESK" else day
        return payment_id

    def receipt(self, day: dt.date, invoice: str, amount: int, provider: str = "BANK") -> str:
        """Money from a credit customer: a manual journal Dr cash/bank, Cr receivables."""
        at = self.tick(day)
        info = self.invoices[invoice]
        branch = info["branch"]
        account = "1000" if provider == "CASH" else BRANCHES[branch][2]
        payment_id = self.uuid()
        entry_id = self.entry(
            day,
            at,
            branch,
            "MANUAL_JOURNAL",
            payment_id,
            "builtin-manual-journal",
            [(account, amount, 0, "Customer payment"), ("1100", 0, amount, "Customer payment")],
            user=True,
        )
        self._payment(at, entry_id, invoice, amount, provider, day, payment_id)
        suffix = {"HO": "", "PKR": "PKR-", "BTL": "BTL-"}[branch]
        number = f"RCPT-{suffix}{self.next_number('RCPT-' + branch)}"
        self.rows["customer_receipts"].append(
            {
                "receipt_number": number,
                "branch_code": branch,
                "customer_party_code": info["customer"],
                "amount": format_npr(amount),
                "entry_kind": "RECEIPT",
                "provider_code": provider,
                "booked_at_utc": _ts(at),
                "created_at_utc": _ts(at),
                "entry_id": entry_id,
            }
        )
        self.event(at, "receivables.receipt.post", "customer_receipt", payment_id, "BOOKED", actor=True)
        self.event(
            at,
            "journal.commit",
            "journal_group",
            entry_id,
            "COMMITTED",
            actor=True,
            after_prefix="ird-platform/resolved-posting/v2:sha256:",
        )
        return entry_id

    def credit_note(self, day: dt.date, invoice: str, line_no: int, qty: float) -> str:
        at = self.tick(day)
        info = self.invoices[invoice]
        branch, warehouse = info["branch"], BRANCHES[info["branch"]][1]
        _, item, inv_qty, _price, gross, _line_vat, issue = info["lines"][line_no - 1]
        taxable = round(gross * qty / inv_qty)
        vat = apply_rate_scalar(taxable, 1300) if item.tax == "VAT13" else 0
        cost = round(issue * qty / inv_qty)
        prefix = {"HO": "CN-", "PKR": "PKR-CRE-", "BTL": "BTL-CRE-"}[branch]
        number = f"{prefix}{self.next_number(prefix)}"
        cn_id = self.uuid()
        self.event(at, "billing.credit-note.prepare", "credit_note", cn_id, "PREPARED", actor=True)
        self.event(
            at,
            "accounting.post.accept",
            "accounting_posting_submission",
            self.uuid(),
            "ACCEPTED",
            principal=POSTING,
            after_prefix="accounting-posting:v1:accepted::",
        )
        issued = self.tick(day, 0.5)
        lines = [("4000", taxable, 0, "credit-note revenue reversal")]
        if vat:
            lines.append(("2100", vat, 0, "credit-note output VAT reversal"))
        lines += [
            ("1100", 0, taxable + vat, "credit-note receivable credit"),
            ("1200", cost, 0, "credit-note restock"),
            ("5000", 0, cost, "credit-note cost reversal"),
        ]
        entry_id = self.entry(
            day, issued, branch, "CREDIT_NOTE", cn_id, "builtin-credit-note", lines, user=False
        )
        self.event(issued, "billing.credit-note.issue", "credit_note", cn_id, "ISSUED", principal=POSTING)
        self.event(
            issued,
            "journal.commit",
            "journal_group",
            entry_id,
            "COMMITTED",
            principal=POSTING,
            after_prefix="ird-platform/resolved-posting/v2:sha256:",
        )
        self.event(
            issued, "billing.credit-note.bill-return.complete", "credit_note", cn_id, "ACCEPTED", actor=True
        )
        self.rows["credit_notes"].append(
            {
                "credit_note_number": number,
                "credit_note_id": cn_id,
                "source_invoice_number": invoice,
                "branch_code": branch,
                "adjustment_kind": "CREDIT_NOTE",
                "state": "ISSUED",
                "legal_date_ad": day.isoformat(),
                "legal_date_bs": "{}.{:02d}.{:02d}".format(*bs_of(day)),
                "reason_for_return": "Damaged on delivery",
                "total_sales": format_npr(taxable + vat),
                "taxable_sales_vat": format_npr(taxable if vat else 0),
                "vat": format_npr(vat),
                "tax_exempted_sales": format_npr(0 if vat else taxable),
                "total_amount": format_npr(taxable + vat),
                "cbms_sync_state": "ACCEPTED",
                "created_at_utc": _ts(at),
                "issued_at_utc": _ts(issued),
                "entry_id": entry_id,
                "harness_burst_day": str(int(day in self.burst_days)),
            }
        )
        self.rows["credit_note_lines"].append(
            {
                "credit_note_number": number,
                "line_no": "1",
                "source_invoice_line_no": str(line_no),
                "item_code": item.code,
                "quantity": _qty(qty),
                "restock_disposition": "RESTOCK",
                "taxable": format_npr(taxable),
                "vat": format_npr(vat),
                "total": format_npr(taxable + vat),
            }
        )
        self._move(
            day,
            issued,
            warehouse,
            item.code,
            "RETURN",
            qty,
            cost,
            credit_note_number=number,
            entry_id=entry_id,
            entry_line_no=str(len(lines) - 1),
        )
        self.settled[invoice] += taxable + vat
        self.last_settled[invoice] = day
        return number

    def expense(
        self, day: dt.date, branch: str, supplier: str, account: str, subtotal: int, taxable: bool
    ) -> str:
        at = self.tick(day)
        expense_id = self.uuid()
        tax = apply_rate_scalar(subtotal, 1300) if taxable else 0
        label = {"6100": "rent", "6200": "electricity"}[account]
        text = f"{label} {day:%Y-%m} {branch}"
        lines = [(account, subtotal, 0, text)]
        if tax:
            lines.append(("1210", tax, 0, "purchase expense input VAT"))
        lines.append(("2000", 0, subtotal + tax, "supplier expense payable"))
        entry_id = self.entry(
            day, at, branch, "PURCHASE_EXPENSE", expense_id, "builtin-purchase-expense", lines, user=True
        )
        self.rows["purchase_expenses"].append(
            {
                "expense_id": expense_id,
                "branch_code": branch,
                "supplier_party_code": supplier,
                "supplier_pan_token": self.parties[supplier]["pan_token"],
                "supplier_invoice_number": f"{label.upper()}-{branch}-{day.isoformat()}",
                "expense_date": day.isoformat(),
                "due_date": (day + dt.timedelta(days=7)).isoformat(),
                "description": text,
                "expense_account_code": account,
                "subtotal": format_npr(subtotal),
                "tax": format_npr(tax),
                "total": format_npr(subtotal + tax),
                "tax_classification": "TAXABLE_DOMESTIC" if tax else "EXEMPT",
                "input_credit": "FULL",
                "claimable_tax": format_npr(tax),
                "state": "POSTED",
                "created_at_utc": _ts(at),
                "entry_id": entry_id,
            }
        )
        self.doc_amounts[expense_id] = (
            subtotal + tax,
            subtotal,
            f"{label.upper()}-{branch}-{day.isoformat()}",
        )
        self.event(at, "purchasing.expense.create", "purchase_expense", expense_id, "POSTED", actor=True)
        self.event(
            at,
            "journal.commit",
            "journal_group",
            entry_id,
            "COMMITTED",
            actor=True,
            after_prefix="ird-platform/resolved-posting/v2:sha256:",
        )
        return expense_id

    def supplier_payment(
        self, day: dt.date, branch: str, supplier: str, documents: list[tuple[str, str]], rent: bool = False
    ) -> str:
        """Pay bills or expenses: documents are ('bill' | 'expense', id). Rent withholds 10 % TDS."""
        at = self.tick(day)
        payment_id = self.uuid()
        allocations, gross, withheld = [], 0, 0
        for kind, doc_id in documents:
            total, base, reference = self.doc_amounts[doc_id]
            tds = apply_rate_scalar(base, 1000) if rent else 0
            allocations.append((kind, doc_id, reference, total, base, tds))
            gross += total
            withheld += tds
        funding = BRANCHES[branch][2]
        lines = [
            ("2000", gross, 0, "allocated supplier payment"),
            (funding, 0, gross - withheld, "net supplier payment"),
        ]
        if withheld:
            lines.append(("2110", 0, withheld, "supplier income tax withheld"))
        entry_id = self.entry(
            day,
            at,
            branch,
            "SUPPLIER_PAYMENT_ALLOCATION",
            payment_id,
            "builtin-supplier-payment-allocation",
            lines,
            user=True,
        )
        self.rows["supplier_payments"].append(
            {
                "payment_id": payment_id,
                "branch_code": branch,
                "supplier_party_code": supplier,
                "supplier_pan_token": self.parties[supplier]["pan_token"],
                "funding_account_code": funding,
                "payment_date": day.isoformat(),
                "amount": format_npr(gross),
                "withholding_rule": "RESIDENT_RENT" if rent else "EXEMPT_PAYMENT",
                "withholding_basis": "Shop premises rent paid to a resident landlord"
                if rent
                else "Goods and utility supplies from a VAT-registered supplier",
                "contract_total": "0.00",
                "withholding": format_npr(withheld),
                "reference": f"PAY-{branch}-{day.isoformat()}-{payment_id[-6:]}",
                "state": "POSTED",
                "created_at_utc": _ts(at),
                "entry_id": entry_id,
            }
        )
        for kind, doc_id, ref, total, base, tds in allocations:
            self.rows["supplier_payment_allocations"].append(
                {
                    "payment_id": payment_id,
                    "bill_id": doc_id if kind == "bill" else "",
                    "expense_id": doc_id if kind == "expense" else "",
                    "supplier_invoice_number": ref,
                    "payable_total": format_npr(total),
                    "amount": format_npr(total),
                    "withholding_base": format_npr(base),
                    "withholding": format_npr(tds),
                }
            )
        self.event(at, "payables.payment.allocate", "supplier_payment", payment_id, "POSTED", actor=True)
        self.event(
            at,
            "journal.commit",
            "journal_group",
            entry_id,
            "COMMITTED",
            actor=True,
            after_prefix="ird-platform/resolved-posting/v2:sha256:",
        )
        return payment_id

    def transfer(self, day: dt.date, source: str, destination: str, item: str, qty: float) -> str:
        at = self.tick(day)
        number = f"TR-DEMO-2026-{self.next_number('TR'):04d}"
        value = self.issue_value(source, item, qty)
        self._move(day, at, source, item, "TRANSFER_OUT", -qty, -value, transfer_number=number)
        self._move(day, at, destination, item, "TRANSFER_IN", qty, value, transfer_number=number)
        transfer_id = self.uuid()
        for action, result in (
            ("inventory.transfer.create", "DRAFT"),
            ("inventory.transfer.ship", "SHIPPED"),
            ("inventory.transfer.receive", "RECEIVED"),
        ):
            self.event(at, action, "inventory_transfer", transfer_id, result, actor=True)
        self.rows["inventory_transfer_lines"].append(
            {
                "transfer_number": number,
                "source_warehouse_code": source,
                "destination_warehouse_code": destination,
                "requested_on": day.isoformat(),
                "state": "RECEIVED",
                "shipped_at_utc": _ts(at),
                "received_at_utc": _ts(at),
                "line_no": "1",
                "item_code": item,
                "quantity": _qty(qty),
                "shipped_value": format_npr(value),
                "unit_cost": format_npr(round(value / qty)),
            }
        )
        return number

    # ----------------------------------------------------------------- finishing
    def _derived(self) -> None:
        r = self.rows
        # The system numbers vouchers in posting order.
        r["journal_entries"].sort(key=lambda e: e["entered_at_utc"])
        for number, entry in enumerate(r["journal_entries"], start=1):
            entry["voucher_seq"] = str(number)
        r["receivable_balances"] = []
        for number, info in self.invoices.items():
            total, settled = info["total"], self.settled.get(number, 0)
            last = self.last_settled.get(number)
            r["receivable_balances"].append(
                {
                    "invoice_number": number,
                    "branch_code": info["branch"],
                    "buyer_party_code": info["customer"],
                    "issued_on": info["day"].isoformat(),
                    "due_on": (info["due"] or info["day"]).isoformat(),
                    "total": format_npr(total),
                    "settled": format_npr(settled),
                    "last_settled_on": last.isoformat() if last else "1000-01-01",
                    "open_state": str(int(total > settled)),
                }
            )
        cells: dict[tuple[str, str, str], list[int]] = defaultdict(lambda: [0, 0, 0])
        entries = {e["entry_id"]: e for e in r["journal_entries"]}
        for entry_id, account, debit, credit in self._line_amounts:
            entry = entries[entry_id]
            cell = cells[(entry["business_date_ad"][:7] + "-01", account, entry["branch_code"])]
            cell[0] += debit
            cell[1] += credit
            cell[2] += 1
        r["trial_balance_monthly"] = [
            {
                "month_start": m,
                "account_code": a,
                "branch_code": b,
                "debit": format_npr(d),
                "credit": format_npr(c),
                "line_count": str(n),
            }
            for (m, a, b), (d, c, n) in sorted(cells.items())
        ]
        days = sorted({e["business_date_ad"] for e in r["journal_entries"]})
        counts = defaultdict(int)
        for inv in r["sales_invoices"]:
            counts[inv["legal_date_ad"]] += 1
        r["daily_invoice_counts"] = [
            {
                "day": d,
                "invoices": str(counts[d]),
                "robust_z": "0.00",
                "harness_burst_day": str(int(dt.date.fromisoformat(d) in self.burst_days)),
            }
            for d in days
        ]
        ordered = sorted(self._events, key=lambda e: e["entered_at_utc"])
        events = pd.DataFrame(
            ordered,
            columns=[
                c
                for c in COLUMNS["audit_events"]
                if c not in ("tenant_sequence", "prior_chain_hash", "event_hash")
            ],
        )
        events.insert(0, "tenant_sequence", range(1, len(events) + 1))
        events["prior_chain_hash"] = chain.ZERO_HASH
        events["event_hash"] = ""
        events = chain.rechain(events, 0)
        events["tenant_sequence"] = events["tenant_sequence"].astype("str")
        r["audit_events"] = events.to_dict("records")

    def tables(self) -> dict[str, pd.DataFrame]:
        self._derived()
        out: dict[str, pd.DataFrame] = {}
        for name, columns in COLUMNS.items():
            raw = pd.DataFrame(self.rows.get(name, []), columns=columns, dtype="str")
            out[name] = type_table(SPECS[name], raw.fillna(""))
        return out


def standard_ledger(seed: int = 0, n_sales: int = 12, burst: bool = False) -> dict[str, pd.DataFrame]:
    """A small business across three BS months: purchases, cash / card / credit sales, receipts, a credit
    note, rent and electricity with payments, a goods payment and a transfer."""
    rng = np.random.default_rng(seed)
    d0 = dt.date(2026, 7, 17)
    burst_day = d0 + dt.timedelta(days=5)
    ml = MiniLedger(seed=seed, burst_days=(burst_day,) if burst else ())
    bills = []
    for branch, supplier in (("HO", "S0003"), ("PKR", "S0003"), ("BTL", "S0001")):
        lines = [(code, float(rng.integers(40, 80)), int(rng.integers(3_000, 200_000))) for code in ml.items]
        bills.append((branch, supplier, ml.purchase(d0, branch, supplier, lines)))
    ml.transfer(d0 + dt.timedelta(days=1), "MAIN", "SECONDARY", "HW-00001", 5.0)
    credit_invoices = []
    for i in range(n_sales):
        day = d0 + dt.timedelta(days=1 + int(i * 50 / n_sales))
        branch = ("HO", "PKR", "BTL")[i % 3]
        method = ("CASH", "TENDERED", "CREDIT")[i % 3]
        customer = "SYS-CUSTOMER" if method != "CREDIT" else f"C{1 + i % 6:05d}"
        codes = rng.choice(list(ml.items), size=int(rng.integers(1, 4)), replace=False)
        lines = [
            (
                str(c),
                float(rng.integers(1, 6))
                if ml.items[str(c)].unit == "EA"
                else round(float(rng.uniform(0.5, 5)), 2),
            )
            for c in codes
        ]
        number = ml.sale(day, branch, customer, lines, method)
        if method == "CREDIT":
            credit_invoices.append((day, number))
    for k, (day, number) in enumerate(credit_invoices):
        total = ml.invoices[number]["total"]
        if k == 0:
            ml.credit_note(day + dt.timedelta(days=2), number, 1, ml.invoices[number]["lines"][0][2] / 2)
            ml.receipt(day + dt.timedelta(days=5), number, total - ml.settled[number])
        elif k % 2 == 1:
            ml.receipt(day + dt.timedelta(days=3), number, total)
    for month_start in (dt.date(2026, 8, 1), dt.date(2026, 9, 1)):
        for branch in ("HO", "PKR"):
            rent = ml.expense(month_start, branch, "S0001", "6100", 9_000_000, taxable=False)
            power = ml.expense(month_start, branch, "S0002", "6200", 1_297_218, taxable=True)
            ml.supplier_payment(
                month_start + dt.timedelta(days=18), branch, "S0001", [("expense", rent)], rent=True
            )
            ml.supplier_payment(month_start + dt.timedelta(days=18), branch, "S0002", [("expense", power)])
    ml.supplier_payment(d0 + dt.timedelta(days=33), "HO", "S0003", [("bill", bills[0][2])])
    return ml.tables()
