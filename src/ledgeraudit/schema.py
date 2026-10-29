"""Column types, keys and referential integrity for the 32 export files (DATASET.md).

Money columns become int64 paisa. Empty strings stay empty in text columns, because the audit hash
is computed over the exported text. Dates and timestamps become datetime columns (timestamps in UTC).
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field

import pandas as pd
import pandera.pandas as pa
from pandas.api import types as ptypes


@dataclass(frozen=True)
class TableSpec:
    name: str
    key: tuple[str, ...]
    money: tuple[str, ...] = ()
    ints: tuple[str, ...] = ()
    nullable_ints: tuple[str, ...] = ()
    floats: tuple[str, ...] = ()
    dates: tuple[str, ...] = ()
    timestamps: tuple[str, ...] = ()
    flags: tuple[str, ...] = ()
    money_empty_as_zero: tuple[str, ...] = field(default=())


SPECS: dict[str, TableSpec] = {
    spec.name: spec
    for spec in [
        TableSpec("accounts", ("account_code",), flags=("posting_allowed",)),
        TableSpec("branches", ("branch_code",), flags=("is_head_office",)),
        TableSpec("warehouses", ("warehouse_code",)),
        TableSpec(
            "calendar",
            ("ad_date",),
            ints=("bs_year", "bs_month", "bs_day"),
            dates=("ad_date",),
            flags=("fiscal_year_start", "fiscal_year_end"),
        ),
        TableSpec("tax_categories", ("category_code",), ints=("rate_basis_points",)),
        TableSpec(
            "parties",
            ("party_code",),
            money=("credit_limit",),
            ints=("payment_terms_days",),
            timestamps=("created_at_utc",),
        ),
        TableSpec("items", ("item_code",), flags=("inventory_tracked",)),
        TableSpec(
            "item_prices",
            ("price_list_code", "item_code", "effective_from_utc"),
            money=("unit_price",),
            timestamps=("effective_from_utc", "effective_until_utc"),
        ),
        TableSpec(
            "daily_invoice_counts",
            ("day",),
            ints=("invoices",),
            floats=("robust_z",),
            dates=("day",),
            flags=("harness_burst_day",),
        ),
        TableSpec(
            "journal_entries",
            ("entry_id",),
            money=("debit_total", "credit_total"),
            ints=("voucher_seq", "bs_year", "bs_month", "bs_day", "line_count"),
            dates=("business_date_ad",),
            timestamps=("entered_at_utc",),
            flags=("harness_burst_day",),
        ),
        TableSpec("journal_lines", ("entry_id", "line_no"), money=("debit", "credit"), ints=("line_no",)),
        TableSpec(
            "trial_balance_monthly",
            ("month_start", "account_code", "branch_code"),
            money=("debit", "credit"),
            ints=("line_count",),
            dates=("month_start",),
        ),
        TableSpec(
            "sales_invoices",
            ("invoice_number",),
            money=(
                "total_sales",
                "discount",
                "taxable_sales_vat",
                "vat",
                "tax_exempted_sales",
                "export_sales",
                "excise",
                "total_amount",
            ),
            dates=("legal_date_ad", "payment_due_on"),
            timestamps=("created_at_utc", "prepared_at_utc", "issued_at_utc"),
            flags=("walk_in", "is_realtime_snapshot", "harness_burst_day"),
        ),
        TableSpec(
            "sales_invoice_lines",
            ("invoice_number", "line_no"),
            money=("unit_price", "gross", "discount", "taxable", "vat", "total"),
            ints=("line_no",),
            floats=("quantity",),
        ),
        TableSpec(
            "credit_notes",
            ("credit_note_number",),
            money=("total_sales", "taxable_sales_vat", "vat", "tax_exempted_sales", "total_amount"),
            dates=("legal_date_ad",),
            timestamps=("created_at_utc", "issued_at_utc"),
            flags=("harness_burst_day",),
        ),
        TableSpec(
            "credit_note_lines",
            ("credit_note_number", "line_no"),
            money=("taxable", "vat", "total"),
            ints=("line_no", "source_invoice_line_no"),
            floats=("quantity",),
        ),
        TableSpec("payments", ("payment_entry_id",), money=("amount",), timestamps=("booked_at_utc",)),
        TableSpec(
            "payment_allocations",
            ("payment_entry_id", "invoice_number"),
            money=("amount", "bank_charges", "exchange_difference"),
            timestamps=("created_at_utc",),
        ),
        TableSpec(
            "receivable_balances",
            ("invoice_number",),
            money=("total", "settled"),
            dates=("issued_on", "due_on", "last_settled_on"),
            flags=("open_state",),
        ),
        TableSpec(
            "customer_receipts",
            ("receipt_number",),
            money=("amount",),
            timestamps=("booked_at_utc", "created_at_utc"),
        ),
        TableSpec(
            "purchase_orders",
            ("purchase_order_id",),
            money=("subtotal", "tax", "total"),
            dates=("expected_on",),
            timestamps=("created_at_utc", "approved_at_utc"),
            flags=("approved_by_creator",),
        ),
        TableSpec(
            "purchase_order_lines",
            ("purchase_order_line_id",),
            money=("unit_cost", "subtotal", "tax", "total"),
            ints=("line_no",),
            floats=("quantity",),
        ),
        TableSpec(
            "goods_receipts",
            ("goods_receipt_id",),
            money=("total",),
            dates=("receipt_date",),
            timestamps=("created_at_utc",),
            flags=("harness_burst_day",),
        ),
        TableSpec(
            "goods_receipt_lines",
            ("goods_receipt_line_id",),
            money=("subtotal", "tax", "total"),
            ints=("line_no",),
            floats=("quantity", "billed_quantity"),
        ),
        TableSpec(
            "purchase_bills",
            ("bill_id",),
            money=("accrued_subtotal", "subtotal", "tax", "total"),
            dates=("invoice_date", "due_date"),
            timestamps=("created_at_utc",),
            flags=("harness_burst_day",),
        ),
        TableSpec(
            "purchase_bill_lines",
            ("bill_id", "line_no"),
            money=(
                "accrued_subtotal",
                "billed_subtotal",
                "expected_tax",
                "billed_tax",
                "billed_total",
                "claimable_tax",
            ),
            ints=("line_no",),
            floats=("quantity",),
        ),
        TableSpec(
            "purchase_expenses",
            ("expense_id",),
            money=("subtotal", "tax", "total", "claimable_tax"),
            dates=("expense_date", "due_date"),
            timestamps=("created_at_utc",),
        ),
        TableSpec(
            "supplier_payments",
            ("payment_id",),
            money=("amount", "contract_total", "withholding"),
            dates=("payment_date",),
            timestamps=("created_at_utc",),
        ),
        TableSpec(
            "supplier_payment_allocations",
            ("payment_id", "bill_id", "expense_id"),
            money=("payable_total", "amount", "withholding_base", "withholding"),
        ),
        TableSpec(
            "inventory_movements",
            ("movement_id",),
            money=("value_delta", "unit_cost"),
            nullable_ints=("invoice_line_no", "entry_line_no"),
            floats=("quantity",),
            dates=("business_date",),
            timestamps=("created_at_utc",),
            flags=("harness_burst_day",),
        ),
        TableSpec(
            "inventory_transfer_lines",
            ("transfer_number", "line_no"),
            money=("shipped_value", "unit_cost"),
            ints=("line_no",),
            floats=("quantity",),
            dates=("requested_on",),
            timestamps=("shipped_at_utc", "received_at_utc"),
        ),
        # Audit events stay as exported text (the hash covers the text); `entered_at` is a parsed copy
        # of `entered_at_utc` added at load.
        TableSpec(
            "audit_events", ("tenant_sequence",), ints=("tenant_sequence",), timestamps=("entered_at",)
        ),
    ]
}

TABLES: tuple[str, ...] = tuple(SPECS)


@dataclass(frozen=True)
class ForeignKey:
    child: str
    child_cols: tuple[str, ...]
    parent: str
    parent_cols: tuple[str, ...]
    allow_empty: bool = False


FOREIGN_KEYS: tuple[ForeignKey, ...] = (
    ForeignKey("warehouses", ("branch_code",), "branches", ("branch_code",)),
    ForeignKey("item_prices", ("item_code",), "items", ("item_code",)),
    ForeignKey("daily_invoice_counts", ("day",), "calendar", ("ad_date",)),
    ForeignKey("journal_entries", ("branch_code",), "branches", ("branch_code",)),
    ForeignKey("journal_entries", ("business_date_ad",), "calendar", ("ad_date",)),
    ForeignKey("journal_lines", ("entry_id",), "journal_entries", ("entry_id",)),
    ForeignKey("journal_lines", ("account_code",), "accounts", ("account_code",)),
    ForeignKey("trial_balance_monthly", ("account_code",), "accounts", ("account_code",)),
    ForeignKey("trial_balance_monthly", ("branch_code",), "branches", ("branch_code",)),
    ForeignKey("sales_invoices", ("entry_id",), "journal_entries", ("entry_id",)),
    ForeignKey("sales_invoices", ("buyer_party_code",), "parties", ("party_code",)),
    ForeignKey("sales_invoices", ("branch_code",), "branches", ("branch_code",)),
    ForeignKey("sales_invoice_lines", ("invoice_number",), "sales_invoices", ("invoice_number",)),
    ForeignKey("sales_invoice_lines", ("item_code",), "items", ("item_code",)),
    ForeignKey("credit_notes", ("source_invoice_number",), "sales_invoices", ("invoice_number",)),
    ForeignKey("credit_notes", ("entry_id",), "journal_entries", ("entry_id",)),
    ForeignKey("credit_note_lines", ("credit_note_number",), "credit_notes", ("credit_note_number",)),
    ForeignKey("payments", ("entry_id",), "journal_entries", ("entry_id",)),
    ForeignKey("payment_allocations", ("payment_entry_id",), "payments", ("payment_entry_id",)),
    ForeignKey("payment_allocations", ("invoice_number",), "sales_invoices", ("invoice_number",)),
    ForeignKey("receivable_balances", ("invoice_number",), "sales_invoices", ("invoice_number",)),
    ForeignKey("customer_receipts", ("entry_id",), "journal_entries", ("entry_id",)),
    ForeignKey("customer_receipts", ("customer_party_code",), "parties", ("party_code",)),
    ForeignKey("purchase_orders", ("supplier_party_code",), "parties", ("party_code",)),
    ForeignKey("purchase_order_lines", ("purchase_order_id",), "purchase_orders", ("purchase_order_id",)),
    ForeignKey("purchase_order_lines", ("item_code",), "items", ("item_code",)),
    ForeignKey("goods_receipts", ("purchase_order_id",), "purchase_orders", ("purchase_order_id",)),
    ForeignKey("goods_receipts", ("entry_id",), "journal_entries", ("entry_id",)),
    ForeignKey("goods_receipts", ("warehouse_code",), "warehouses", ("warehouse_code",)),
    ForeignKey("goods_receipt_lines", ("goods_receipt_id",), "goods_receipts", ("goods_receipt_id",)),
    ForeignKey(
        "goods_receipt_lines",
        ("purchase_order_line_id",),
        "purchase_order_lines",
        ("purchase_order_line_id",),
    ),
    ForeignKey("purchase_bills", ("entry_id",), "journal_entries", ("entry_id",)),
    ForeignKey("purchase_bills", ("supplier_party_code",), "parties", ("party_code",)),
    ForeignKey("purchase_bill_lines", ("bill_id",), "purchase_bills", ("bill_id",)),
    ForeignKey(
        "purchase_bill_lines", ("goods_receipt_line_id",), "goods_receipt_lines", ("goods_receipt_line_id",)
    ),
    ForeignKey("purchase_expenses", ("entry_id",), "journal_entries", ("entry_id",)),
    ForeignKey("purchase_expenses", ("expense_account_code",), "accounts", ("account_code",)),
    ForeignKey("supplier_payments", ("entry_id",), "journal_entries", ("entry_id",)),
    ForeignKey("supplier_payment_allocations", ("payment_id",), "supplier_payments", ("payment_id",)),
    ForeignKey(
        "supplier_payment_allocations", ("bill_id",), "purchase_bills", ("bill_id",), allow_empty=True
    ),
    ForeignKey(
        "supplier_payment_allocations",
        ("expense_id",),
        "purchase_expenses",
        ("expense_id",),
        allow_empty=True,
    ),
    ForeignKey("inventory_movements", ("item_code",), "items", ("item_code",)),
    ForeignKey("inventory_movements", ("warehouse_code",), "warehouses", ("warehouse_code",)),
    ForeignKey("inventory_movements", ("entry_id",), "journal_entries", ("entry_id",), allow_empty=True),
    ForeignKey(
        "inventory_movements", ("invoice_number",), "sales_invoices", ("invoice_number",), allow_empty=True
    ),
    ForeignKey("inventory_transfer_lines", ("item_code",), "items", ("item_code",)),
)


class SchemaViolationError(ValueError):
    pass


def _check(fn: Callable[[pd.Series], bool], name: str) -> pa.Check:
    return pa.Check(fn, name=name, element_wise=False)


def _is_date(series: pd.Series) -> bool:
    return bool(ptypes.is_datetime64_any_dtype(series)) and getattr(series.dt, "tz", None) is None


def _is_utc(series: pd.Series) -> bool:
    return bool(ptypes.is_datetime64_any_dtype(series)) and str(getattr(series.dt, "tz", "")) == "UTC"


def _is_text(series: pd.Series) -> bool:
    return bool(ptypes.is_string_dtype(series))


def pandera_schema(spec: TableSpec, columns: list[str]) -> pa.DataFrameSchema:
    """Type and key checks for one table; text columns are every column not typed otherwise."""
    typed = (
        set(spec.money)
        | set(spec.ints)
        | set(spec.nullable_ints)
        | set(spec.floats)
        | set(spec.dates)
        | set(spec.timestamps)
        | set(spec.flags)
    )
    cols: dict[str, pa.Column] = {}
    for name in columns:
        if name in spec.money or name in spec.ints:
            cols[name] = pa.Column("int64", nullable=False)
        elif name in spec.nullable_ints:
            cols[name] = pa.Column("Int64", nullable=True)
        elif name in spec.floats:
            cols[name] = pa.Column("float64", nullable=False)
        elif name in spec.flags:
            cols[name] = pa.Column("bool", nullable=False)
        elif name in spec.dates:
            cols[name] = pa.Column(checks=_check(_is_date, "naive date"), nullable=True)
        elif name in spec.timestamps:
            cols[name] = pa.Column(checks=_check(_is_utc, "UTC timestamp"), nullable=True)
        elif name not in typed:
            cols[name] = pa.Column(checks=_check(_is_text, "text"), nullable=True)
    if len(spec.key) == 1:
        cols[spec.key[0]].unique = True
        cols[spec.key[0]].nullable = False
        return pa.DataFrameSchema(cols, strict=False)
    return pa.DataFrameSchema(cols, strict=False, unique=list(spec.key))


def validate_table(name: str, frame: pd.DataFrame) -> None:
    spec = SPECS[name]
    missing = [c for c in spec.key if c not in frame.columns]
    if missing:
        raise SchemaViolationError(f"{name}: key columns missing: {missing}")
    try:
        pandera_schema(spec, list(frame.columns)).validate(frame, lazy=True)
    except pa.errors.SchemaErrors as exc:
        raise SchemaViolationError(f"{name}: {exc.failure_cases.head(10).to_string()}") from exc


def referential_violations(tables: dict[str, pd.DataFrame]) -> list[str]:
    """Foreign keys whose child values do not exist in the parent table."""
    problems: list[str] = []
    for fk in FOREIGN_KEYS:
        child = tables[fk.child][list(fk.child_cols)]
        if fk.allow_empty:
            child = child[(child != "").all(axis=1)]
        parent = tables[fk.parent][list(fk.parent_cols)].drop_duplicates()
        parent.columns = list(fk.child_cols)
        merged = child.merge(parent, on=list(fk.child_cols), how="left", indicator=True)
        orphans = int((merged["_merge"] == "left_only").sum())
        if orphans:
            problems.append(
                f"{fk.child}.{','.join(fk.child_cols)} -> {fk.parent}: {orphans} values without a parent"
            )
    return problems


def validate_all(tables: dict[str, pd.DataFrame]) -> None:
    for name in TABLES:
        validate_table(name, tables[name])
    problems = referential_violations(tables)
    if problems:
        raise SchemaViolationError("referential integrity: " + "; ".join(problems))
