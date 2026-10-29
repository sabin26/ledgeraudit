"""VAT, numbering and credit notes: L1-VAT-01..08, L1-NUM-01, L1-CN-01."""

from __future__ import annotations

import itertools

import numpy as np
import pandas as pd

from ledgeraudit.layer1.base import LedgerView, Outcome, evidence_from, no_rows
from ledgeraudit.money import apply_rate
from ledgeraudit.registry import Rule


def _concat(parts: list[pd.DataFrame]) -> pd.DataFrame:
    parts = [p for p in parts if not p.empty]
    return pd.concat(parts, ignore_index=True) if parts else no_rows()


def vat01_rate(view: LedgerView, rule: Rule) -> Outcome:
    rate, tol = int(rule.params()["rate_bp"]), int(rule.params()["tolerance_paisa"])
    lines = view.invoice_lines
    taxable_lines = lines[lines["tax_category_code"] == "VAT13"]
    gap = (taxable_lines["vat"] - apply_rate(taxable_lines["taxable"], rate)).abs()
    bad_l = taxable_lines[gap > tol].assign(
        expected_vat=apply_rate(taxable_lines.loc[gap > tol, "taxable"], rate)
    )
    inv = view.t["sales_invoices"]
    gap_h = (inv["vat"] - apply_rate(inv["taxable_sales_vat"], rate)).abs()
    bad_h = inv[gap_h > tol].assign(expected_vat=apply_rate(inv.loc[gap_h > tol, "taxable_sales_vat"], rate))
    parts = [
        pd.DataFrame(
            {
                "entity_id": bad_l["invoice_number"] + "#" + bad_l["line_no"].astype("str"),
                "entity_type": "invoice_line",
                "entry_id": bad_l["entry_id"],
                "document_ref": bad_l["invoice_number"],
                "expected": "VAT "
                + bad_l["expected_vat"].astype("str")
                + " paisa (13 % of "
                + bad_l["taxable"].astype("str")
                + ")",
                "observed": "VAT " + bad_l["vat"].astype("str") + " paisa",
                "amount_paisa": (bad_l["vat"] - bad_l["expected_vat"]).abs(),
                "evidence": evidence_from(bad_l, ["taxable", "vat", "expected_vat"]),
            }
        ),
        pd.DataFrame(
            {
                "entity_id": bad_h["invoice_number"],
                "entity_type": "invoice",
                "entry_id": bad_h["entry_id"],
                "document_ref": bad_h["invoice_number"],
                "expected": "VAT "
                + bad_h["expected_vat"].astype("str")
                + " paisa (13 % of "
                + bad_h["taxable_sales_vat"].astype("str")
                + ")",
                "observed": "VAT " + bad_h["vat"].astype("str") + " paisa",
                "amount_paisa": (bad_h["vat"] - bad_h["expected_vat"]).abs(),
                "evidence": evidence_from(bad_h, ["taxable_sales_vat", "vat", "expected_vat"]),
            }
        ),
    ]
    return Outcome(_concat(parts), len(taxable_lines) + len(inv))


def vat02_arithmetic(view: LedgerView, rule: Rule) -> Outcome:
    inv = view.t["sales_invoices"].set_index("invoice_number")
    lines = view.t["sales_invoice_lines"]
    sums = (
        lines.groupby("invoice_number")[["taxable", "vat", "total", "discount", "gross"]]
        .sum()
        .reindex(inv.index)
        .fillna(0)
    )
    checks = {
        "lines' taxable = header taxable + exempt": sums["taxable"]
        != inv["taxable_sales_vat"] + inv["tax_exempted_sales"],
        "lines' VAT = header VAT": sums["vat"] != inv["vat"],
        "lines' total = header total": sums["total"] != inv["total_amount"],
        "lines' discount = header discount": sums["discount"] != inv["discount"],
        "total = taxable + VAT + exempt": inv["total_amount"]
        != inv["taxable_sales_vat"] + inv["vat"] + inv["tax_exempted_sales"],
        "total sales = total amount": inv["total_sales"] != inv["total_amount"],
    }
    parts = []
    for text, mask in checks.items():
        bad = inv[mask.to_numpy()].reset_index()
        if bad.empty:
            continue
        parts.append(
            pd.DataFrame(
                {
                    "entity_id": bad["invoice_number"],
                    "entity_type": "invoice",
                    "entry_id": bad["entry_id"],
                    "document_ref": bad["invoice_number"],
                    "expected": text,
                    "observed": "differs",
                    "amount_paisa": bad["total_amount"],
                    "evidence": evidence_from(
                        bad, ["taxable_sales_vat", "tax_exempted_sales", "vat", "total_amount", "discount"]
                    ),
                }
            )
        )
    lv = view.invoice_lines
    gross_gap = (lv["gross"] - np.round(lv["quantity"] * lv["unit_price"])).abs()
    line_checks = {
        "line taxable = gross - discount": lv["taxable"] != lv["gross"] - lv["discount"],
        "line total = taxable + VAT": lv["total"] != lv["taxable"] + lv["vat"],
        "line gross = quantity x unit price (±1 paisa)": gross_gap > 1,
    }
    for text, mask in line_checks.items():
        bad = lv[mask]
        if bad.empty:
            continue
        parts.append(
            pd.DataFrame(
                {
                    "entity_id": bad["invoice_number"] + "#" + bad["line_no"].astype("str"),
                    "entity_type": "invoice_line",
                    "entry_id": bad["entry_id"],
                    "document_ref": bad["invoice_number"],
                    "expected": text,
                    "observed": "differs",
                    "amount_paisa": bad["total"],
                    "evidence": evidence_from(
                        bad, ["quantity", "unit_price", "gross", "discount", "taxable", "vat", "total"]
                    ),
                }
            )
        )
    return Outcome(_concat(parts), len(inv) + len(lv))


def vat03_exempt(view: LedgerView, rule: Rule) -> Outcome:
    lv = view.invoice_lines
    items = view.t["items"].set_index("item_code")["tax_category_code"]
    master = lv["item_code"].map(items).fillna("")
    exempt_with_vat = (lv["tax_category_code"] == "EXEMPT") & (lv["vat"] != 0)
    taxable_without = (lv["tax_category_code"] == "VAT13") & (lv["vat"] <= 0)
    wrong_category = master != lv["tax_category_code"]
    parts = []
    for text, mask, observed in (
        ("no VAT on an EXEMPT line", exempt_with_vat, "VAT " + lv["vat"].astype("str") + " paisa"),
        ("VAT on a VAT13 line", taxable_without, pd.Series("no VAT", index=lv.index)),
        (
            "line tax category = the item's tax category",
            wrong_category,
            lv["tax_category_code"] + " vs item " + master,
        ),
    ):
        bad = lv[mask]
        if bad.empty:
            continue
        parts.append(
            pd.DataFrame(
                {
                    "entity_id": bad["invoice_number"] + "#" + bad["line_no"].astype("str"),
                    "entity_type": "invoice_line",
                    "entry_id": bad["entry_id"],
                    "document_ref": bad["invoice_number"],
                    "expected": text,
                    "observed": observed[mask],
                    "amount_paisa": bad["vat"].abs(),
                    "evidence": evidence_from(bad, ["item_code", "tax_category_code", "taxable", "vat"]),
                }
            )
        )
    return Outcome(_concat(parts), len(lv))


def vat04_ledger_register(view: LedgerView, rule: Rule) -> Outcome:
    """Per-entry drill-down of 'ledger 2100 = register VAT - credit-note VAT', then the per-period totals."""
    ledger = -view.account_net("2100")  # credit balance
    inv = view.t["sales_invoices"][["invoice_number", "entry_id", "vat"]].rename(
        columns={"invoice_number": "doc"}
    )
    cn = view.t["credit_notes"][["credit_note_number", "entry_id", "vat"]].rename(
        columns={"credit_note_number": "doc"}
    )
    cn = cn.assign(vat=-cn["vat"])
    register = pd.concat([inv, cn], ignore_index=True)
    expected = register.groupby("entry_id")["vat"].sum()
    frame = (
        pd.DataFrame({"ledger": ledger}).join(expected.rename("register"), how="left").fillna({"register": 0})
    )
    frame["register"] = frame["register"].astype("int64")
    docs = register.groupby("entry_id")["doc"].first()
    bad = frame[frame["ledger"] != frame["register"]].reset_index()
    parts = []
    if not bad.empty:
        parts.append(
            pd.DataFrame(
                {
                    "entity_id": bad["entry_id"],
                    "entity_type": "journal_entry",
                    "entry_id": bad["entry_id"],
                    "document_ref": bad["entry_id"].map(docs).fillna(""),
                    "expected": "2100 posting = register VAT " + bad["register"].astype("str") + " paisa",
                    "observed": "2100 posting " + bad["ledger"].astype("str") + " paisa",
                    "amount_paisa": (bad["ledger"] - bad["register"]).abs(),
                    "evidence": evidence_from(bad, ["ledger", "register"]),
                }
            )
        )
    period = view.entries.set_index("entry_id")["bs_period"]
    by_period = (
        frame.assign(bs_period=period.reindex(frame.index).to_numpy())
        .groupby("bs_period")[["ledger", "register"]]
        .sum()
    )
    bad_p = by_period[by_period["ledger"] != by_period["register"]].reset_index()
    if not bad_p.empty:
        parts.append(
            pd.DataFrame(
                {
                    "entity_id": bad_p["bs_period"],
                    "entity_type": "vat_period",
                    "entry_id": "",
                    "bs_period": bad_p["bs_period"],
                    "expected": "ledger 2100 = register VAT - credit-note VAT: "
                    + bad_p["register"].astype("str")
                    + " paisa",
                    "observed": "ledger " + bad_p["ledger"].astype("str") + " paisa",
                    "amount_paisa": (bad_p["ledger"] - bad_p["register"]).abs(),
                    "evidence": evidence_from(bad_p, ["ledger", "register"]),
                }
            )
        )
    return Outcome(_concat(parts), len(frame) + len(by_period))


def vat05_input(view: LedgerView, rule: Rule) -> Outcome:
    t = view.t
    input_vat = view.account_net("1210")
    bills = t["purchase_bills"].set_index("bill_id")
    bl = t["purchase_bill_lines"]
    claim = bl.groupby("bill_id")["claimable_tax"].sum().reindex(bills.index, fill_value=0)
    parts = []

    def emit(
        frame: pd.DataFrame,
        entity_type: str,
        id_col: str,
        text: str | pd.Series,
        observed: str | pd.Series,
        amount: pd.Series,
    ) -> None:
        if frame.empty:
            return
        parts.append(
            pd.DataFrame(
                {
                    "entity_id": frame[id_col],
                    "entity_type": entity_type,
                    "entry_id": frame["entry_id"],
                    "document_ref": frame[id_col],
                    "expected": text,
                    "observed": observed,
                    "amount_paisa": amount,
                    "evidence": evidence_from(
                        frame,
                        [
                            c
                            for c in ("supplier_party_code", "supplier_pan_token", "tax", "claimable")
                            if c in frame
                        ],
                    ),
                }
            )
        )

    b = bills.reset_index().assign(
        claimable=claim.to_numpy(), posted=input_vat.reindex(bills["entry_id"]).to_numpy()
    )
    no_pan = b[(b["supplier_pan_token"] == "") & (b["posted"] > 0)]
    emit(
        no_pan,
        "purchase_bill",
        "bill_id",
        "input VAT claimed only with the supplier's PAN",
        "no supplier PAN; input VAT " + no_pan["posted"].astype("str") + " paisa",
        no_pan["posted"],
    )
    mismatch = b[b["posted"] != b["claimable"]]
    emit(
        mismatch,
        "purchase_bill",
        "bill_id",
        "1210 posting = claimable tax " + mismatch["claimable"].astype("str"),
        "1210 posting " + mismatch["posted"].astype("str"),
        (mismatch["posted"] - mismatch["claimable"]).abs(),
    )
    line_bad = bl[
        (bl["billed_tax"] != bl["expected_tax"])
        | ((bl["tax_classification"] == "EXEMPT") & (bl["claimable_tax"] != 0))
        | (bl["claimable_tax"] > bl["billed_tax"])
    ]
    if not line_bad.empty:
        lb = line_bad.merge(bills[["entry_id"]], left_on="bill_id", right_index=True)
        parts.append(
            pd.DataFrame(
                {
                    "entity_id": lb["bill_id"] + "#" + lb["line_no"].astype("str"),
                    "entity_type": "purchase_bill_line",
                    "entry_id": lb["entry_id"],
                    "document_ref": lb["bill_id"],
                    "expected": "billed tax = expected tax; no claim on EXEMPT lines",
                    "observed": lb["tax_classification"]
                    + ": billed "
                    + lb["billed_tax"].astype("str")
                    + ", expected "
                    + lb["expected_tax"].astype("str")
                    + ", claimed "
                    + lb["claimable_tax"].astype("str"),
                    "amount_paisa": lb["claimable_tax"],
                    "evidence": evidence_from(
                        lb, ["tax_classification", "expected_tax", "billed_tax", "claimable_tax"]
                    ),
                }
            )
        )
    ex = t["purchase_expenses"].assign(
        posted=lambda d: input_vat.reindex(d["entry_id"]).to_numpy(), claimable=lambda d: d["claimable_tax"]
    )
    ex_no_pan = ex[(ex["supplier_pan_token"] == "") & (ex["posted"] > 0)]
    emit(
        ex_no_pan,
        "purchase_expense",
        "expense_id",
        "input VAT claimed only with the supplier's PAN",
        "no supplier PAN; input VAT " + ex_no_pan["posted"].astype("str"),
        ex_no_pan["posted"],
    )
    ex_bad = ex[
        (ex["posted"] != ex["claimable_tax"]) | ((ex["tax_classification"] == "EXEMPT") & (ex["posted"] != 0))
    ]
    emit(
        ex_bad,
        "purchase_expense",
        "expense_id",
        "1210 posting = claimable tax; none on EXEMPT expenses",
        ex_bad["tax_classification"] + ": 1210 posting " + ex_bad["posted"].astype("str"),
        ex_bad["posted"].abs(),
    )
    documented = set(bills["entry_id"]) | set(t["purchase_expenses"]["entry_id"])
    orphan = input_vat[(input_vat != 0) & ~input_vat.index.isin(documented)].rename("posted").reset_index()
    if not orphan.empty:
        parts.append(
            pd.DataFrame(
                {
                    "entity_id": orphan["entry_id"],
                    "entity_type": "journal_entry",
                    "entry_id": orphan["entry_id"],
                    "expected": "input VAT only from a supplier bill or expense",
                    "observed": "1210 posting "
                    + orphan["posted"].astype("str")
                    + " with no purchase document",
                    "amount_paisa": orphan["posted"].abs(),
                    "evidence": evidence_from(orphan, ["posted"]),
                }
            )
        )
    return Outcome(_concat(parts), len(bills) + len(bl) + len(ex))


def vat06_buyer_pan(view: LedgerView, rule: Rule) -> Outcome:
    inv = view.t["sales_invoices"]
    parties = view.t["parties"].set_index("party_code")["vat_registration"]
    registered = (inv["buyer_vat_registration"] == "VAT_REGISTERED") | (
        inv["buyer_party_code"].map(parties) == "VAT_REGISTERED"
    )
    bad = inv[registered & (inv["buyer_pan_token"] == "")]
    if bad.empty:
        return Outcome(no_rows(), int(registered.sum()))
    rows = pd.DataFrame(
        {
            "entity_id": bad["invoice_number"],
            "entity_type": "invoice",
            "entry_id": bad["entry_id"],
            "document_ref": bad["invoice_number"],
            "expected": "buyer PAN on an invoice to a VAT-registered buyer",
            "observed": "buyer " + bad["buyer_party_code"] + " registered, PAN missing",
            "amount_paisa": bad["total_amount"],
            "evidence": evidence_from(bad, ["buyer_party_code", "buyer_vat_registration", "buyer_pan_token"]),
        }
    )
    return Outcome(rows, int(registered.sum()))


def vat07_abbreviated(view: LedgerView, rule: Rule) -> Outcome:
    inv = view.t["sales_invoices"]
    abbreviated = inv[inv["document_kind"].str.contains("ABBREVIATED", na=False)]
    limit = int(rule.params()["limit_paisa"])
    bad = abbreviated[abbreviated["taxable_sales_vat"] + abbreviated["tax_exempted_sales"] > limit]
    if bad.empty:
        return Outcome(no_rows(), len(abbreviated), note="no abbreviated invoices in the data")
    rows = pd.DataFrame(
        {
            "entity_id": bad["invoice_number"],
            "entity_type": "invoice",
            "entry_id": bad["entry_id"],
            "document_ref": bad["invoice_number"],
            "expected": f"abbreviated invoice <= {limit} paisa",
            "observed": (bad["taxable_sales_vat"] + bad["tax_exempted_sales"]).astype("str") + " paisa",
            "amount_paisa": bad["total_amount"],
            "evidence": evidence_from(bad, ["document_kind", "total_amount"]),
        }
    )
    return Outcome(rows, len(abbreviated))


def vat08_electricity(view: LedgerView, rule: Rule) -> Outcome:
    account, reduced = str(rule.params()["account"]), int(rule.params()["reduced_rate_bp"])
    ex = view.t["purchase_expenses"]
    power = ex[(ex["expense_account_code"] == account) & (ex["tax"] > 0)]
    bad = power[(power["tax"] - apply_rate(power["subtotal"], reduced)).abs() > 1].assign(
        reduced_tax=lambda d: apply_rate(d["subtotal"], reduced)
    )
    if bad.empty:
        return Outcome(no_rows(), len(power))
    rows = pd.DataFrame(
        {
            "entity_id": bad["expense_id"],
            "entity_type": "purchase_expense",
            "entry_id": bad["entry_id"],
            "document_ref": bad["supplier_invoice_number"],
            "expected": "VAT at 5 % if s.7(1B) applies: " + bad["reduced_tax"].astype("str") + " paisa",
            "observed": "VAT " + bad["tax"].astype("str") + " paisa (13 %)",
            "amount_paisa": bad["tax"] - bad["reduced_tax"],
            "evidence": evidence_from(bad, ["subtotal", "tax", "reduced_tax"]),
        }
    )
    return Outcome(rows, len(power))


def series_numbers(numbers: pd.Series) -> pd.DataFrame:
    parts = numbers.str.extract(r"^(.*?)(\d+)$")
    return pd.DataFrame(
        {"series": parts[0].fillna(""), "seq": pd.to_numeric(parts[1]).astype("Int64")}, index=numbers.index
    )


def _numbering(docs: pd.DataFrame, number_col: str, entity_type: str) -> list[pd.DataFrame]:
    parsed = series_numbers(docs[number_col])
    frame = docs.assign(series=parsed["series"], seq=parsed["seq"])
    parts: list[pd.DataFrame] = []
    dup = frame[frame.duplicated(number_col, keep=False)]
    if not dup.empty:
        parts.append(
            pd.DataFrame(
                {
                    "entity_id": dup[number_col] + "@" + dup["entry_id"],
                    "entity_type": entity_type,
                    "entry_id": dup["entry_id"],
                    "document_ref": dup[number_col],
                    "expected": "unique number",
                    "observed": "number used more than once",
                    "evidence": evidence_from(dup, [number_col, "series"]),
                }
            )
        )
    for series, group in frame.groupby("series"):
        seqs = np.sort(group["seq"].dropna().unique().astype("int64"))
        # Each series starts at 1 in the fiscal year (procedure cl. 6.2(kha)-(ga)), hence the virtual 0.
        chain = np.concatenate([[0], seqs])
        for prev, nxt in itertools.pairwise(chain):
            if nxt == prev + 1:
                continue
            after = group[group["seq"] == nxt]
            parts.append(
                pd.DataFrame(
                    {
                        "entity_id": after[number_col],
                        "entity_type": entity_type,
                        "entry_id": after["entry_id"],
                        "document_ref": after[number_col],
                        "expected": f"{series}{int(prev) + 1} next in sequence",
                        "observed": f"{int(nxt - prev - 1)} number(s) missing before {series}{int(nxt)}",
                        "evidence": [{"series": series, "previous": int(prev), "next": int(nxt)}]
                        * len(after),
                    }
                )
            )
    return parts


def num01_numbering(view: LedgerView, rule: Rule) -> Outcome:
    inv = view.t["sales_invoices"][["invoice_number", "entry_id"]]
    cn = view.t["credit_notes"][["credit_note_number", "entry_id"]]
    parts = _numbering(inv, "invoice_number", "invoice") + _numbering(cn, "credit_note_number", "credit_note")
    return Outcome(_concat(parts), len(inv) + len(cn))


def cn01_credit_notes(view: LedgerView, rule: Rule) -> Outcome:
    rate, tol = int(rule.params()["rate_bp"]), int(rule.params()["tolerance_paisa"])
    cn = view.t["credit_notes"]
    inv = view.t["sales_invoices"].set_index("invoice_number")
    lines = view.t["credit_note_lines"].merge(
        cn[["credit_note_number", "source_invoice_number", "entry_id", "legal_date_ad"]],
        on="credit_note_number",
        how="left",
    )
    parts = []

    def emit(
        frame: pd.DataFrame,
        text: str,
        observed: str | pd.Series,
        amount: pd.Series,
        entity_type: str = "credit_note",
    ) -> None:
        if frame.empty:
            return
        parts.append(
            pd.DataFrame(
                {
                    "entity_id": frame["credit_note_number"],
                    "entity_type": entity_type,
                    "entry_id": frame["entry_id"],
                    "document_ref": frame["credit_note_number"],
                    "expected": text,
                    "observed": observed,
                    "amount_paisa": amount,
                    "evidence": evidence_from(
                        frame,
                        [
                            c
                            for c in ("source_invoice_number", "legal_date_ad", "quantity", "taxable", "vat")
                            if c in frame
                        ],
                    ),
                }
            )
        )

    missing = cn[~cn["source_invoice_number"].isin(inv.index)]
    emit(
        missing,
        "source invoice exists",
        "source " + missing["source_invoice_number"] + " not found",
        missing["total_amount"],
    )
    known = cn[cn["source_invoice_number"].isin(inv.index)]
    inv_date = inv.loc[known["source_invoice_number"], "legal_date_ad"].to_numpy()
    early = known[known["legal_date_ad"].to_numpy() < inv_date]
    emit(
        early,
        "dated on or after its invoice",
        "credit note before invoice " + early["source_invoice_number"],
        early["total_amount"],
    )
    il = view.t["sales_invoice_lines"][
        ["invoice_number", "line_no", "item_code", "quantity", "taxable", "tax_category_code"]
    ]
    joined = lines.merge(
        il,
        left_on=["source_invoice_number", "source_invoice_line_no"],
        right_on=["invoice_number", "line_no"],
        how="left",
        suffixes=("", "_inv"),
    )
    no_line = joined[joined["quantity_inv"].isna() & joined["source_invoice_number"].isin(inv.index)]
    emit(
        no_line,
        "returned line exists on the invoice",
        "line " + no_line["source_invoice_line_no"].astype("str") + " missing",
        no_line["total"],
        "credit_note_line",
    )
    matched = joined[joined["quantity_inv"].notna()].copy()
    returned = matched.groupby(["source_invoice_number", "source_invoice_line_no"])["quantity"].transform(
        "sum"
    )
    over = matched[
        (returned > matched["quantity_inv"] + 1e-9) | (matched["item_code"] != matched["item_code_inv"])
    ]
    emit(
        over,
        "returned quantity <= invoiced quantity, same item",
        "returned " + returned[over.index].astype("str") + " of " + over["quantity_inv"].astype("str"),
        over["total"],
        "credit_note_line",
    )
    proportional = np.round(matched["taxable_inv"] * matched["quantity"] / matched["quantity_inv"])
    excess = matched[(matched["taxable"] - proportional) > tol]
    emit(
        excess,
        "credit value <= the invoice line's value for the quantity returned",
        "credit "
        + excess["taxable"].astype("str")
        + " vs "
        + proportional[excess.index].astype("int64").astype("str"),
        excess["taxable"] - proportional[excess.index].astype("int64"),
        "credit_note_line",
    )
    vat13 = matched[matched["tax_category_code"] == "VAT13"]
    vat_bad = vat13[(vat13["vat"] - apply_rate(vat13["taxable"], rate)).abs() > tol]
    emit(
        vat_bad,
        "VAT reversal = 13 % of the returned taxable value",
        "VAT " + vat_bad["vat"].astype("str") + " on " + vat_bad["taxable"].astype("str"),
        vat_bad["vat"],
        "credit_note_line",
    )
    exempt = matched[(matched["tax_category_code"] == "EXEMPT") & (matched["vat"] != 0)]
    emit(
        exempt,
        "no VAT reversal on an EXEMPT line",
        "VAT " + exempt["vat"].astype("str"),
        exempt["vat"],
        "credit_note_line",
    )
    sums = view.t["credit_note_lines"].groupby("credit_note_number")[["taxable", "vat", "total"]].sum()
    head = cn.set_index("credit_note_number")
    sums = sums.reindex(head.index).fillna(0)
    head_bad = head[
        (sums["vat"] != head["vat"])
        | (sums["total"] != head["total_amount"])
        | (head["total_amount"] != head["taxable_sales_vat"] + head["vat"] + head["tax_exempted_sales"])
    ].reset_index()
    emit(
        head_bad,
        "credit-note lines sum to the header; total = taxable + VAT + exempt",
        "differs",
        head_bad["total_amount"],
    )
    return Outcome(_concat(parts), len(cn) + len(lines))
