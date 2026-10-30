"""Entry-level features (point in time).

Rolling windows look backwards only; item medians, historical costs and account-pair rarities come from the
train world. Burst days are missing, not zero activity: windows are computed over the clean population and
carry an indicator when they overlap a burst day. Hour of day is excluded (a simulator artefact), and so is
anything that encodes the injection mechanism. Layer 1 / Layer 2 flags are separate columns used only by the
integrated model.
"""

from __future__ import annotations

import json
from dataclasses import dataclass

import numpy as np
import pandas as pd

from ledgeraudit import calendar
from ledgeraudit.layer2.analytics import entry_pairs

Tables = dict[str, pd.DataFrame]
ACCOUNT_PREFIX = "acct_"
FLAG_PREFIX = "flag_"
KIND_PREFIX = "kind_"
DECISION_L1 = ("critical", "high")


@dataclass
class FeatureReference:
    """Train-world statistics applied unchanged to every world."""

    median_qty: dict[tuple[str, bool], float]
    item_cost: dict[str, float]
    pair_share: dict[str, float]
    accounts: list[str]
    kinds: list[str]


def build_reference(train_world: Tables, train_entries: set[str]) -> FeatureReference:
    inv = train_world["sales_invoices"]
    inv = inv[inv["entry_id"].isin(train_entries)]
    il = train_world["sales_invoice_lines"].merge(inv[["invoice_number", "walk_in"]], on="invoice_number")
    medians = il.groupby(["item_code", "walk_in"])["quantity"].median()
    median_qty = {
        (str(k[0]), bool(k[1])): float(v) for k, v in zip(medians.index.tolist(), medians.tolist(), strict=True)
    }
    gr = train_world["goods_receipts"]
    gr = gr[gr["entry_id"].isin(train_entries)]
    lines = train_world["goods_receipt_lines"][
        train_world["goods_receipt_lines"]["goods_receipt_id"].isin(gr["goods_receipt_id"])
    ].merge(
        train_world["purchase_order_lines"][["purchase_order_line_id", "item_code", "unit_cost"]],
        on="purchase_order_line_id",
    )
    cost = lines.groupby("item_code")["unit_cost"].mean()
    jl = train_world["journal_lines"]
    jl = jl[jl["entry_id"].isin(train_entries)]
    pairs = entry_pairs(jl).drop_duplicates()
    counts = pairs.groupby("pair")["entry_id"].nunique()
    share = {str(k): float(v) / max(len(train_entries), 1) for k, v in counts.items()}
    accounts = sorted(set(jl["account_code"]))
    kinds = sorted(
        set(
            train_world["journal_entries"].loc[
                train_world["journal_entries"]["entry_id"].isin(train_entries), "document_kind"
            ]
        )
    )
    return FeatureReference(median_qty, {str(k): float(v) for k, v in cost.items()}, share, accounts, kinds)


def _rolling_party(
    events: pd.DataFrame, entries: pd.DataFrame, burst_days: set[pd.Timestamp], prefix: str
) -> pd.DataFrame:
    """Per entry: the party's count and amount in the previous 7 and 30 days, days since its last activity,
    and whether each window overlaps a burst day (the window is then partly unobserved)."""
    out = pd.DataFrame(index=entries.index)
    if events.empty:
        for col in ("count_7", "amount_7", "count_30", "amount_30", "days_since_prev"):
            out[f"{prefix}_{col}"] = np.nan
        return out
    events = events.sort_values(["party", "date"], kind="stable")
    rows = []
    for _, group in events.groupby("party", sort=False):
        dates = group["date"].to_numpy(dtype="datetime64[D]")
        amounts = group["amount"].to_numpy(dtype="float64")
        cum = np.concatenate([[0.0], np.cumsum(amounts)])
        for i, entry in enumerate(group["entry_id"]):
            d = dates[i]
            lo7 = np.searchsorted(dates, d - np.timedelta64(7, "D"), side="left")
            lo30 = np.searchsorted(dates, d - np.timedelta64(30, "D"), side="left")
            hi = np.searchsorted(dates, d, side="left")  # strictly before the entry's day
            prev = dates[hi - 1] if hi > 0 else None
            rows.append(
                (
                    entry,
                    hi - lo7,
                    cum[hi] - cum[lo7],
                    hi - lo30,
                    cum[hi] - cum[lo30],
                    float((d - prev) / np.timedelta64(1, "D")) if prev is not None else np.nan,
                )
            )
    frame = pd.DataFrame(rows, columns=["entry_id", "count_7", "amount_7", "count_30", "amount_30", "days_since_prev"])
    frame = frame.drop_duplicates("entry_id").set_index("entry_id")
    out = entries[["entry_id"]].join(frame, on="entry_id").drop(columns="entry_id")
    out.columns = [f"{prefix}_{c}" for c in out.columns]
    burst = np.array(sorted(burst_days), dtype="datetime64[D]")
    day = entries["business_date_ad"].to_numpy(dtype="datetime64[D]")
    for width in (7, 30):
        lo = np.searchsorted(burst, day - np.timedelta64(width, "D"), side="left")
        hi = np.searchsorted(burst, day, side="left")
        out[f"{prefix}_window_{width}_has_burst"] = (hi > lo).astype("float64")
    return out


def entry_features(
    world: Tables,
    population: set[str],
    ref: FeatureReference,
    burst_days: set[pd.Timestamp],
    findings: pd.DataFrame | None = None,
) -> pd.DataFrame:
    je = world["journal_entries"]
    clean = je[je["entry_id"].isin(population)].copy()
    clean = calendar.annotate(clean, "business_date_ad", world["calendar"])
    entries = clean.reset_index(drop=True)
    jl = world["journal_lines"]
    jl = jl[jl["entry_id"].isin(population)]
    amount = jl["debit"] + jl["credit"]
    max_line = amount.groupby(jl["entry_id"]).max()
    f = pd.DataFrame({"entry_id": entries["entry_id"]})
    total = entries["debit_total"].astype("float64")
    f["log_amount"] = np.log1p(total / 100)
    f["line_count"] = entries["line_count"].astype("float64")
    f["max_line_share"] = entries["entry_id"].map(max_line).to_numpy() / total.replace(0, np.nan).to_numpy()
    f["unbalanced_paisa"] = (entries["debit_total"] - entries["credit_total"]).abs().astype("float64")
    sides = jl.assign(side=np.where(jl["debit"] > 0, "dr", "cr"))
    presence = sides.assign(col=ACCOUNT_PREFIX + sides["account_code"] + "_" + sides["side"], v=1.0).pivot_table(
        index="entry_id", columns="col", values="v", aggfunc="max", fill_value=0.0
    )
    wanted = [f"{ACCOUNT_PREFIX}{a}_{s}" for a in ref.accounts for s in ("dr", "cr")]
    presence = presence.reindex(columns=wanted, fill_value=0.0)
    unknown = sides[~sides["account_code"].isin(ref.accounts)].groupby("entry_id").size()
    f = f.join(presence, on="entry_id").fillna({c: 0.0 for c in wanted})
    f["acct_unseen_in_train"] = f["entry_id"].map(unknown).fillna(0).astype("float64")
    for kind in ref.kinds:
        f[f"{KIND_PREFIX}{kind}"] = (entries["document_kind"] == kind).astype("float64").to_numpy()
    for branch in ("HO", "PKR", "BTL"):
        f[f"branch_{branch}"] = (entries["branch_code"] == branch).astype("float64").to_numpy()
    f["manual_entry"] = (entries["created_by"] == "USER-01").astype("float64").to_numpy()
    # Calendar position (BS months).
    f["days_to_month_end"] = entries["days_to_month_end"].astype("float64").to_numpy()
    f["fy_month"] = entries["fy_month"].astype("float64").to_numpy()
    entered = calendar.npt_date(entries["entered_at_utc"])
    f["entry_lag_days"] = (entered - entries["business_date_ad"]).dt.days.astype("float64").to_numpy()
    # Round amounts and first digit.
    f["round_1000"] = (
        ((entries["debit_total"] % 100_000 == 0) & (entries["debit_total"] > 0)).astype("float64").to_numpy()
    )
    f["round_100"] = (
        ((entries["debit_total"] % 10_000 == 0) & (entries["debit_total"] > 0)).astype("float64").to_numpy()
    )
    first_digit = entries["debit_total"].astype("str").str[0].astype("int64").clip(lower=1)
    f["first_digit_surprise"] = -np.log10(np.log10(1 + 1 / first_digit.to_numpy()))
    # Account-pair rarity (train shares).
    pairs = entry_pairs(jl)
    pairs["share"] = pairs["pair"].map(ref.pair_share).fillna(0.0)
    f["min_pair_share_log"] = np.log10(f["entry_id"].map(pairs.groupby("entry_id")["share"].min()).fillna(1.0) + 1e-6)
    f["unseen_pairs"] = f["entry_id"].map(pairs.assign(u=pairs["share"] == 0).groupby("entry_id")["u"].sum()).fillna(0)
    f = f.merge(_invoice_features(world, ref), on="entry_id", how="left")
    f = f.merge(_purchase_features(world, ref), on="entry_id", how="left")
    f = f.merge(_receipt_features(world), on="entry_id", how="left")
    f = f.merge(_payment_features(world), on="entry_id", how="left")
    f = f.join(_party_windows(world, entries, population, burst_days), on="entry_id")
    f = f.join(_account_zscore(world, entries, population, jl), on="entry_id")
    if findings is not None:
        f = f.merge(flag_features(findings), on="entry_id", how="left")
        flag_cols = [c for c in f.columns if c.startswith(FLAG_PREFIX)]
        f[flag_cols] = f[flag_cols].fillna(0.0)
    # copy() consolidates the column blocks, so that callers can add columns without a fragmented frame.
    return f.set_index("entry_id").copy()


def _invoice_features(world: Tables, ref: FeatureReference) -> pd.DataFrame:
    inv = world["sales_invoices"]
    il = world["sales_invoice_lines"].merge(inv[["invoice_number", "entry_id", "walk_in"]], on="invoice_number")
    typical = [ref.median_qty.get((i, bool(w)), np.nan) for i, w in zip(il["item_code"], il["walk_in"], strict=True)]
    il["qty_ratio"] = il["quantity"] / pd.Series(typical, index=il.index).replace(0, np.nan)
    il["discount_ratio"] = il["discount"] / il["gross"].replace(0, np.nan)
    per = il.groupby("entry_id").agg(
        qty_ratio_max=("qty_ratio", "max"),
        qty_ratio_mean=("qty_ratio", "mean"),
        discount_ratio_max=("discount_ratio", "max"),
        exempt_lines=("tax_category_code", lambda s: float((s == "EXEMPT").sum())),
    )
    head = inv.set_index("entry_id")
    taxable = head["taxable_sales_vat"].replace(0, np.nan)
    out = pd.DataFrame(
        {
            "vat_rate_deviation": head["vat"] / taxable - 0.13,
            "invoice_discount_ratio": head["discount"] / (head["total_sales"] + head["discount"]).replace(0, np.nan),
            "pay_cash": (head["payment_method"] == "CASH").astype("float64"),
            "pay_tendered": (head["payment_method"] == "TENDERED").astype("float64"),
            "pay_credit": (head["payment_method"] == "CREDIT").astype("float64"),
            "walk_in": head["walk_in"].astype("float64"),
            "registered_buyer": (head["buyer_vat_registration"] == "VAT_REGISTERED").astype("float64"),
            "due_days": (head["payment_due_on"] - head["legal_date_ad"]).dt.days.astype("float64"),
        }
    )
    out = out.join(per, how="left")
    cn = world["credit_notes"].set_index("entry_id")
    cn_rate = pd.DataFrame(
        {
            "cn_vat_rate_deviation": cn["vat"] / cn["taxable_sales_vat"].replace(0, np.nan) - 0.13,
            "cn_days_after_invoice": (
                cn["legal_date_ad"] - cn["source_invoice_number"].map(inv.set_index("invoice_number")["legal_date_ad"])
            ).dt.days.astype("float64"),
        }
    )
    return pd.concat([out, cn_rate]).reset_index(names="entry_id").drop_duplicates("entry_id")


def _purchase_features(world: Tables, ref: FeatureReference) -> pd.DataFrame:
    gr = world["goods_receipts"]
    lines = (
        world["goods_receipt_lines"]
        .merge(gr[["goods_receipt_id", "entry_id"]], on="goods_receipt_id")
        .merge(
            world["purchase_order_lines"][["purchase_order_line_id", "item_code", "unit_cost"]],
            on="purchase_order_line_id",
        )
    )
    hist = lines["item_code"].map(ref.item_cost)
    lines["cost_drift"] = lines["unit_cost"] / hist.replace(0, np.nan)
    gr_f = lines.groupby("entry_id").agg(cost_drift_max=("cost_drift", "max"), cost_drift_mean=("cost_drift", "mean"))
    bills = world["purchase_bills"]
    bl = world["purchase_bill_lines"].merge(bills[["bill_id", "entry_id"]], on="bill_id")
    bl = bl.merge(
        world["goods_receipt_lines"][["goods_receipt_line_id", "purchase_order_line_id"]],
        on="goods_receipt_line_id",
        how="left",
    )
    bl = bl.merge(
        world["purchase_order_lines"][["purchase_order_line_id", "item_code", "unit_cost"]],
        on="purchase_order_line_id",
        how="left",
    )
    bl["cost_drift"] = bl["unit_cost"] / bl["item_code"].map(ref.item_cost).replace(0, np.nan)
    bl["billed_over_accrued"] = bl["billed_subtotal"] / bl["accrued_subtotal"].replace(0, np.nan)
    bill_f = bl.groupby("entry_id").agg(
        cost_drift_max=("cost_drift", "max"),
        cost_drift_mean=("cost_drift", "mean"),
        billed_over_accrued_max=("billed_over_accrued", "max"),
    )
    head = bills.set_index("entry_id")
    bill_f["purchase_tax_rate"] = head["tax"] / head["subtotal"].replace(0, np.nan)
    bill_f["supplier_pan_missing"] = (head["supplier_pan_token"] == "").astype("float64")
    ex = world["purchase_expenses"].set_index("entry_id")
    ex_f = pd.DataFrame(
        {
            "purchase_tax_rate": ex["tax"] / ex["subtotal"].replace(0, np.nan),
            "supplier_pan_missing": (ex["supplier_pan_token"] == "").astype("float64"),
            "expense_is_rent": (ex["expense_account_code"] == "6100").astype("float64"),
        }
    )
    return pd.concat([gr_f, bill_f, ex_f]).reset_index(names="entry_id").drop_duplicates("entry_id")


def _receipt_features(world: Tables) -> pd.DataFrame:
    pay = world["payments"]
    alloc = world["payment_allocations"].merge(pay[["payment_entry_id", "entry_id"]], on="payment_entry_id")
    inv = world["sales_invoices"].set_index("invoice_number")
    alloc["share_of_invoice"] = alloc["amount"] / alloc["invoice_number"].map(inv["total_amount"]).replace(0, np.nan)
    receipts = alloc[alloc["entry_id"].isin(set(world["customer_receipts"]["entry_id"]))]
    return receipts.groupby("entry_id").agg(receipt_share_of_invoice=("share_of_invoice", "max")).reset_index()


def _payment_features(world: Tables) -> pd.DataFrame:
    sp = world["supplier_payments"].set_index("entry_id")
    alloc = world["supplier_payment_allocations"].groupby("payment_id").size()
    return pd.DataFrame(
        {
            "tds_rate": sp["withholding"] / sp["amount"].replace(0, np.nan),
            "payment_allocations": sp["payment_id"].map(alloc).astype("float64"),
            "payment_near_threshold": ((sp["amount"] >= 4_250_000) & (sp["amount"] < 5_000_000)).astype("float64"),
        }
    ).reset_index(names="entry_id")


def _party_windows(
    world: Tables, entries: pd.DataFrame, population: set[str], burst_days: set[pd.Timestamp]
) -> pd.DataFrame:
    inv = world["sales_invoices"]
    inv = inv[inv["entry_id"].isin(population) & ~inv["walk_in"]]
    receipts = world["customer_receipts"]
    receipts = receipts[receipts["entry_id"].isin(population)]
    dates = world["journal_entries"].set_index("entry_id")["business_date_ad"]
    customer_events = pd.concat(
        [
            pd.DataFrame(
                {"party": inv["buyer_party_code"], "entry_id": inv["entry_id"], "amount": inv["total_amount"]}
            ),
            pd.DataFrame(
                {
                    "party": receipts["customer_party_code"],
                    "entry_id": receipts["entry_id"],
                    "amount": receipts["amount"],
                }
            ),
        ],
        ignore_index=True,
    )
    customer_events["date"] = customer_events["entry_id"].map(dates)
    sp = world["supplier_payments"]
    bills = world["purchase_bills"]
    supplier_events = pd.concat(
        [
            pd.DataFrame({"party": sp["supplier_party_code"], "entry_id": sp["entry_id"], "amount": sp["amount"]}),
            pd.DataFrame(
                {
                    "party": bills["supplier_party_code"],
                    "entry_id": bills["entry_id"],
                    "amount": bills["total"],
                }
            ),
        ],
        ignore_index=True,
    )
    supplier_events = supplier_events[supplier_events["entry_id"].isin(population)]
    supplier_events["date"] = supplier_events["entry_id"].map(dates)
    index = entries.set_index("entry_id").index
    cust = _rolling_party(customer_events, entries, burst_days, "customer")
    supp = _rolling_party(supplier_events, entries, burst_days, "supplier")
    own_customer = entries["entry_id"].isin(set(customer_events["entry_id"])).to_numpy()
    own_supplier = entries["entry_id"].isin(set(supplier_events["entry_id"])).to_numpy()
    cust.loc[~own_customer, [c for c in cust.columns if not c.endswith("has_burst")]] = np.nan
    supp.loc[~own_supplier, [c for c in supp.columns if not c.endswith("has_burst")]] = np.nan
    out = pd.concat([cust, supp], axis=1)
    out.index = index
    util = _credit_utilisation(world, population)
    return out.join(util)


def _credit_utilisation(world: Tables, population: set[str]) -> pd.DataFrame:
    from ledgeraudit.baseline import credit_exposure

    exposure = credit_exposure(world)
    exposure = exposure[exposure["entry_id"].isin(population)].sort_values(["party", "at"], kind="stable")
    util = exposure["utilisation"].replace(np.inf, np.nan)
    trend = util - util.groupby(exposure["party"]).shift(1)
    return (
        pd.DataFrame(
            {"credit_utilisation": util.to_numpy(), "credit_utilisation_trend": trend.to_numpy()},
            index=pd.Index(exposure["entry_id"], name="entry_id"),
        )
        .groupby(level=0)
        .last()
    )


def _account_zscore(world: Tables, entries: pd.DataFrame, population: set[str], jl: pd.DataFrame) -> pd.DataFrame:
    """z-score of the entry's main posting against the same account and branch over the previous 30 days."""
    main = (
        jl.assign(amount=jl["debit"] + jl["credit"])
        .sort_values("amount", ascending=False, kind="stable")
        .drop_duplicates("entry_id")
    )
    info = entries.set_index("entry_id")[["branch_code", "business_date_ad"]]
    main = main.join(info, on="entry_id").dropna(subset=["business_date_ad"])
    main["key"] = main["account_code"] + "|" + main["branch_code"]
    main = main.sort_values(["key", "business_date_ad"], kind="stable")
    out = []
    for _, group in main.groupby("key", sort=False):
        dates = group["business_date_ad"].to_numpy(dtype="datetime64[D]")
        values = np.log1p(group["amount"].to_numpy(dtype="float64") / 100)
        cum, cum2 = np.concatenate([[0.0], np.cumsum(values)]), np.concatenate([[0.0], np.cumsum(values**2)])
        lo = np.searchsorted(dates, dates - np.timedelta64(30, "D"), side="left")
        hi = np.searchsorted(dates, dates, side="left")
        n = hi - lo
        mean = np.where(n > 0, (cum[hi] - cum[lo]) / np.maximum(n, 1), np.nan)
        var = np.where(n > 1, (cum2[hi] - cum2[lo]) / np.maximum(n, 1) - mean**2, np.nan)
        sd = np.sqrt(np.clip(var, 1e-9, None))
        out.append(
            pd.DataFrame(
                {
                    "entry_id": group["entry_id"].to_numpy(),
                    "account_zscore_30": (values - mean) / sd,
                    "account_history_30": n.astype("float64"),
                }
            )
        )
    frame = (
        pd.concat(out, ignore_index=True)
        if out
        else pd.DataFrame(columns=["entry_id", "account_zscore_30", "account_history_30"])
    )
    return frame.set_index("entry_id")


def flag_features(findings: pd.DataFrame) -> pd.DataFrame:
    """Layer 1 / Layer 2 outputs per entry: counts by layer and severity, one column per entry-level rule."""
    f = findings[findings["entry_id"] != ""]
    out = f.pivot_table(index="entry_id", columns="rule_id", values="finding_id", aggfunc="count", fill_value=0)
    out.columns = [f"{FLAG_PREFIX}{c}" for c in out.columns]
    out[f"{FLAG_PREFIX}l1_decision"] = f[(f["layer"] == 1) & f["severity"].isin(DECISION_L1)].groupby("entry_id").size()
    out[f"{FLAG_PREFIX}l2_decision"] = (
        f[(f["layer"] == 2) & f["category"].isin(["integrity", "chronology"])].groupby("entry_id").size()
    )
    out[f"{FLAG_PREFIX}total"] = f.groupby("entry_id").size()
    out[f"{FLAG_PREFIX}je_risk_score"] = (
        f[f["rule_id"] == "L2-JE-01"]
        .assign(n=lambda d: d["evidence"].map(lambda e: float(json.loads(e).get("risk_score", 0))).astype("float64"))
        .groupby("entry_id")["n"]
        .max()
    )
    return out.fillna(0.0).astype("float64").reset_index(names="entry_id")


FLAG_RULE_COLUMNS = FLAG_PREFIX  # prefix used to separate the integrated model's inputs
