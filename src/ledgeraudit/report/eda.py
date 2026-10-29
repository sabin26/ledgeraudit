"""Exploratory data analysis of the clean population (and of the cleaning itself)."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib.ticker import FuncFormatter

from ledgeraudit import calendar
from ledgeraudit.layer2 import benford
from ledgeraudit.report.figures import (
    CATEGORICAL,
    INK_SECONDARY,
    SEQUENTIAL,
    STATUS,
    compact,
    new_figure,
    save_figure,
)
from ledgeraudit.report.tables import write_table

Tables = dict[str, pd.DataFrame]
BRANCH_ORDER = ["HO", "PKR", "BTL"]
SOURCE = "Source: simulated SME ledger export (FY 2083/84)"


@dataclass
class EdaOutputs:
    tables_dir: Path
    figures_dir: Path
    run_figures_dir: Path | None


def monthly_kpis(clean: Tables) -> pd.DataFrame:
    inv = calendar.annotate(clean["sales_invoices"], "legal_date_ad", clean["calendar"])
    inv["net_sales"] = inv["taxable_sales_vat"] + inv["tax_exempted_sales"]
    kpi = inv.groupby(["bs_period", "fy_month", "branch_code"], as_index=False).agg(
        invoices=("invoice_number", "size"),
        net_sales_paisa=("net_sales", "sum"),
        vat_paisa=("vat", "sum"),
        credit_invoices=("payment_method", lambda s: int((s == "CREDIT").sum())),
    )
    entries = clean["journal_entries"].copy()
    entries["bs_period"] = calendar.bs_period_label(entries["bs_year"], entries["bs_month"])
    counts = entries.groupby(["bs_period", "branch_code"]).size().rename("entries").reset_index()
    days = entries.groupby("bs_period")["business_date_ad"].nunique().rename("clean_days").reset_index()
    kpi = kpi.merge(counts, on=["bs_period", "branch_code"], how="left").merge(days, on="bs_period")
    kpi["net_sales_npr_m"] = kpi["net_sales_paisa"] / 1e8
    kpi["vat_npr_m"] = kpi["vat_paisa"] / 1e8
    kpi["invoices_per_day"] = kpi["invoices"] / kpi["clean_days"]
    kpi["net_sales_npr_k_per_day"] = kpi["net_sales_paisa"] / 1e5 / kpi["clean_days"]
    kpi["vat_npr_k_per_day"] = kpi["vat_paisa"] / 1e5 / kpi["clean_days"]
    return kpi.sort_values(["fy_month", "branch_code"], kind="stable").reset_index(drop=True)


def plot_monthly(kpi: pd.DataFrame, out: EdaOutputs) -> None:
    fig, axes = new_figure(10, 3.4, ncols=3)
    periods = kpi.drop_duplicates("bs_period").sort_values("fy_month")["bs_period"].tolist()
    x = np.arange(len(periods))
    panels = [
        ("invoices_per_day", "Invoices per clean day"),
        ("net_sales_npr_k_per_day", "Net sales per clean day (NPR thousand)"),
        ("vat_npr_k_per_day", "Output VAT per clean day (NPR thousand)"),
    ]
    for ax, (col, title) in zip(axes, panels, strict=True):
        for i, branch in enumerate(BRANCH_ORDER):
            series = kpi[kpi["branch_code"] == branch].set_index("bs_period").reindex(periods)[col]
            ax.plot(x, series.to_numpy(), color=CATEGORICAL[i], marker="o", markersize=3.5, label=branch)
        ax.set_title(title, loc="left")
        ax.set_xticks(x, [p[2:] for p in periods], rotation=60)
        ax.yaxis.set_major_formatter(FuncFormatter(compact))
        ax.set_ylim(bottom=0)
    axes[0].legend(title="Branch", title_fontsize=8, loc="lower left")
    axes[0].set_xlabel("BS period (YY-MM)")
    save_figure(
        fig,
        out.figures_dir,
        "eda_monthly_by_branch",
        f"Invoices, net sales and output VAT per clean day by branch and BS month, clean population. "
        f"Values are divided by the month's clean days because burst days are removed and Asar 2084 "
        f"covers 16-18 June only. {SOURCE}.",
        out.run_figures_dir,
    )


def document_mix(clean: Tables) -> pd.DataFrame:
    entries = clean["journal_entries"]
    mix = entries["document_kind"].value_counts().rename_axis("document_kind").reset_index(name="entries")
    mix["share_pct"] = 100 * mix["entries"] / mix["entries"].sum()
    return mix


def payment_mix(clean: Tables) -> pd.DataFrame:
    inv = clean["sales_invoices"]
    mix = pd.crosstab(inv["branch_code"], inv["payment_method"]).reindex(BRANCH_ORDER)
    shares = mix.div(mix.sum(axis=1), axis=0) * 100
    out = mix.add_suffix("_invoices").join(shares.add_suffix("_pct")).reset_index()
    return out


def plot_mix(doc: pd.DataFrame, pay: pd.DataFrame, out: EdaOutputs) -> None:
    fig, (ax1, ax2) = new_figure(10, 3.2, ncols=2, gridspec_kw={"width_ratios": [1.2, 1]})
    doc = doc.sort_values("entries")
    ax1.barh(doc["document_kind"], doc["entries"], height=0.6, color=CATEGORICAL[0])
    for y, (n, share) in enumerate(zip(doc["entries"], doc["share_pct"], strict=True)):
        ax1.text(n, y, f"  {n:,} ({share:.1f}%)", va="center", fontsize=7.5, color=INK_SECONDARY)
    ax1.set_xscale("log")
    ax1.set_title("Journal entries by document kind (log scale)", loc="left")
    ax1.grid(axis="y", visible=False)
    ax1.grid(axis="x", visible=True)
    ax1.set_xlim(right=doc["entries"].max() * 8)
    methods = ["CASH", "TENDERED", "CREDIT"]
    left = np.zeros(len(pay))
    for i, method in enumerate(methods):
        values = pay[f"{method}_pct"].to_numpy()
        ax2.barh(
            pay["branch_code"],
            values,
            left=left,
            height=0.55,
            color=CATEGORICAL[i],
            label=method,
            edgecolor="#fcfcfb",
            linewidth=1.0,
        )
        left += values
    ax2.set_xlim(0, 100)
    ax2.set_title("Payment method by branch (% of invoices)", loc="left")
    ax2.legend(ncols=3, loc="upper center", bbox_to_anchor=(0.5, -0.12))
    ax2.grid(axis="y", visible=False)
    ax2.grid(axis="x", visible=True)
    save_figure(
        fig,
        out.figures_dir,
        "eda_document_and_payment_mix",
        f"Document-kind mix of journal entries and payment-method mix of invoices, clean population. "
        f"{SOURCE}.",
        out.run_figures_dir,
    )


def plot_amounts(clean: Tables, out: EdaOutputs) -> pd.DataFrame:
    entries = clean["journal_entries"]
    kinds = entries["document_kind"].value_counts().index.tolist()
    fig, axes = new_figure(10, 4.6, ncols=4, nrows=2)
    flat = axes.ravel()
    rows = []
    bins = np.linspace(1, 10, 46)
    for ax, kind in zip(flat, kinds, strict=False):
        amounts = entries.loc[entries["document_kind"] == kind, "debit_total"] / 100
        ax.hist(
            np.log10(amounts.clip(lower=10)),
            bins=bins,
            color=CATEGORICAL[0],
            edgecolor="#fcfcfb",
            linewidth=0.4,
        )
        ax.set_title(f"{kind.replace('_', ' ').lower()} (n={len(amounts):,})", loc="left", fontsize=8)
        ax.set_xticks([2, 4, 6, 8], ["100", "10K", "1M", "100M"])
        rows.append(
            {
                "document_kind": kind,
                "entries": len(amounts),
                "median_npr": float(amounts.median()),
                "p95_npr": float(amounts.quantile(0.95)),
                "max_npr": float(amounts.max()),
            }
        )
    for ax in flat[len(kinds) :]:
        ax.set_visible(False)
    flat[4].set_xlabel("Entry amount, NPR (log scale)")
    save_figure(
        fig,
        out.figures_dir,
        "eda_amount_distributions",
        f"Distribution of journal-entry amounts (debit total, log10 NPR) by document kind, clean "
        f"population. {SOURCE}.",
        out.run_figures_dir,
    )
    return pd.DataFrame(rows)


def line_amounts(clean: Tables) -> pd.Series:
    lines = clean["journal_lines"]
    return (lines["debit"] + lines["credit"]).astype("int64")


def plot_benford(clean: Tables, out: EdaOutputs) -> pd.DataFrame:
    amounts = line_amounts(clean)
    fig, (ax1, ax2) = new_figure(10, 3.4, ncols=2, gridspec_kw={"width_ratios": [1, 2.4]})
    rows = []
    for ax, digits in ((ax1, 1), (ax2, 2)):
        table = benford.profile(amounts, digits)
        value, n = benford.mad(amounts, digits)
        label = benford.conformity(value, digits)
        rows.append(
            {
                "profile": "first digit" if digits == 1 else "first two digits",
                "amounts": n,
                "mad": value,
                "nigrini_conformity": label,
            }
        )
        ax.bar(table["digit"], table["observed"], width=0.7, color=CATEGORICAL[0], label="observed")
        ax.plot(
            table["digit"],
            table["expected"],
            color=CATEGORICAL[1],
            marker="o" if digits == 1 else None,
            label="Benford expected",
        )
        name = "First digit" if digits == 1 else "First two digits"
        ax.set_title(f"{name}\nMAD {value:.4f}, {label}", loc="left")
        if digits == 1:
            ax.set_xticks(range(1, 10))
        pattern = "{:.0%}" if digits == 1 else "{:.1%}"
        ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _p, fmt=pattern: fmt.format(v)))
    ax1.legend(loc="upper right")
    save_figure(
        fig,
        out.figures_dir,
        "eda_benford",
        f"Benford first-digit and first-two-digit profiles of journal-line amounts >= NPR 10, clean "
        f"population, with Nigrini (2012) MAD conformity. {SOURCE}.",
        out.run_figures_dir,
    )
    return pd.DataFrame(rows)


def customer_concentration(clean: Tables, exposure: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    inv = clean["sales_invoices"]
    named = inv[~inv["walk_in"]]
    by_customer = named.groupby("buyer_party_code")["total_amount"].sum().sort_values(ascending=False)
    share = by_customer.cumsum() / by_customer.sum()
    n = len(by_customer)
    summary = pd.DataFrame(
        [
            {"measure": "named customers with credit sales", "value": float(n)},
            {
                "measure": "share of named-customer sales, top 10 customers (%)",
                "value": float(100 * share.iloc[min(9, n - 1)]),
            },
            {
                "measure": "share of named-customer sales, top 10% of customers (%)",
                "value": float(100 * share.iloc[max(int(np.ceil(0.1 * n)) - 1, 0)]),
            },
            {
                "measure": "walk-in share of all invoice value (%)",
                "value": float(
                    100 * inv.loc[inv["walk_in"], "total_amount"].sum() / inv["total_amount"].sum()
                ),
            },
        ]
    )
    utilisation = exposure[np.isfinite(exposure["utilisation"])]
    lorenz = pd.DataFrame({"customer_share": np.arange(1, n + 1) / n, "sales_share": share.to_numpy()})
    util_summary = pd.DataFrame(
        [
            {"measure": "credit sales (clean population)", "value": float(len(utilisation))},
            {"measure": "over the credit limit at the sale", "value": float(utilisation["over_limit"].sum())},
            {
                "measure": "median utilisation after the sale",
                "value": float(utilisation["utilisation"].median()),
            },
            {
                "measure": "95th percentile utilisation",
                "value": float(utilisation["utilisation"].quantile(0.95)),
            },
            {"measure": "maximum utilisation", "value": float(utilisation["utilisation"].max())},
        ]
    )
    return pd.concat([summary, util_summary], ignore_index=True), lorenz


def plot_concentration(lorenz: pd.DataFrame, exposure: pd.DataFrame, out: EdaOutputs) -> None:
    fig, (ax1, ax2) = new_figure(10, 3.4, ncols=2)
    ax1.plot([0, 1], [0, 1], color="#c3c2b7", linewidth=1, label="equal shares")
    ax1.plot(lorenz["customer_share"], lorenz["sales_share"], color=CATEGORICAL[0], label="named customers")
    ax1.set_xlabel("Share of named customers (largest first)")
    ax1.set_ylabel("Cumulative share of sales")
    ax1.set_title("Customer concentration of credit sales", loc="left")
    ax1.legend(loc="lower right")
    util = exposure.loc[np.isfinite(exposure["utilisation"]), "utilisation"]
    bins = np.linspace(0, min(float(util.max()), 6.0), 49)
    ax2.hist(util.clip(upper=bins[-1]), bins=bins, color=CATEGORICAL[0], edgecolor="#fcfcfb", linewidth=0.4)
    ax2.axvline(1.0, color=STATUS["critical"], linewidth=1.2)
    ax2.text(1.03, ax2.get_ylim()[1] * 0.92, "credit limit", color=INK_SECONDARY, fontsize=8)
    ax2.set_xlabel("Exposure after the sale / credit limit (clipped at 6)")
    ax2.set_title("Credit-limit utilisation at each credit sale", loc="left")
    save_figure(
        fig,
        out.figures_dir,
        "eda_customers_and_credit",
        f"Lorenz curve of named-customer sales and credit-limit utilisation at each credit sale, clean "
        f"population (exposure computed on the full recorded ledger). {SOURCE}.",
        out.run_figures_dir,
    )


def stock_turnover(clean: Tables, tagged: Tables) -> pd.DataFrame:
    """COGS / average inventory value per item category over the clean days (perpetual records)."""
    mov = tagged["inventory_movements"].merge(clean["items"][["item_code", "category_name"]], on="item_code")
    daily = mov.groupby(["category_name", "business_date"])["value_delta"].sum().unstack(0, fill_value=0)
    days = pd.date_range(daily.index.min(), daily.index.max(), freq="D")
    balance = daily.reindex(days, fill_value=0).cumsum()
    clean_days = set(clean["journal_entries"]["business_date_ad"])
    avg_inventory = balance[balance.index.isin(clean_days)].mean()
    issues = mov[(mov["movement_kind"] == "ISSUE") & ~mov["harness_burst_day"]]
    returns = mov[(mov["movement_kind"] == "RETURN") & ~mov["harness_burst_day"]]
    cogs = (-issues.groupby("category_name")["value_delta"].sum()).sub(
        returns.groupby("category_name")["value_delta"].sum(), fill_value=0
    )
    out = pd.DataFrame({"cogs_npr_m": cogs / 1e8, "avg_inventory_npr_m": avg_inventory / 1e8}).dropna()
    out["turnover"] = out["cogs_npr_m"] / out["avg_inventory_npr_m"]
    out["days_of_stock"] = len(clean_days) / out["turnover"]
    return out.reset_index(names="category").sort_values("turnover", ascending=False).reset_index(drop=True)


def plot_turnover(turnover: pd.DataFrame, out: EdaOutputs) -> None:
    fig, ax = new_figure(7, 4.6)
    data = turnover.sort_values("turnover")
    ax.barh(data["category"], data["turnover"], height=0.6, color=CATEGORICAL[0])
    ax.grid(axis="y", visible=False)
    ax.grid(axis="x", visible=True)
    ax.set_xlabel("Stock turnover over the clean days (COGS / average inventory value)")
    ax.set_title("Stock turnover by item category", loc="left")
    save_figure(
        fig,
        out.figures_dir,
        "eda_stock_turnover",
        f"Stock turnover by item category: clean-day COGS over the average perpetual inventory value on "
        f"clean days (inventory balance from all recorded movements). {SOURCE}.",
        out.run_figures_dir,
    )


def hour_of_day(tagged: Tables) -> pd.DataFrame:
    entries = tagged["journal_entries"]
    hours = (entries["entered_at_utc"].dt.tz_convert(None) + calendar.NPT_OFFSET).dt.hour
    table = pd.crosstab(
        hours.rename("hour_npt"), entries["harness_burst_day"].map({False: "clean days", True: "burst days"})
    )
    return table.reindex(range(24), fill_value=0).reset_index()


def plot_hour_of_day(hours: pd.DataFrame, out: EdaOutputs) -> None:
    fig, axes = new_figure(10, 3.0, ncols=2, sharey=False)
    for ax, (col, color) in zip(
        axes, [("clean days", CATEGORICAL[0]), ("burst days", CATEGORICAL[1])], strict=True
    ):
        values = hours[col] if col in hours else pd.Series(0, index=hours.index)
        share = values / max(values.sum(), 1)
        ax.bar(hours["hour_npt"], share, width=0.7, color=color)
        ax.set_xticks(range(0, 24, 3))
        ax.set_xlabel("Hour entered (Nepal time)")
        ax.set_title(f"Entries on {col} (n={int(values.sum()):,})", loc="left")
        ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _p: f"{v:.0%}"))
    save_figure(
        fig,
        out.figures_dir,
        "eda_hour_of_day",
        f"Hour of day (NPT) at which journal entries were entered, clean versus burst days, raw export. "
        f"Clean-day entries all fall between 08:00 and 10:59, so hour-of-day is a simulator artefact "
        f"and is excluded from features. {SOURCE}.",
        out.run_figures_dir,
    )


def plot_cleaning(tagged: Tables, out: EdaOutputs) -> pd.DataFrame:
    counts = tagged["daily_invoice_counts"].sort_values("day")
    fig, (ax1, ax2) = new_figure(10, 3.4, ncols=2, gridspec_kw={"width_ratios": [2.2, 1]})
    ax1.plot(counts["day"], counts["invoices"], color=CATEGORICAL[0], linewidth=1.0, label="invoices per day")
    burst = counts[counts["harness_burst_day"]]
    ax1.scatter(
        burst["day"],
        burst["invoices"],
        s=36,
        color=STATUS["critical"],
        edgecolor="#fcfcfb",
        linewidth=1.5,
        zorder=3,
        label="harness burst day (removed)",
    )
    ax1.set_yscale("log")
    ax1.yaxis.set_major_formatter(FuncFormatter(compact))
    ax1.set_title("Invoices per day, raw export (log scale)", loc="left")
    ax1.legend(loc="upper left")
    clean_days = counts[~counts["harness_burst_day"]]
    ax2.scatter(clean_days["day"], clean_days["robust_z"], s=8, color=CATEGORICAL[0], label="clean day")
    ax2.scatter(
        burst["day"],
        burst["robust_z"],
        s=36,
        color=STATUS["critical"],
        edgecolor="#fcfcfb",
        linewidth=1.5,
        zorder=3,
        label="burst day",
    )
    ax2.axhline(5, color=INK_SECONDARY, linewidth=1.0)
    ax2.text(clean_days["day"].min(), 6.5, "rule: z > 5", fontsize=8, color=INK_SECONDARY)
    ax2.set_yscale("symlog", linthresh=10)
    ax2.set_ylim(-20, float(counts["robust_z"].max()) * 2)
    ax2.set_ylabel("Robust z-score of invoice count")
    ax2.set_title("Burst-day detection rule", loc="left")
    ax2.tick_params(axis="x", rotation=45)
    save_figure(
        fig,
        out.figures_dir,
        "eda_cleaning_effect",
        f"Daily invoice counts with the 8 harness burst days (robust z > 5, median 99, MAD 8) that cleaning "
        f"removes; they hold 18,451 invoices (38 %). Raw export, daily_invoice_counts.csv. {SOURCE}.",
        out.run_figures_dir,
    )
    summary = pd.DataFrame(
        [
            {"measure": "days in the export", "value": float(len(counts))},
            {"measure": "burst days removed", "value": float(len(burst))},
            {
                "measure": "max robust z on a clean day",
                "value": float(counts.loc[~counts["harness_burst_day"], "robust_z"].max()),
            },
            {"measure": "min robust z on a burst day", "value": float(burst["robust_z"].min())},
            {"measure": "invoices on burst days", "value": float(burst["invoices"].sum())},
        ]
    )
    return summary


def run_eda(clean: Tables, tagged: Tables, exposure: pd.DataFrame, out: EdaOutputs) -> dict[str, object]:
    t = out.tables_dir
    kpi = monthly_kpis(clean)
    plot_monthly(kpi, out)
    write_table(
        kpi.drop(columns=["net_sales_paisa", "vat_paisa"]),
        t,
        "eda_monthly_kpis",
        "Monthly KPIs by BS month and branch, clean population (totals in NPR million, per-day values "
        "in NPR thousand per clean day)",
        digits=2,
    )
    doc, pay = document_mix(clean), payment_mix(clean)
    plot_mix(doc, pay, out)
    write_table(doc, t, "eda_document_kind_mix", "Journal entries by document kind, clean population")
    write_table(pay, t, "eda_payment_method_mix", "Invoices by payment method and branch, clean population")
    amounts = plot_amounts(clean, out)
    write_table(amounts, t, "eda_amounts", "Entry amounts (NPR) by document kind, clean population", digits=2)
    ben = plot_benford(clean, out)
    write_table(
        ben,
        t,
        "eda_benford",
        "Benford MAD of journal-line amounts, clean population (Nigrini 2012)",
        digits=4,
    )
    clean_exposure = exposure[exposure["entry_id"].isin(set(clean["journal_entries"]["entry_id"]))]
    conc, lorenz = customer_concentration(clean, clean_exposure)
    plot_concentration(lorenz, clean_exposure, out)
    write_table(
        conc,
        t,
        "eda_customers_and_credit",
        "Customer concentration and credit-limit use, clean population",
        digits=2,
    )
    turnover = stock_turnover(clean, tagged)
    plot_turnover(turnover, out)
    write_table(turnover, t, "eda_stock_turnover", "Stock turnover by item category, clean days", digits=2)
    hours = hour_of_day(tagged)
    plot_hour_of_day(hours, out)
    write_table(hours, t, "eda_hour_of_day", "Journal entries by hour entered (NPT), clean vs burst days")
    cleaning = plot_cleaning(tagged, out)
    write_table(cleaning, t, "eda_cleaning_effect", "Burst-day detection, raw export", digits=2)
    clean_hours = hours.set_index("hour_npt")["clean days"]
    return {
        "clean_entry_hours_npt": sorted(int(h) for h in clean_hours[clean_hours > 0].index),
        "benford": ben.to_dict("records"),
        "customer_concentration": dict(zip(conc["measure"], conc["value"], strict=True)),
        "document_kind_mix": dict(zip(doc["document_kind"], doc["entries"], strict=True)),
        "sequential_palette": SEQUENTIAL[0],
    }
