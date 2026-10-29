"""Steps `baseline` and `eda`: the raw export's checks, the cleaning and split, and the exploratory analysis."""

from __future__ import annotations

import logging

import pandas as pd

from ledgeraudit import baseline as base
from ledgeraudit import clean as cleaning
from ledgeraudit import split
from ledgeraudit.context import Context
from ledgeraudit.report.tables import write_table

log = logging.getLogger(__name__)


class BaselineFailureError(RuntimeError):
    pass


def dataset_summary(ctx: Context) -> pd.DataFrame:
    rows = []
    for name, frame in ctx.raw.items():
        rows.append({"file": f"{name}.csv", "rows": len(frame), "columns": frame.shape[1]})
    return pd.DataFrame(rows)


def baseline(ctx: Context) -> None:
    """39 baseline checks on the raw export, natural screening facts, cleaning log and split sizes."""
    tax = ctx.cfg["tax"]
    checks = base.run_checks(ctx.raw, tax["vat_rate_bp"], tax["rent_tds_rate_bp"])
    out = ctx.tables_dir
    write_table(
        checks,
        out,
        "baseline_checks",
        "Baseline checks (ported from extraction/verify.py) on the raw export, all 54,726 entries",
    )
    write_table(base.info_facts(ctx.raw), out, "baseline_info", "Informational facts of the raw export")
    screening = base.screening_facts(ctx.raw, tax["contract_tds_threshold_paisa"])
    write_table(
        screening,
        out,
        "screening_facts",
        "Natural screening findings in the raw export (DATASET.md item 3); findings, not labels",
    )
    write_table(dataset_summary(ctx), out, "dataset_summary", "The 32 export files as loaded (raw export)")
    log_table = cleaning.cleaning_log(ctx.tagged)
    write_table(log_table, out, "cleaning_log", "Rows removed per table by dropping the 8 harness burst days")
    write_table(
        cleaning.seam_links(ctx.tagged),
        out,
        "seam_links",
        "Links between clean-day and burst-day documents (reason rules read the full ledger)",
    )
    days = cleaning.burst_days(ctx.raw).dt.strftime("%Y-%m-%d").to_frame("burst_day")
    write_table(days, out, "burst_days", "Harness burst days removed in cleaning (daily_invoice_counts.csv)")
    ranges = split.split_date_ranges(ctx.splits)
    ranges["first"] = ranges["first"].dt.strftime("%Y-%m-%d")
    ranges["last"] = ranges["last"].dt.strftime("%Y-%m-%d")
    write_table(ranges, out, "split_summary", "Temporal split of the clean population by BS month (FY 2083/84)")
    metrics = {
        "baseline_checks": len(checks),
        "baseline_passed": int(checks["passed"].sum()),
        "clean_entries": len(ctx.clean["journal_entries"]),
        "clean_lines": len(ctx.clean["journal_lines"]),
        "clean_invoices": len(ctx.clean["sales_invoices"]),
        "clean_days": int(ctx.clean["journal_entries"]["business_date_ad"].nunique()),
        "split_entries": ctx.splits["split"].value_counts().to_dict(),
        "screening": dict(zip(screening["finding"], screening["count"], strict=True)),
    }
    ctx.run.write_metrics("baseline", metrics)
    failed = checks[~checks["passed"]]
    if not failed.empty:
        raise BaselineFailureError(f"{len(failed)} baseline checks failed: {failed['name'].tolist()}")
    log.info(
        "baseline: %d/%d checks pass; clean entries %d; splits %s",
        metrics["baseline_passed"],
        metrics["baseline_checks"],
        metrics["clean_entries"],
        metrics["split_entries"],
    )


def eda(ctx: Context) -> None:
    """Figures and tables describing the clean population and the cleaning itself."""
    from ledgeraudit.report.eda import EdaOutputs, run_eda

    exposure = base.credit_exposure(ctx.tagged)
    out = EdaOutputs(ctx.tables_dir, ctx.figures_dir, ctx.run.figures_dir())
    metrics = run_eda(ctx.clean, ctx.tagged, exposure, out)
    ctx.run.write_metrics("eda", metrics)
