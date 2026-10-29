"""The pipeline steps called by the CLI. Each writes its tables, figures and metrics."""

from __future__ import annotations

import logging

import pandas as pd

from ledgeraudit import baseline as base
from ledgeraudit import clean as cleaning
from ledgeraudit import split
from ledgeraudit.context import Context
from ledgeraudit.layer2.analytics import Reference
from ledgeraudit.registry import Rule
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
    write_table(
        ranges, out, "split_summary", "Temporal split of the clean population by BS month (FY 2083/84)"
    )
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


def _population_split(findings: pd.DataFrame, ctx: Context) -> pd.DataFrame:
    """Tag each finding with whether its entry is in the clean population, and that entry's split."""
    splits = ctx.splits.set_index("entry_id")["split"]
    out = findings.copy()
    out["split"] = out["entry_id"].map(splits).fillna("")
    out["in_clean_population"] = out["split"] != ""
    burst = set(
        ctx.tagged["journal_entries"].loc[ctx.tagged["journal_entries"]["harness_burst_day"], "entry_id"]
    )
    out.loc[(out["entry_id"] == ""), "split"] = "population-level"
    out.loc[out["entry_id"].isin(burst), "split"] = "burst day"
    return out


def rules(ctx: Context) -> None:
    """Rule registry table, and Layer 1 run on the recorded ledger: the natural findings."""
    from ledgeraudit.layer1.base import LedgerView
    from ledgeraudit.layer1.engine import run_layer1
    from ledgeraudit.layer1.tds import tds03_sensitivity
    from ledgeraudit.registry import load_registry, registry_table

    registry = load_registry()
    result = run_layer1(ctx.tagged, registry)
    findings = _population_split(result.findings, ctx)
    out_dir = ctx.outputs / "findings"
    out_dir.mkdir(parents=True, exist_ok=True)
    findings.to_parquet(out_dir / "layer1_natural.parquet", index=False)
    findings.to_csv(out_dir / "layer1_natural.csv", index=False)
    by_rule = findings.pivot_table(
        index="rule_id", columns="split", values="finding_id", aggfunc="count", fill_value=0
    )
    coverage = result.coverage.merge(by_rule, left_on="rule_id", right_index=True, how="left").fillna(0)
    for col in ("train", "validation", "test", "burst day", "population-level"):
        if col not in coverage:
            coverage[col] = 0
    for col in ("train", "validation", "test", "burst day", "population-level"):
        coverage[col] = coverage[col].astype("int64")
    coverage["clean_population"] = coverage[["train", "validation", "test"]].sum(axis=1).astype("int64")
    table = coverage[
        [
            "rule_id",
            "severity",
            "verification",
            "basis",
            "testable_on_dataset",
            "records_evaluated",
            "findings",
            "clean_population",
            "train",
            "validation",
            "test",
            "burst day",
            "population-level",
            "note",
        ]
    ].rename(columns={"findings": "findings_full_export"})
    write_table(
        table,
        ctx.tables_dir,
        "layer1_natural_findings",
        "Layer 1 on the recorded export (no injections): findings per rule, full export and clean population "
        "by split. Findings, not labels.",
    )
    reg = registry_table(registry)
    write_table(
        reg,
        ctx.tables_dir,
        "rule_registry",
        "Rule registry: source, verification status, effective period and testability on the dataset",
    )
    tax = ctx.cfg["tax"]
    sens = tds03_sensitivity(
        LedgerView(ctx.tagged), tax["contract_tds_threshold_paisa"], tax["contract_aggregation_days"]
    )
    write_table(
        pd.DataFrame([{"reading": k, "payments": v} for k, v in sens.items()]),
        ctx.tables_dir,
        "tds03_interpretation_sensitivity",
        "ITA s.89 (interpretive): goods payments without TDS above Rs 50,000 under different readings of "
        "'contract', full export",
    )
    ctx.run.write_metrics(
        "layer1_natural",
        {
            "findings_full_export": table.set_index("rule_id")["findings_full_export"].to_dict(),
            "findings_clean_population": table.set_index("rule_id")["clean_population"].to_dict(),
            "tds03_sensitivity": sens,
            "rules": len(registry),
            "not_testable": sorted(r for r, rule in registry.items() if not rule.testable_on_dataset),
        },
    )


def reference_for(ctx: Context, tables: dict[str, pd.DataFrame], registry: dict[str, Rule]) -> Reference:
    """Train-month statistics (materiality, account-pair rarity, NSA 520 expectations) from a world."""
    from ledgeraudit.layer1.base import LedgerView
    from ledgeraudit.layer2.analytics import build_reference

    train = set(ctx.splits.loc[ctx.splits["split"] == "train", "entry_id"])
    return build_reference(LedgerView(tables), train, registry)


def analytics(ctx: Context) -> None:
    """Layer 2 on the recorded ledger: integrity, chronology and NSA analytics (natural findings)."""
    from ledgeraudit.layer2.engine import run_layer2
    from ledgeraudit.layer2.integrity import checkpoints
    from ledgeraudit.registry import load_registry

    registry = load_registry()
    reference = reference_for(ctx, ctx.tagged, registry)
    anchors = checkpoints(ctx.tagged["audit_events"])
    population = set(ctx.clean["journal_entries"]["entry_id"])
    result = run_layer2(ctx.tagged, registry, reference, anchors, population)
    findings = _population_split(result.findings, ctx)
    out_dir = ctx.outputs / "findings"
    out_dir.mkdir(parents=True, exist_ok=True)
    findings.to_parquet(out_dir / "layer2_natural.parquet", index=False)
    findings.to_csv(out_dir / "layer2_natural.csv", index=False)
    by_rule = findings.pivot_table(
        index="rule_id", columns="split", values="finding_id", aggfunc="count", fill_value=0
    )
    table = result.coverage.merge(by_rule, left_on="rule_id", right_index=True, how="left").fillna(0)
    for col in ("train", "validation", "test", "burst day", "population-level"):
        table[col] = table[col].astype("int64") if col in table else 0
    table = table[
        [
            "rule_id",
            "category",
            "severity",
            "records_evaluated",
            "findings",
            "train",
            "validation",
            "test",
            "burst day",
            "population-level",
            "note",
        ]
    ].rename(columns={"findings": "findings_full_export"})
    write_table(
        table,
        ctx.tables_dir,
        "layer2_natural_findings",
        "Layer 2 on the recorded export (no injections): findings per analytic. Statistical analytics use "
        "the clean population; integrity checks read the full chain. Findings, not labels.",
    )
    ref = reference
    materiality = pd.DataFrame(
        [
            {"measure": "train-period net revenue (NPR)", "value": ref.notes["train_revenue_paisa"] / 100},
            {"measure": "clean train days", "value": ref.notes["train_days"]},
            {"measure": "annualised revenue (NPR)", "value": ref.notes["annualised_revenue_paisa"] / 100},
            {
                "measure": "overall materiality, 0.5 % of revenue (NPR)",
                "value": ref.overall_materiality / 100,
            },
            {"measure": "performance materiality, 60 % (NPR)", "value": ref.performance_materiality / 100},
            {"measure": "clearly trivial, 5 % (NPR)", "value": ref.clearly_trivial / 100},
        ]
    )
    write_table(
        materiality,
        ctx.tables_dir,
        "materiality",
        "NSA 320 materiality from the train months (benchmark: 0.5 % of annualised revenue)",
        digits=2,
    )
    ctx.run.write_metrics(
        "layer2_natural",
        {
            "findings_full_export": table.set_index("rule_id")["findings_full_export"].to_dict(),
            "materiality_npr": dict(zip(materiality["measure"], materiality["value"], strict=True)),
        },
    )
