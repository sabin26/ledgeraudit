"""Steps `rules` and `analytics`: Layers 1 and 2 on the recorded export (natural findings, never labels)."""

from __future__ import annotations

import pandas as pd

from ledgeraudit.context import Context
from ledgeraudit.report.tables import write_table


def _population_split(findings: pd.DataFrame, ctx: Context) -> pd.DataFrame:
    """Tag each finding with whether its entry is in the clean population, and that entry's split."""
    splits = ctx.splits.set_index("entry_id")["split"]
    out = findings.copy()
    out["split"] = out["entry_id"].map(splits).fillna("")
    out["in_clean_population"] = out["split"] != ""
    burst = set(ctx.tagged["journal_entries"].loc[ctx.tagged["journal_entries"]["harness_burst_day"], "entry_id"])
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
    by_rule = findings.pivot_table(index="rule_id", columns="split", values="finding_id", aggfunc="count", fill_value=0)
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


def analytics(ctx: Context) -> None:
    """Layer 2 on the recorded ledger: integrity, chronology and NSA analytics (natural findings)."""
    from ledgeraudit.layer1.base import LedgerView
    from ledgeraudit.layer2.analytics import build_reference
    from ledgeraudit.layer2.engine import run_layer2
    from ledgeraudit.layer2.integrity import checkpoints
    from ledgeraudit.registry import load_registry

    registry = load_registry()
    reference = build_reference(LedgerView(ctx.tagged), ctx.train_entries, registry)
    anchors = checkpoints(ctx.tagged["audit_events"])
    population = set(ctx.clean["journal_entries"]["entry_id"])
    result = run_layer2(ctx.tagged, registry, reference, anchors, population)
    findings = _population_split(result.findings, ctx)
    out_dir = ctx.outputs / "findings"
    out_dir.mkdir(parents=True, exist_ok=True)
    findings.to_parquet(out_dir / "layer2_natural.parquet", index=False)
    findings.to_csv(out_dir / "layer2_natural.csv", index=False)
    by_rule = findings.pivot_table(index="rule_id", columns="split", values="finding_id", aggfunc="count", fill_value=0)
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
