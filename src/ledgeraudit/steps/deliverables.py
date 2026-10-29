"""Steps `tableau` and `report`: the Tableau extracts, the findings deliverable, the HTML violation report, the
ablation and runtime tables and the results summary."""

from __future__ import annotations

import pandas as pd

from ledgeraudit.context import Context
from ledgeraudit.paths import models_dir
from ledgeraudit.report.tables import write_table


def tableau(ctx: Context) -> None:
    """Tidy extracts for the Tableau dashboard (docs/tableau_dashboard_spec.md)."""
    from ledgeraudit.evaluate.loading import load_clean_world, load_test_worlds
    from ledgeraudit.models.bundle import load_bundle
    from ledgeraudit.registry import load_registry
    from ledgeraudit.report import findings_report
    from ledgeraudit.report import tableau as tb

    registry = load_registry()
    bundle = load_bundle(models_dir(ctx))
    worlds, _ = load_test_worlds(ctx, registry, bundle)
    clean_world = load_clean_world(ctx, registry, bundle)
    journal = ctx.raw["journal_entries"]
    findings = tb.findings_extract(findings_report.collect(ctx.outputs / "findings", journal))
    extracts = {
        "findings": findings,
        "entry_risk_scores": tb.entry_scores([clean_world, *worlds], journal),
        "monthly_kpis_by_branch": tb.monthly_kpis(pd.read_csv(ctx.tables_dir / "eda_monthly_kpis.csv"), findings),
        "rule_coverage": tb.rule_coverage(pd.read_csv(ctx.tables_dir / "rule_registry.csv"), findings),
        "sampling_comparison": tb.sampling_extract(pd.read_parquet(ctx.work_dir / "sampling_detail.parquet")),
        "recall_by_type": tb.recall_by_type(pd.read_csv(ctx.tables_dir / "per_type_recall.csv")),
        "shap_global": pd.read_csv(ctx.tables_dir / "shap_global_importance.csv"),
        "shap_local": tb.shap_local(pd.read_parquet(ctx.outputs / "findings" / "test_replicates_transparent.parquet")),
    }
    tb.write(ctx.outputs / "tableau", extracts)
    ctx.run.write_metrics("tableau", {name: len(frame) for name, frame in extracts.items()})


def report(ctx: Context) -> None:
    """findings.parquet/.csv, the HTML violation report, ablation and runtime tables, and results_summary.md."""
    from ledgeraudit.registry import load_registry
    from ledgeraudit.report import findings_report, summary
    from ledgeraudit.report.evaluation_figures import runtime_figure

    registry = load_registry()
    out = ctx.outputs / "findings"
    findings = findings_report.collect(out, ctx.raw["journal_entries"])
    findings.to_parquet(out / "findings.parquet", index=False)
    findings.to_csv(out / "findings.csv", index=False)
    html = findings_report.violation_report(findings, ctx.raw, registry)
    (out / "violation_report.html").write_text(html, encoding="utf-8")
    main = pd.read_csv(ctx.tables_dir / "main_metrics.csv").set_index("detector")
    types = pd.read_csv(ctx.tables_dir / "per_type_recall.csv")
    subtle = types[types["violation_type"].isin(summary.SUBTLE)]
    ablation_rows = [
        ("L1", "Layer 1 rules alone"),
        ("L2", "Layer 2 checks alone"),
        ("L1+L2", "Layers 1 + 2"),
        ("isolation_forest", "Isolation Forest"),
        ("ecod", "ECOD"),
        ("logistic_regression", "logistic regression"),
        ("xgboost", "XGBoost, ledger features"),
        ("if_xgboost", "XGBoost + Isolation Forest score"),
        ("xgboost_integrated", "XGBoost with Layer 1/2 flag features"),
        ("xgboost_no_kind", "XGBoost without document-kind features"),
        ("framework", "full framework"),
        ("framework, secondary rules downgraded", "framework, secondary-cited rules downgraded"),
    ]
    ablations = pd.DataFrame(
        [
            {
                "detector": name,
                "description": text,
                "violation_recall": main.loc[name, "violation_recall"],
                "recall_ci_low": main.loc[name, "recall_ci_low"],
                "recall_ci_high": main.loc[name, "recall_ci_high"],
                "subtle_type_recall": float(subtle[name].mean()) if name in subtle else float("nan"),
                "entry_precision": main.loc[name, "entry_precision"],
                "entry_f1": main.loc[name, "entry_f1"],
                "pr_auc": main.loc[name, "pr_auc"],
            }
            for name, text in ablation_rows
        ]
    )
    write_table(
        ablations,
        ctx.tables_dir,
        "ablations",
        "Ablations on the 10 test replicates: violation recall with 95 % CI, mean recall over the subtle types "
        "V24-V30, entry-level precision, F1 and PR-AUC",
        digits=3,
    )
    timings = summary.step_timings(ctx.outputs, ctx.timings)
    runtime = pd.DataFrame({"step": list(timings), "seconds": list(timings.values())})
    write_table(runtime, ctx.tables_dir, "runtime", "Runtime per pipeline step (seconds, one laptop run)", digits=1)
    runtime_figure(runtime, ctx)
    text = summary.build(ctx.outputs, timings)
    (ctx.outputs / "results_summary.md").write_text(text, encoding="utf-8")
    ctx.run.write_metrics("report", {"findings": len(findings), "runtime_seconds": timings})
