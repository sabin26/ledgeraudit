"""The pipeline steps called by the CLI. Each writes its tables, figures and metrics."""

from __future__ import annotations

import json
import logging
from pathlib import Path

import pandas as pd

from ledgeraudit import baseline as base
from ledgeraudit import clean as cleaning
from ledgeraudit import split
from ledgeraudit.context import Context
from ledgeraudit.inject.pipeline import WorldSpec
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


def world_specs(ctx: Context) -> list[WorldSpec]:
    """The worlds of the main analysis: clean, train, validation and R test replicates."""
    from ledgeraudit.config import derive_seed

    rate = float(ctx.cfg["injection"]["rate"])
    specs = [
        WorldSpec("clean", "none", 0, 0.0, 1.0, derive_seed(ctx.cfg.seed, "world", "clean")),
        WorldSpec("train", "train", 0, rate, 1.0, derive_seed(ctx.cfg.seed, "world", "train")),
        WorldSpec("validation", "validation", 0, rate, 1.0, derive_seed(ctx.cfg.seed, "world", "validation")),
    ]
    for r in range(1, int(ctx.cfg["injection"]["test_replicates"]) + 1):
        specs.append(WorldSpec(f"test-r{r:02d}", "test", r, rate, 1.0, derive_seed(ctx.cfg.seed, "world", "test", r)))
    return specs


def worlds_dir(ctx: Context) -> Path:
    path = ctx.work_dir / "worlds"
    path.mkdir(parents=True, exist_ok=True)
    return path


def inject(ctx: Context) -> None:
    """Inject violations into the train, validation and test-replicate worlds, run Layers 1 and 2 on each,
    and test that injected entries are not distinguishable from real ones on artefact columns."""
    from ledgeraudit.inject import worlds
    from ledgeraudit.inject.base import fit_train_model
    from ledgeraudit.inject.catalogue import CATALOGUE
    from ledgeraudit.inject.distinguish import artefact_features, distinguishability
    from ledgeraudit.registry import load_registry
    from ledgeraudit.report.figures import CATEGORICAL, new_figure, save_figure

    registry = load_registry()
    splits = ctx.splits
    train_entries = set(splits.loc[splits["split"] == "train", "entry_id"])
    clean_population = set(ctx.clean["journal_entries"]["entry_id"])
    model = fit_train_model(ctx.tagged, train_entries)
    for spec in world_specs(ctx):
        ctx.run.seeds[f"world/{spec.name}"] = spec.seed
    ctx.run._write_seeds()
    specs = world_specs(ctx)
    ordered = [s for s in specs if s.split == "train"] + [s for s in specs if s.split != "train"]
    # Layer 2 reference statistics (materiality, NSA 520 expectations, pair rarity) from the recorded train
    # months, before any injection, applied unchanged to every world.
    reference = reference_for(ctx, ctx.tagged, registry)
    logs, timings, distinguish_rows = [], [], []
    vocabulary = set(
        ctx.tagged["journal_lines"].loc[ctx.tagged["journal_lines"]["entry_id"].isin(train_entries), "description"]
    )
    for spec in ordered:
        split_entries = (
            splits[splits["split"] == spec.split] if spec.split in ("train", "validation", "test") else splits.iloc[0:0]
        )
        result, _ = worlds.process(
            ctx.tagged,
            spec,
            split_entries,
            model,
            registry,
            reference,
            clean_population,
            train_entries,
            keep_world=spec.name in ("train", "test-r01"),
        )
        worlds.save(result, worlds_dir(ctx) / spec.name)
        logs.append(result.injection_log)
        timings.append({"world": spec.name, "seconds": result.seconds, "injections": len(result.injection_log)})
        if result.world is not None:
            entries = set(split_entries["entry_id"]) | set(result.new_entries["entry_id"])
            feats = artefact_features(result.world, entries, vocabulary)
            positives = set(result.labels["entry_id"])
            new = set(result.new_entries["entry_id"])
            for subset, pos, frame in (
                ("all injected entries", positives, feats),
                ("new injected entries only", new, feats[~feats["entry_id"].isin(positives - new)]),
            ):
                stats = distinguishability(frame, pos, ctx.cfg.seed)
                distinguish_rows.append({"world": spec.name, "comparison": subset} | stats)
        del result
    injection_log = pd.concat(logs, ignore_index=True)
    out = ctx.outputs / "injection"
    out.mkdir(parents=True, exist_ok=True)
    flat = injection_log.copy()
    flat["parameters"] = flat["parameters"].map(lambda p: json.dumps(p, sort_keys=True, default=str))
    flat.to_parquet(out / "injection_log.parquet", index=False)
    csv = flat.copy()
    for col in ("expected_rules", "entries", "documents", "lines", "movements", "payments", "audit_events"):
        csv[col] = csv[col].map(lambda v: json.dumps(list(v)))
    csv.to_csv(out / "injection_log.csv", index=False)
    catalogue = pd.DataFrame(
        [
            {
                "type": v.code,
                "name": v.name,
                "target_layer": v.target_layer,
                "violated_rule": v.rule_id or "none (designed to evade every rule)",
                "rules_it_may_trigger": ", ".join(sorted(v.expected_rules)) or "none",
                "phase": v.phase,
                "carrier_pool": v.pool,
            }
            for v in CATALOGUE
        ]
    )
    variants = injection_log.groupby("violation_type")["variant"].agg(lambda s: "; ".join(sorted(set(s))))
    catalogue["variants_injected"] = catalogue["type"].map(variants).fillna("")
    write_table(
        catalogue,
        ctx.tables_dir,
        "violation_catalogue",
        "Violation catalogue: target layer, violated rule, rules each type may trigger, injected variants",
    )
    composition = injection_log.pivot_table(
        index="violation_type", columns="split", values="injection_id", aggfunc="count", fill_value=0
    ).reset_index()
    test_logs = injection_log[injection_log["split"] == "test"]
    composition["test_per_replicate_mean"] = (
        composition["violation_type"]
        .map(test_logs.groupby("violation_type").size() / max(test_logs["replicate"].nunique(), 1))
        .round(1)
    )
    write_table(
        composition,
        ctx.tables_dir,
        "injection_composition",
        "Injected violations per type and split (test summed over replicates)",
        digits=1,
    )
    fig, ax = new_figure(10, 3.6)
    pivot = composition.set_index("violation_type")
    x = range(len(pivot))
    bottom = pd.Series(0.0, index=pivot.index)
    for i, split_name in enumerate(["train", "validation", "test"]):
        if split_name in pivot:
            ax.bar(
                x,
                pivot[split_name],
                bottom=bottom,
                width=0.7,
                color=CATEGORICAL[i],
                label=split_name,
                edgecolor="#fcfcfb",
                linewidth=0.8,
            )
            bottom += pivot[split_name]
    ax.set_xticks(list(x), pivot.index, rotation=90)
    ax.set_ylabel("Injected violations")
    ax.legend(ncols=3, loc="upper right")
    ax.set_title("Injected violations by type and split", loc="left")
    save_figure(
        fig,
        ctx.figures_dir,
        "injection_composition",
        "Composition of injected violations by type and split (test: 10 replicates summed). "
        "Source: injection log, hybrid dataset.",
        ctx.run.figures_dir(),
    )
    write_table(
        pd.DataFrame(distinguish_rows),
        ctx.tables_dir,
        "distinguishability",
        "Distinguishability test: cross-validated ROC-AUC of a classifier on artefact columns only "
        "(chance = 0.5), with bootstrap 95 % CI",
        digits=3,
    )
    write_table(
        pd.DataFrame(timings),
        ctx.tables_dir,
        "world_timings",
        "Seconds to build and check each world",
        digits=1,
    )
    ctx.run.write_metrics(
        "inject",
        {
            "injections_per_world": dict(
                zip([t["world"] for t in timings], [t["injections"] for t in timings], strict=True)
            ),
            "distinguishability": distinguish_rows,
            "test_instances_per_type": test_logs.groupby("violation_type").size().to_dict(),
        },
    )


def features_dir(ctx: Context) -> Path:
    path = ctx.work_dir / "features"
    path.mkdir(parents=True, exist_ok=True)
    return path


def features(ctx: Context) -> None:
    """Entry-level, point-in-time features for every world (labels are attached for evaluation only)."""
    import time

    from ledgeraudit.clean import burst_days
    from ledgeraudit.features.build import build_reference, entry_features
    from ledgeraudit.inject import worlds

    base = ctx.tagged
    population = set(ctx.clean["journal_entries"]["entry_id"])
    split_of = ctx.splits.set_index("entry_id")["split"]
    bursts = set(burst_days(ctx.raw))
    # Medians, historical costs and account-pair rarities come from the recorded train months (no injections).
    reference = build_reference(base, set(split_of[split_of == "train"].index))
    timings = {}
    for spec in world_specs(ctx):
        started = time.perf_counter()
        directory = worlds_dir(ctx) / spec.name
        tables = worlds.load_tables(base, directory)
        new = worlds.load_frame(directory, "new_entries")
        labels = worlds.load_frame(directory, "labels")
        findings = worlds.load_frame(directory, "findings")
        pop = population | set(new["entry_id"])
        frame = entry_features(tables, pop, reference, bursts, findings)
        splits = split_of.reindex(frame.index)
        splits = splits.fillna(new.set_index("entry_id")["split"].reindex(frame.index))
        frame["split"] = splits.fillna("").astype("str")
        positives = labels.set_index("entry_id")["violation_types"] if len(labels) else pd.Series(dtype="object")
        frame["label"] = frame.index.isin(positives.index).astype("int64")
        frame["violation_types"] = [",".join(positives[e]) if e in positives.index else "" for e in frame.index]
        je = tables["journal_entries"].set_index("entry_id")
        frame["fy_month_meta"] = (je.loc[frame.index, "bs_month"].to_numpy() - 4) % 12 + 1
        frame["business_date"] = je.loc[frame.index, "business_date_ad"].to_numpy()
        frame["branch_code"] = je.loc[frame.index, "branch_code"].to_numpy()
        frame["document_kind"] = je.loc[frame.index, "document_kind"].to_numpy()
        frame["world"] = spec.name
        frame.to_parquet(features_dir(ctx) / f"{spec.name}.parquet")
        timings[spec.name] = round(time.perf_counter() - started, 1)
        log.info(
            "features %s: %d entries x %d columns in %.1fs",
            spec.name,
            len(frame),
            frame.shape[1],
            timings[spec.name],
        )
    ctx.run.write_metrics("features", {"seconds": timings, "columns": int(frame.shape[1])})


def models_dir(ctx: Context) -> Path:
    path = ctx.work_dir / "models"
    path.mkdir(parents=True, exist_ok=True)
    return path


def train(ctx: Context) -> None:
    """Fit IF, ECOD, LR and XGBoost variants on train; calibrate and choose thresholds on validation."""
    import pickle

    from sklearn.metrics import average_precision_score, roc_auc_score

    from ledgeraudit.models import data as D  # noqa: N812
    from ledgeraudit.models import train as M  # noqa: N812

    cfg = ctx.cfg["models"]
    capacity = float(cfg["review_capacity_share"])
    tr = D.load_features(features_dir(ctx), "train")
    va = D.align(D.load_features(features_dir(ctx), "validation"), list(tr.columns))
    train_set, valid = D.dataset(tr, "train"), D.dataset(va, "validation")
    base_cols, integrated, no_kind = (
        D.columns(tr, "base"),
        D.columns(tr, "integrated"),
        D.columns(tr, "no_kind"),
    )
    months = sorted(set(train_set.fy_month.tolist()))
    folds = split.expanding_folds(months, int(ctx.cfg["split"]["cv_min_train_months"]))
    n_jobs = ctx.cfg.n_jobs
    trained: dict[str, M.Trained] = {}
    trained["isolation_forest"] = M.isolation_forest(
        train_set, base_cols, cfg["isolation_forest"], ctx.run.seed("models", "isolation_forest"), n_jobs
    )
    trained["ecod"] = M.ecod(train_set, base_cols, n_jobs)
    trained["logistic_regression"] = M.logistic(
        train_set,
        base_cols,
        folds,
        cfg["logistic_regression"]["C_grid"],
        ctx.run.seed("models", "logistic_regression"),
    )
    for name, cols in (
        ("xgboost", base_cols),
        ("xgboost_integrated", integrated),
        ("xgboost_no_kind", no_kind),
    ):
        trained[name] = M.xgboost(train_set, cols, folds, cfg["xgboost"], ctx.run.seed("models", name), n_jobs, name)
        log.info("trained %s: %s", name, trained[name].params)
    if_train = trained["isolation_forest"].score(train_set.x)
    tr_if = train_set.x.assign(if_score=if_train)
    va_if = valid.x.assign(if_score=trained["isolation_forest"].score(valid.x))
    trained["if_xgboost"] = M.xgboost(
        M.Dataset(tr_if, train_set.y, train_set.fy_month),
        [*base_cols, "if_score"],
        folds,
        cfg["xgboost"],
        ctx.run.seed("models", "if_xgboost"),
        n_jobs,
        "if_xgboost",
    )
    calibration = []
    for name in ("logistic_regression", "xgboost", "xgboost_integrated", "xgboost_no_kind", "if_xgboost"):
        data = M.Dataset(va_if, valid.y, valid.fy_month) if name == "if_xgboost" else valid
        calibration.append(M.calibrate(trained[name], data, ctx.run.seed("calibration", name)))
    for name in ("xgboost", "xgboost_integrated"):
        seeds = [ctx.run.seed("bootstrap", name, i) for i in range(int(cfg["bootstrap_retrains"]))]
        M.bootstrap_retrains(trained[name], train_set, valid, cfg["xgboost"], seeds, n_jobs)
    rows = []
    for name, model in trained.items():
        x = va_if if name == "if_xgboost" else valid.x
        score = model.probability(x)
        model.threshold = M.f2_threshold(valid.y, score, capacity)
        rows.append(
            {
                "model": name,
                "validation_average_precision": average_precision_score(valid.y, score),
                "validation_roc_auc": roc_auc_score(valid.y, score),
                "threshold": model.threshold.value,
                "validation_f2": model.threshold.f2,
                "validation_recall": model.threshold.recall,
                "validation_precision": model.threshold.precision,
                "validation_flagged_share": model.threshold.flagged_share,
                "calibration": model.calibration_method or "none (score)",
            }
        )
    rules = D.rule_flags(valid.x)
    framework = M.framework_threshold(valid.y, rules, trained["xgboost_integrated"].probability(valid.x), capacity)
    rows.append(
        {
            "model": "framework (rules OR xgboost_integrated >= tau)",
            "validation_average_precision": float("nan"),
            "validation_roc_auc": float("nan"),
            "threshold": framework.value,
            "validation_f2": framework.f2,
            "validation_recall": framework.recall,
            "validation_precision": framework.precision,
            "validation_flagged_share": framework.flagged_share,
            "calibration": trained["xgboost_integrated"].calibration_method,
        }
    )
    with open(models_dir(ctx) / "trained.pkl", "wb") as handle:
        pickle.dump(
            {
                "models": trained,
                "framework_threshold": framework,
                "columns": {"base": base_cols, "integrated": integrated, "no_kind": no_kind},
                "train_columns": list(tr.columns),
            },
            handle,
        )
    for name in ("xgboost", "xgboost_integrated"):
        trained[name].model.save_model(str(models_dir(ctx) / f"{name}.json"))
    validation = pd.DataFrame(rows)
    write_table(
        validation,
        ctx.tables_dir,
        "validation_metrics",
        f"Model selection on the validation world only: average precision, ROC-AUC and the F2-optimal "
        f"threshold with at most {capacity:.0%} of entries flagged",
        digits=4,
    )
    hyper = pd.DataFrame(
        [
            {
                "model": n,
                "parameters": json.dumps(m.params, sort_keys=True),
                "cv_average_precision": (
                    float(m.cv["cv_average_precision"].max()) if m.cv is not None else float("nan")
                ),
            }
            for n, m in trained.items()
        ]
    )
    write_table(
        hyper,
        ctx.tables_dir,
        "hyperparameters",
        "Chosen hyperparameters (expanding-window CV over BS months in train, 4 folds, average precision)",
        digits=4,
    )
    cv_rows = [m.cv.assign(model=n) for n, m in trained.items() if m.cv is not None]
    write_table(
        pd.concat(cv_rows, ignore_index=True),
        ctx.tables_dir,
        "cv_results",
        "Expanding-window cross-validation inside train: every grid point",
        digits=4,
    )
    write_table(
        pd.concat(calibration, ignore_index=True),
        ctx.tables_dir,
        "calibration_choice",
        "Calibration method chosen by 5-fold cross-validated Brier score on validation",
        digits=5,
    )
    ctx.run.write_metrics(
        "train",
        {
            "validation": validation.to_dict("records"),
            "framework_threshold": framework.__dict__,
            "train_entries": len(train_set.y),
            "train_positives": int(train_set.y.sum()),
            "validation_entries": len(valid.y),
            "validation_positives": int(valid.y.sum()),
            "features": {"base": len(base_cols), "integrated": len(integrated), "no_kind": len(no_kind)},
            "folds": [f.__dict__ for f in folds],
        },
    )


def evaluate(ctx: Context) -> None:
    """Test-world evaluation, sampling baseline, H1 verdict, ablations, robustness and error analysis."""
    from ledgeraudit.evaluate.main import run

    run(ctx)


def explain(ctx: Context) -> None:
    """SHAP, stability, fidelity, transparent vs opaque outputs, the H2 rubric and false-positive analysis."""
    from ledgeraudit.explain.main import run

    run(ctx)


def tableau(ctx: Context) -> None:
    """Tidy extracts for the Tableau dashboard (docs/tableau_dashboard_spec.md)."""
    import pickle

    from ledgeraudit.evaluate.main import _clean_world, _test_worlds
    from ledgeraudit.registry import load_registry
    from ledgeraudit.report import findings_report
    from ledgeraudit.report import tableau as tb

    registry = load_registry()
    with open(models_dir(ctx) / "trained.pkl", "rb") as handle:
        trained = pickle.load(handle)
    worlds, _ = _test_worlds(ctx, registry, trained)
    clean_world = _clean_world(ctx, registry, trained)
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
