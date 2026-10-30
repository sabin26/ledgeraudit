"""Steps `features` and `train`: entry features for every world, and the models fitted on train and calibrated
and thresholded on validation."""

from __future__ import annotations

import json
import logging

import pandas as pd

from ledgeraudit import split
from ledgeraudit.context import Context
from ledgeraudit.inject.pipeline import WorldSpec, world_specs
from ledgeraudit.models.bundle import ModelBundle, save_bundle
from ledgeraudit.paths import features_dir, models_dir, worlds_dir
from ledgeraudit.report.tables import write_table

log = logging.getLogger(__name__)


def features(ctx: Context) -> None:
    """Entry-level, point-in-time features for every world (labels are attached for evaluation only)."""
    timings, columns = world_features(ctx, world_specs(ctx.cfg))
    ctx.run.write_metrics("features", {"seconds": timings, "columns": columns})


def world_features(ctx: Context, specs: list[WorldSpec]) -> tuple[dict[str, float], int]:
    """Write the feature table of each world in `specs`; returns seconds per world and the number of columns."""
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
    for spec in specs:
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
    return timings, int(frame.shape[1])


def train(ctx: Context) -> None:
    """Fit IF, ECOD, LR and XGBoost variants on train; calibrate and choose thresholds on validation."""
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
    bundle = ModelBundle(
        trained, framework, {"base": base_cols, "integrated": integrated, "no_kind": no_kind}, list(tr.columns)
    )
    record = save_bundle(bundle, models_dir(ctx), ctx.run.run_id)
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
            "bundle": {k: record[k] for k in ("sha256", "versions", "models")},
        },
    )
