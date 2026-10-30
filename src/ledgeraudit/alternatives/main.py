"""The `alternatives` step: alternatives to the pre-registered design, run after the test evaluation and labelled
exploratory (docs/analysis_plan.md §12 item 9). Nothing here changes a pre-registered model, threshold or number.

Every alternative is chosen, calibrated and thresholded on train and validation exactly as the pre-registered models
were; the test replicates are then used once, for the comparison tables only.

1. Hyperparameter search: random search, a genetic algorithm and Bayesian optimisation at an equal budget, against
   the pre-registered grid, for the ledger-only and the integrated XGBoost.
2. Other model families as Layer 3: a genetic fuzzy system and naive Bayes (ledger features).
3. Uncertainty: conformal false-positive-rate and false-discovery-rate control, label-conditional prediction sets,
   and fuzzy linguistic grades of the calibrated probability.
4. The sizes of the search spaces behind these choices.
"""

from __future__ import annotations

import json
import logging
import time
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score

from ledgeraudit import split
from ledgeraudit.alternatives import complexity, conformal, fuzzy
from ledgeraudit.alternatives import search as S  # noqa: N812
from ledgeraudit.context import Context
from ledgeraudit.evaluate import exploratory as ex
from ledgeraudit.evaluate.detectors import EvalWorld, any_flag, decision_rules, violation_detected
from ledgeraudit.evaluate.loading import load_clean_world, load_test_worlds
from ledgeraudit.evaluate.run import Settings, average_precision, entry_recall
from ledgeraudit.models import data as D  # noqa: N812
from ledgeraudit.models import train as M  # noqa: N812
from ledgeraudit.models.bundle import ModelBundle, load_bundle
from ledgeraudit.models.data import align
from ledgeraudit.parallel import Pool
from ledgeraudit.paths import features_dir, models_dir
from ledgeraudit.registry import Rule, load_registry
from ledgeraudit.report import alternatives_figures as figs
from ledgeraudit.report.tables import write_table

log = logging.getLogger(__name__)
LABEL = ex.LABEL
# Parameters the search varies that the pre-registered grid held fixed in config.
FIXED_IN_GRID = ("subsample", "colsample_bytree", "reg_lambda")
INPUTS = {"xgboost": "ledger features", "xgboost_integrated": "ledger features + Layer 1/2 flags"}
GRID = "grid (pre-registered)"


def _xgb(params: dict[str, Any], y: np.ndarray, seed: int, n_jobs: int, xgb_cfg: dict[str, Any]) -> Any:
    overrides = {k: params[k] for k in FIXED_IN_GRID if k in params}
    return M.make_xgb(params, float((y == 0).sum() / max(y.sum(), 1)), seed, n_jobs, xgb_cfg | overrides)


def search_model(
    train: M.Dataset,
    columns: list[str],
    folds: list[split.Fold],
    xgb_cfg: dict[str, Any],
    search_cfg: dict[str, Any],
    model_seed: int,
    search_seed: int,
    n_jobs: int,
) -> tuple[pd.DataFrame, float]:
    """Every strategy's proposals for one model, each scored as the grid was (mean average precision over the
    expanding-window folds inside train), and the seconds it took."""
    started = time.perf_counter()

    def objective(params: dict[str, Any]) -> float:
        cv = M.expanding_cv(train, columns, folds, lambda p, y: _xgb(p, y, model_seed, n_jobs, xgb_cfg), [params])
        return float(cv["cv_average_precision"].iloc[0])

    history = S.run_all(
        objective,
        S.space_from_config(search_cfg["space"]),
        int(search_cfg["budget"]),
        int(search_cfg["initial"]),
        search_seed,
        search_cfg["genetic"],
        search_cfg["bayesian"],
    )
    return history, time.perf_counter() - started


def grid_history(trained: M.Trained) -> pd.DataFrame:
    """The pre-registered grid as a search history, in the order it was evaluated."""
    assert trained.cv is not None
    grid = trained.cv.reset_index(drop=True)
    out = pd.DataFrame(
        {
            "method": GRID,
            "evaluation": np.arange(1, len(grid) + 1),
            "objective": grid["cv_average_precision"].to_numpy(dtype=float),
            "cached": False,
        }
    )
    for k in ("max_depth", "learning_rate", "n_estimators", "min_child_weight"):
        out[k] = grid[k].to_numpy()
    out["best_so_far"] = out["objective"].cummax()
    return out


def best_params(history: pd.DataFrame, method: str, names: list[str]) -> dict[str, Any]:
    """The first proposal with the highest objective."""
    rows = history[history["method"] == method]
    best = rows.iloc[int(np.argmax(rows["objective"].to_numpy()))]
    return {k: (int(best[k]) if k in ("max_depth", "n_estimators") else float(best[k])) for k in names}


@dataclass
class Candidate:
    """A Layer 3 model in the comparison: fitted on train, calibrated and thresholded on validation."""

    name: str
    family: str
    inputs: str
    tuning: str
    model: M.Trained


def fit_xgb(
    name: str,
    params: dict[str, Any],
    train: M.Dataset,
    columns: list[str],
    xgb_cfg: dict[str, Any],
    seed: int,
    n_jobs: int,
) -> M.Trained:
    model = _xgb(params, train.y, seed, n_jobs, xgb_cfg).fit(train.x[columns], train.y)
    spw = float((train.y == 0).sum() / max(train.y.sum(), 1))
    return M.Trained(name, model, columns, params=dict(params) | {"scale_pos_weight": spw})


def fuzzy_inputs(bundle: ModelBundle, k: int) -> list[str]:
    """The k ledger features with the largest total gain in the pre-registered ledger-only XGBoost (fitted on train
    only), ties by name."""
    gain = bundle.models["xgboost"].model.get_booster().get_score(importance_type="total_gain")
    ranked = sorted(gain.items(), key=lambda kv: (-kv[1], kv[0]))
    return [name for name, _ in ranked[:k]]


def framework_tau(model: M.Trained, valid: M.Dataset, capacity: float) -> M.Threshold:
    """tau for "rules OR p >= tau" on validation, as for the pre-registered framework."""
    return M.framework_threshold(valid.y, D.rule_flags(valid.x), model.probability(valid.x), capacity)


def validation_row(c: Candidate, valid: M.Dataset, tau: M.Threshold, cv_ap: float) -> dict[str, Any]:
    p = c.model.probability(valid.x)
    return {
        "candidate": c.name,
        "family": c.family,
        "inputs": f"{c.inputs} ({len(c.model.columns)})",
        "tuning": c.tuning,
        "cv_average_precision": cv_ap,
        "validation_average_precision": float(average_precision_score(valid.y, p)),
        "validation_roc_auc": float(roc_auc_score(valid.y, p)),
        "validation_brier": float(brier_score_loss(valid.y, p)),
        "calibration": c.model.calibration_method or "none",
        "framework_tau": tau.value,
        "framework_validation_f2": tau.f2,
        "framework_validation_recall": tau.recall,
    }


def test_row(
    c: Candidate,
    tau: float,
    worlds: list[EvalWorld],
    clean: EvalWorld,
    train_columns: list[str],
    registry: dict[str, Rule],
    settings: Settings,
) -> dict[str, Any]:
    """The framework with this candidate as Layer 3 (its rules OR p >= its tau) on the test replicates and the
    clean world, through the same code as the pre-registered variants, plus the candidate's own PR-AUC."""
    l1, l2 = decision_rules(registry)
    fit = ex.Refit(ex.Variant(c.name, c.tuning), c.model, tau, l1, l2)
    row = ex.evaluate_refit(fit, worlds, clean, train_columns, registry, settings)
    ap = [average_precision(w.y, c.model.probability(align(w.frame, train_columns))) for w in worlds]
    row = {"candidate": row.pop("variant"), **{k: v for k, v in row.items() if k != "description"}}
    return row | {"test_average_precision": float(np.mean(ap)), "test_average_precision_sd": float(np.std(ap))}


def conformal_tables(
    bundle: ModelBundle,
    valid: M.Dataset,
    worlds: list[EvalWorld],
    clean: EvalWorld,
    registry: dict[str, Rule],
    cfg: dict[str, Any],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Conformal outlier tests and prediction sets on the framework model's uncalibrated score."""
    model, columns = bundle.framework, bundle.train_columns
    reference_score = model.score(valid.x)
    reference = reference_score[valid.y == 0]
    l1, l2 = decision_rules(registry)
    rows = []
    procedures = [("conformal p-value <= alpha", "false-positive rate <= alpha", a) for a in cfg["alpha"]]
    procedures += [("Benjamini-Hochberg on conformal p-values", "false discovery rate <= q", q) for q in cfg["fdr"]]
    clean_p = conformal.pvalues(reference, model.score(align(clean.frame, columns)))
    for name, guarantee, level in procedures:
        stats: dict[str, list[float]] = {k: [] for k in ("fpr", "fdr", "entry_recall", "recall", "fw_recall", "flags")}
        for w in worlds:
            x = align(w.frame, columns)
            p = conformal.pvalues(reference, model.score(x))
            flag = p <= level if name.startswith("conformal") else conformal.benjamini_hochberg(p, level)
            y = w.y
            stats["fpr"].append(float(flag[y == 0].mean()))
            stats["fdr"].append(float((flag & (y == 0)).sum() / max(flag.sum(), 1)))
            stats["entry_recall"].append(entry_recall(y, flag.astype(float)))
            stats["recall"].append(float(violation_detected(w, flag, uses_layer2=False).mean()))
            rules = any_flag(x, l1) | any_flag(x, l2)
            stats["fw_recall"].append(float(violation_detected(w, rules | flag, uses_layer2=True).mean()))
            stats["flags"].append(float(flag.sum()))
        clean_flag = clean_p <= level if name.startswith("conformal") else conformal.benjamini_hochberg(clean_p, level)
        rows.append(
            {
                "procedure": name,
                "guarantee": guarantee,
                "level": float(level),
                "test_false_positive_rate": float(np.mean(stats["fpr"])),
                "test_false_positive_rate_max": float(np.max(stats["fpr"])),
                "test_false_discovery_rate": float(np.mean(stats["fdr"])),
                "flags_per_replicate": float(np.mean(stats["flags"])),
                "entry_recall": float(np.mean(stats["entry_recall"])),
                "layer3_violation_recall": float(np.mean(stats["recall"])),
                "framework_violation_recall": float(np.mean(stats["fw_recall"])),
                "clean_world_false_positive_rate": float(clean_flag.mean()),
                "clean_world_flags": int(clean_flag.sum()),
            }
        )
    sets = []
    for alpha in cfg["set_alpha"]:
        acc: dict[str, list[float]] = {
            k: [] for k in ("cov0", "cov1", "only_clean", "only_violation", "both", "empty", "both_violations")
        }
        for w in worlds:
            s = conformal.prediction_sets(reference_score, valid.y, model.score(align(w.frame, columns)), float(alpha))
            y = w.y
            both = s[:, 0] & s[:, 1]
            acc["cov0"].append(float(s[y == 0, 0].mean()))
            acc["cov1"].append(float(s[y == 1, 1].mean()))
            acc["only_clean"].append(float((s[:, 0] & ~s[:, 1]).mean()))
            acc["only_violation"].append(float((~s[:, 0] & s[:, 1]).mean()))
            acc["both"].append(float(both.mean()))
            acc["empty"].append(float((~s[:, 0] & ~s[:, 1]).mean()))
            acc["both_violations"].append(float(y[both].mean()) if both.any() else float("nan"))
        sets.append(
            {
                "alpha": float(alpha),
                "target_coverage_per_class": 1.0 - float(alpha),
                "coverage_clean": float(np.mean(acc["cov0"])),
                "coverage_violation": float(np.mean(acc["cov1"])),
                "share_set_clean_only": float(np.mean(acc["only_clean"])),
                "share_set_violation_only": float(np.mean(acc["only_violation"])),
                "share_set_both_uncertain": float(np.mean(acc["both"])),
                "share_set_empty": float(np.mean(acc["empty"])),
                "violation_rate_in_uncertain_sets": (
                    float(np.nanmean(acc["both_violations"]))
                    if not np.isnan(acc["both_violations"]).all()
                    else float("nan")
                ),
            }
        )
    return pd.DataFrame(rows), pd.DataFrame(sets)


def run(ctx: Context) -> None:
    cfg = ctx.cfg["alternatives"]
    models_cfg = ctx.cfg["models"]
    xgb_cfg = models_cfg["xgboost"]
    capacity = float(models_cfg["review_capacity_share"])
    n_jobs = ctx.cfg.n_jobs
    registry = load_registry()
    bundle = load_bundle(models_dir(ctx))
    tr = D.load_features(features_dir(ctx), "train")
    va = D.align(D.load_features(features_dir(ctx), "validation"), list(tr.columns))
    train_set, valid = D.dataset(tr, "train"), D.dataset(va, "validation")
    folds = split.expanding_folds(
        sorted(set(train_set.fy_month.tolist())), int(ctx.cfg["split"]["cv_min_train_months"])
    )
    seconds: dict[str, float] = {}

    # 1. Search strategies, one worker per model; every fit keeps the configured n_jobs, so the schedule cannot
    # change a result.
    search_cfg = cfg["search"]
    names = list(search_cfg["models"])
    log.info("alternatives: %s search for %s", ", ".join(S.METHODS), ", ".join(names))
    with Pool(min(n_jobs, len(names)), {"train": train_set}) as pool:
        futures = {
            name: pool.submit(
                search_model,
                bundle.models[name].columns,
                folds,
                xgb_cfg,
                search_cfg,
                ctx.run.seed("models", name),
                ctx.run.seed("alternatives", "search", name),
                n_jobs,
                shared="train",
            )
            for name in names
        }
        results = {name: f.result() for name, f in futures.items()}
    histories = []
    for name in names:
        history, took = results[name]
        seconds[f"search {name}"] = round(took, 1)
        histories.append(pd.concat([grid_history(bundle.models[name]), history], ignore_index=True).assign(model=name))
    history = pd.concat(histories, ignore_index=True)
    space_names = list(search_cfg["space"])

    candidates: list[Candidate] = [
        Candidate(
            "integrated XGBoost, grid (pre-registered framework model)",
            "gradient-boosted trees",
            INPUTS["xgboost_integrated"],
            GRID,
            bundle.framework,
        ),
        Candidate(
            "ledger-only XGBoost, grid", "gradient-boosted trees", INPUTS["xgboost"], GRID, bundle.models["xgboost"]
        ),
        Candidate(
            "ledger-only logistic regression",
            "linear",
            INPUTS["xgboost"],
            "grid over C (pre-registered)",
            bundle.models["logistic_regression"],
        ),
    ]
    cv_ap = {c.name: float(c.model.cv["cv_average_precision"].max()) for c in candidates if c.model.cv is not None}
    comparison = []
    for name in names:
        rows = history[history["model"] == name]
        grid_best = float(rows.loc[rows["method"] == GRID, "objective"].max())
        for method in S.METHODS:
            params = best_params(rows, method, space_names)
            label = f"{'integrated' if name == 'xgboost_integrated' else 'ledger-only'} XGBoost, {method} search"
            trained = fit_xgb(
                label, params, train_set, bundle.models[name].columns, xgb_cfg, ctx.run.seed("models", name), n_jobs
            )
            M.calibrate(trained, valid, ctx.run.seed("alternatives", "calibration", label))
            candidates.append(Candidate(label, "gradient-boosted trees", INPUTS[name], f"{method} search", trained))
            m_rows = rows[rows["method"] == method]
            cv_ap[label] = float(m_rows["objective"].max())
            reached = m_rows.index[m_rows["best_so_far"].to_numpy() >= grid_best]
            comparison.append(
                {
                    "model": name,
                    "method": method,
                    "proposals": len(m_rows),
                    "refits_needed": int((~m_rows["cached"].astype(bool)).sum()),
                    "best_cv_average_precision": cv_ap[label],
                    "grid_best_cv_average_precision": grid_best,
                    "difference_to_grid": cv_ap[label] - grid_best,
                    "proposals_to_reach_grid_best": int(m_rows.loc[reached[0], "evaluation"]) if len(reached) else -1,
                    "best_parameters": json.dumps(params, sort_keys=True),
                }
            )

    # 2. Genetic fuzzy system and naive Bayes on ledger features.
    fz = cfg["fuzzy"]
    inputs = fuzzy_inputs(bundle, int(fz["inputs"]))
    started = time.perf_counter()
    gfs = fuzzy.GeneticFuzzyClassifier(
        n_rules=int(fz["rules"]),
        population=int(fz["population"]),
        generations=int(fz["generations"]),
        tournament=int(fz["tournament"]),
        elite=int(fz["elite"]),
        dont_care=float(fz["dont_care"]),
        crossover=float(fz["crossover"]),
        parsimony=float(fz["parsimony"]),
        random_state=ctx.run.seed("alternatives", "fuzzy"),
    ).fit(train_set.x[inputs], train_set.y)
    seconds["genetic fuzzy system"] = round(time.perf_counter() - started, 1)
    fuzzy_model = M.Trained("genetic fuzzy system", gfs, inputs, params={k: fz[k] for k in sorted(fz)})
    M.calibrate(fuzzy_model, valid, ctx.run.seed("alternatives", "calibration", "fuzzy"))
    candidates.append(
        Candidate(
            "ledger-only genetic fuzzy system",
            "fuzzy rule base tuned by a genetic algorithm",
            "top ledger features by XGBoost gain",
            f"genetic algorithm, {int(fz['population'])} x {int(fz['generations'])} generations",
            fuzzy_model,
        )
    )
    base_cols = bundle.columns["base"]
    nb = M.Trained("naive Bayes", complexity.naive_bayes(ctx.run.seed("alternatives", "naive_bayes")), base_cols)
    nb.model.fit(train_set.x[base_cols], train_set.y)
    M.calibrate(nb, valid, ctx.run.seed("alternatives", "calibration", "naive_bayes"))
    candidates.append(
        Candidate("ledger-only naive Bayes", "Bayesian network, naive structure", INPUTS["xgboost"], "none", nb)
    )

    taus = {c.name: framework_tau(c.model, valid, capacity) for c in candidates}
    validation = pd.DataFrame(
        [validation_row(c, valid, taus[c.name], cv_ap.get(c.name, float("nan"))) for c in candidates]
    )
    validation_ap = dict(
        zip(validation["candidate"], validation["validation_average_precision"].astype(float), strict=True)
    )
    for row in comparison:
        label = (
            f"{'integrated' if row['model'] == 'xgboost_integrated' else 'ledger-only'} XGBoost, {row['method']} search"
        )
        row["validation_average_precision"] = validation_ap[label]

    # 3. Test replicates, once per candidate.
    log.info("alternatives: %d Layer 3 candidates on the test replicates", len(candidates))
    worlds, _ = load_test_worlds(ctx, registry, bundle)
    clean = load_clean_world(ctx, registry, bundle)
    ev = ctx.cfg["evaluation"]
    settings = Settings(
        int(ev["bootstrap_resamples"]), ctx.run.seed("evaluation"), 0, int(ev["sampling"]["repetitions"])
    )
    columns = list(bundle.train_columns)
    test = pd.DataFrame(
        [test_row(c, taus[c.name].value, worlds, clean, columns, registry, settings) for c in candidates]
    )

    outlier, sets = conformal_tables(bundle, valid, worlds, clean, registry, cfg["conformal"])
    pooled = [align(w.frame, columns) for w in worlds]
    p = np.concatenate([bundle.framework.probability(x) for x in pooled])
    bounds = [M.probability_interval(bundle.framework, x) for x in pooled]
    grades = fuzzy.grade_table(
        np.concatenate([w.y for w in worlds]),
        p,
        np.concatenate([b[0] for b in bounds]),
        np.concatenate([b[1] for b in bounds]),
        [float(v) for v in cfg["grades"]["breakpoints"]],
        len(worlds),
    )
    sizes = complexity.complexity_table(
        len(bundle.models["xgboost"].cv) if bundle.models["xgboost"].cv is not None else 0,
        len(base_cols),
        len(inputs),
        int(fz["rules"]),
        int(fz["population"]) * (int(fz["generations"]) + 1),
        int(search_cfg["budget"]),
    )

    _write(ctx, history, pd.DataFrame(comparison), validation, test, gfs, outlier, sets, grades, sizes, len(worlds))
    ctx.run.write_metrics(
        "alternatives",
        {
            "search_comparison": comparison,
            "validation": validation.to_dict("records"),
            "test": test.to_dict("records"),
            "fuzzy_inputs": inputs,
            "fuzzy_rules": gfs.rules().to_dict("records"),
            "conformal_outlier": outlier.to_dict("records"),
            "conformal_sets": sets.to_dict("records"),
            "linguistic_grades": grades.to_dict("records"),
            "seconds": seconds,
        },
    )


def _write(
    ctx: Context,
    history: pd.DataFrame,
    comparison: pd.DataFrame,
    validation: pd.DataFrame,
    test: pd.DataFrame,
    gfs: fuzzy.GeneticFuzzyClassifier,
    outlier: pd.DataFrame,
    sets: pd.DataFrame,
    grades: pd.DataFrame,
    sizes: pd.DataFrame,
    replicates: int,
) -> None:
    out = ctx.tables_dir
    tables = [
        (
            history,
            "search_history",
            "every proposal of each hyperparameter search strategy (mean average precision over the four "
            "expanding-window folds inside train; cached = a repeated point, not refitted)",
            4,
        ),
        (
            comparison,
            "search_comparison",
            "random search, genetic algorithm and Bayesian optimisation at an equal number of proposals against the "
            "pre-registered 16-point grid (cross-validation inside train; validation AP after refitting on train and "
            "calibrating on validation; -1 = never reached the grid's best)",
            4,
        ),
        (
            validation,
            "alternatives_validation",
            "Layer 3 candidates on the validation world, the data every model choice was made on: average precision, "
            "ROC-AUC and Brier score of the calibrated probability, and tau of the framework rule (rules OR p >= tau) "
            "chosen by F2 with at most the review capacity flagged",
            4,
        ),
        (
            test,
            "alternatives_test",
            f"the framework with each Layer 3 candidate (its validation tau) on the {replicates} test replicates and "
            "the uninjected clean world; recall CI from the replicate-stratified bootstrap",
            4,
        ),
        (
            gfs.rules(),
            "fuzzy_rule_base",
            "the rule base the genetic algorithm learned (inputs as train percentiles)",
            3,
        ),
        (
            gfs.membership_table(),
            "fuzzy_membership_functions",
            "learned membership functions: train-percentile peaks of low, medium and high per input",
            3,
        ),
        (gfs.history_, "fuzzy_ga_convergence", "genetic fuzzy system: fitness per generation on train", 4),
        (
            outlier,
            "conformal_outlier",
            f"conformal outlier p-values from the framework model's score, with the clean validation entries as "
            f"reference: realised false-positive and false-discovery rates on the {replicates} test replicates and "
            "the clean world against their guaranteed levels",
            4,
        ),
        (
            sets,
            "conformal_prediction_sets",
            "label-conditional conformal prediction sets calibrated on the validation world: per-class coverage on "
            f"the {replicates} test replicates and the share of entries whose set is uncertain (both labels)",
            4,
        ),
        (
            grades,
            "linguistic_grades",
            f"fuzzy linguistic grades of the framework model's calibrated probability on the {replicates} test "
            "replicates: observed violation rate per dominant grade, membership-weighted rate, and the share whose "
            "bootstrap interval ends fall in different grades",
            4,
        ),
        (
            sizes,
            "search_space_complexity",
            "sizes of the search spaces behind the design choices (exact counts; DAGs by Robinson's recurrence)",
            1,
        ),
    ]
    for frame, name, caption, digits in tables:
        prefix = "" if name == "search_space_complexity" else LABEL
        write_table(frame, out, name, prefix + caption, digits=digits)
    figs.search_convergence(history, ctx)
    figs.fuzzy_convergence(gfs.history_, ctx)
    figs.alternatives_comparison(validation, test, ctx)
    figs.conformal_rates(outlier, ctx)
