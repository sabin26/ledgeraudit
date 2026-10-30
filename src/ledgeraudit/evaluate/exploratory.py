"""Analyses added after the pre-registered test evaluation (docs/analysis_plan.md §12), labelled exploratory
wherever they appear. None changes a pre-registered model, feature, rule, calibration, threshold or metric.
Refitted variants keep the main model's hyperparameters and calibration method; their thresholds are chosen on
the validation world, never on test.

- What Layer 3 adds to Layers 1 + 2 (recall on the violations the rules miss).
- Risk-based journal-entry testing (NSA 240) at equal review effort, as a stronger baseline than sampling.
- Two-way cluster bootstrap over replicates and business days of the shared test ledger.
- Ranking ties: calibrated-probability resolution and recall@k under other tie-breaks.
- Variants of the framework model: flag features restricted, time-position features removed, Platt
  calibration, and the ledger-only model as Layer 3.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from ledgeraudit.baseline_sampling import sampling
from ledgeraudit.evaluate import metrics
from ledgeraudit.evaluate.detectors import EvalWorld, any_flag, decision_rules, recall_at_k, violation_detected
from ledgeraudit.evaluate.run import ENTRY_METRICS, EntryMetrics, Settings, entry_precision, fp_per_1000
from ledgeraudit.features.build import FLAG_PREFIX
from ledgeraudit.inject.catalogue import SUBTLE
from ledgeraudit.models import train as train_mod
from ledgeraudit.models.bundle import ModelBundle
from ledgeraudit.models.data import align
from ledgeraudit.registry import Rule

LABEL = "Exploratory (post hoc, not pre-registered): "
RULE_FLAG = f"{FLAG_PREFIX}L"  # per-rule flag columns: flag_L1-..., flag_L2-...
AGGREGATES = ("flag_l1_decision", "flag_l2_decision", "flag_total", "flag_je_risk_score")
TIME_POSITION = ("fy_month", "days_to_month_end")


def _stat(groups: list[np.ndarray], settings: Settings) -> dict[str, float]:
    return metrics.replicate_bootstrap(groups, np.mean, settings.resamples, settings.seed)


def _subtle(world: EvalWorld) -> np.ndarray:
    return world.log["violation_type"].isin(SUBTLE).to_numpy()


def layer3_increment(
    worlds: list[EvalWorld], detected: dict[str, list[np.ndarray]], settings: Settings
) -> pd.DataFrame:
    """What Layer 3 adds to Layers 1 + 2, from the pre-registered detections: the share of all violations found
    only through Layer 3, recall on the violations the rules miss, and recall on the subtle types (mean over
    replicates, replicate-stratified bootstrap CI)."""
    fw, rules = detected["framework"], detected["L1+L2"]
    subtle = [_subtle(w) for w in worlds]
    measures: list[tuple[str, list[np.ndarray], str]] = [
        ("framework recall, all violations", [f.astype(float) for f in fw], "pre-registered primary metric"),
        ("Layers 1 + 2 recall, all violations", [r.astype(float) for r in rules], "deterministic layers only"),
        (
            "violations found only through Layer 3 (share of all)",
            [(f & ~r).astype(float) for f, r in zip(fw, rules, strict=True)],
            "framework minus Layers 1 + 2",
        ),
        (
            "Layer 3 incremental recall: violations Layers 1 + 2 miss",
            [f[~r].astype(float) for f, r in zip(fw, rules, strict=True)],
            "the evidence for Layer 3",
        ),
        (
            "framework recall, subtle types V24-V30",
            [f[s].astype(float) for f, s in zip(fw, subtle, strict=True)],
            "no deterministic rule by design",
        ),
        (
            "framework recall, rule-targeted types V01-V23",
            [f[~s].astype(float) for f, s in zip(fw, subtle, strict=True)],
            "each built to violate a rule of the same author",
        ),
    ]
    rows = []
    for measure, groups, note in measures:
        stat = _stat(groups, settings)
        rows.append(
            {
                "measure": measure,
                "value": stat["mean"],
                "ci_low": stat["ci_low"],
                "ci_high": stat["ci_high"],
                "violations_per_replicate": float(np.mean([len(g) for g in groups])),
                "note": note,
            }
        )
    return pd.DataFrame(rows)


def _column(frame: pd.DataFrame, name: str) -> np.ndarray:
    return frame[name].fillna(0).to_numpy(dtype=float) if name in frame else np.zeros(len(frame))


def _touched(world: EvalWorld) -> list[np.ndarray]:
    position = {e: i for i, e in enumerate(world.frame.index)}
    return [np.array([position[e] for e in es if e in position], dtype=int) for es in world.log["entries"]]


def je_testing_detection(world: EvalWorld, k: int, reps: int, seed: int) -> np.ndarray:
    """Per violation, the probability that risk-based journal-entry testing of k entries reviews one of its
    entries: entries flagged by L2-JE-01 first, then by its risk score, ties in random order (share of `reps`
    random orders)."""
    flagged = _column(world.frame, f"{FLAG_PREFIX}L2-JE-01") > 0
    risk = _column(world.frame, f"{FLAG_PREFIX}je_risk_score")
    n = len(world.frame)
    rng = np.random.default_rng(seed)
    samples = np.zeros((reps, n), dtype=bool)
    for r in range(reps):
        order = np.lexsort((rng.random(n), -risk, -flagged.astype(float)))
        samples[r, order[: min(k, n)]] = True
    return sampling.detection_matrix(samples, _touched(world)).mean(axis=0)


def je_testing_comparison(
    worlds: list[EvalWorld], amounts: list[pd.DataFrame], framework_hits: list[np.ndarray], settings: Settings
) -> pd.DataFrame:
    """Framework vs risk-based journal-entry testing (NSA 240) at both pre-registered effort levels."""
    at_k_fw, at_k_je, op_fw, op_je, ks, kfs = [], [], [], [], [], []
    for w, entries, fw_hits in zip(worlds, amounts, framework_hits, strict=True):
        k = sampling.effort(entries, settings.per_month)
        k_f = int(w.flags["framework"].sum()) + w.segment_days
        seed = settings.seed + w.replicate * 7 + 5
        at_k_fw.append(recall_at_k(w, k).astype(float))
        at_k_je.append(je_testing_detection(w, k, settings.reps, seed))
        op_fw.append(fw_hits.astype(float))
        op_je.append(je_testing_detection(w, k_f, settings.reps, seed + 1))
        ks.append(k)
        kfs.append(k_f)
    rows = []
    for effort, fw, je, size in (
        ("sampling effort (59 per BS month)", at_k_fw, at_k_je, ks),
        ("framework operating point", op_fw, op_je, kfs),
    ):
        f_stat, j_stat = _stat(fw, settings), _stat(je, settings)
        d_stat = _stat([a - b for a, b in zip(fw, je, strict=True)], settings)
        subtle = [_subtle(w) for w in worlds]
        rows.append(
            {
                "effort": effort,
                "review_items_per_replicate": float(np.mean(size)),
                "framework_recall": f_stat["mean"],
                "je_testing_recall": j_stat["mean"],
                "je_ci_low": j_stat["ci_low"],
                "je_ci_high": j_stat["ci_high"],
                "difference": d_stat["mean"],
                "difference_ci_low": d_stat["ci_low"],
                "difference_ci_high": d_stat["ci_high"],
                "framework_recall_subtle": float(np.mean([f[s].mean() for f, s in zip(fw, subtle, strict=True)])),
                "je_testing_recall_subtle": float(np.mean([j[s].mean() for j, s in zip(je, subtle, strict=True)])),
            }
        )
    return pd.DataFrame(rows)


def checkpoint_day_sensitivity(worlds: list[EvalWorld], settings: Settings) -> pd.DataFrame:
    """Entry-level metrics when each flagged checkpoint day (L2-AT-02) counts as flagging every entry in it
    (pre-registered sensitivity, docs/analysis_plan.md §3), against the main analysis where it flags none."""
    cases = [
        (name, counting, with_days)
        for name in ("L2", "L1+L2", "framework")
        for counting, with_days in (("checkpoint days flag no entry (main)", False), ("days flag their entries", True))
    ]
    # Every case's flags beside the labels, so that one bootstrap gives every case's metrics on the same resamples.
    units = []
    for w in worlds:
        in_days = w.frame.index.isin(list(w.segment_entries))
        flags = [w.flags[name] | (in_days if with_days else False) for name, _, with_days in cases]
        flags = [np.asarray(f, dtype=float) for f in flags]
        units.append(np.column_stack([w.y, *flags]))
    stats = metrics.replicate_bootstrap_many(units, EntryMetrics(), settings.resamples, settings.seed)
    labels = [label for label, _ in ENTRY_METRICS]
    rows = []
    for c, (name, counting, _) in enumerate(cases):
        row: dict[str, Any] = {"detector": name, "counting": counting}
        for label in ("entry_precision", "entry_recall", "entry_f1", "fp_per_1000_negatives"):
            stat = stats[c * len(labels) + labels.index(label)]
            row[label], row[f"{label}_ci_low"], row[f"{label}_ci_high"] = stat["mean"], stat["ci_low"], stat["ci_high"]
        row["flagged_per_replicate"] = float(np.mean([u[:, 1 + c].sum() for u in units]))
        rows.append(row)
    return pd.DataFrame(rows)


def _injection_days(world: EvalWorld) -> list[str]:
    """The business day of each injection: the earliest date among its touched entries in the test population."""
    dates = pd.to_datetime(world.frame["business_date"]).dt.strftime("%Y-%m-%d")
    out = []
    for entries in world.log["entries"]:
        known = [dates[e] for e in entries if e in dates.index]
        out.append(min(known) if known else "outside the test population")
    return out


def cluster_bootstrap(
    worlds: list[EvalWorld],
    detected: dict[str, list[np.ndarray]],
    names: tuple[str, ...],
    pre_registered: pd.DataFrame,
    resamples: int,
    seed: int,
) -> pd.DataFrame:
    """Violation recall with a two-way cluster bootstrap: replicates and business days are resampled together,
    and a drawn day brings its violations in every drawn replicate. All replicates share one base ledger, so the
    pre-registered interval (violations resampled within replicates) reflects injection variability only; this one
    also reflects which days make up that ledger. It still cannot reflect other businesses or periods."""
    day_lists = [_injection_days(w) for w in worlds]
    days = sorted(set().union(*map(set, day_lists)))
    index = {d: i for i, d in enumerate(days)}
    r_count, d_count = len(worlds), len(days)
    subsets: dict[str, Callable[[EvalWorld], np.ndarray]] = {
        "all violations": lambda w: np.ones(len(w.log), dtype=bool),
        "subtle types V24-V30": _subtle,
    }
    cells: dict[tuple[str, str], tuple[np.ndarray, np.ndarray]] = {}
    for name in names:
        for subset, select in subsets.items():
            hits, count = np.zeros((r_count, d_count)), np.zeros((r_count, d_count))
            for r, (w, h, ds) in enumerate(zip(worlds, detected[name], day_lists, strict=True)):
                mask = select(w)
                for hit, day, keep in zip(h, ds, mask, strict=True):
                    if keep:
                        hits[r, index[day]] += float(hit)
                        count[r, index[day]] += 1.0
            cells[(name, subset)] = (hits, count)
    rng = np.random.default_rng(seed)
    draws = {key: np.empty(resamples) for key in cells}
    for b in range(resamples):
        day_w = np.bincount(rng.integers(0, d_count, d_count), minlength=d_count).astype(float)
        rep_w = np.bincount(rng.integers(0, r_count, r_count), minlength=r_count).astype(float)
        for key, (hits, count) in cells.items():
            n = count @ day_w
            with np.errstate(invalid="ignore", divide="ignore"):
                recall = (hits @ day_w) / n
            ok = n > 0
            draws[key][b] = float(np.sum(rep_w[ok] * recall[ok]) / np.sum(rep_w[ok])) if rep_w[ok].sum() else np.nan
    ci_low = dict(zip(pre_registered["detector"], pre_registered["recall_ci_low"].astype(float), strict=True))
    ci_high = dict(zip(pre_registered["detector"], pre_registered["recall_ci_high"].astype(float), strict=True))
    rows = []
    for (name, subset), (hits, count) in cells.items():
        point = float(np.mean(hits.sum(axis=1) / count.sum(axis=1)))
        low, high = np.nanpercentile(draws[(name, subset)], [2.5, 97.5])
        row: dict[str, Any] = {
            "detector": name,
            "violations": subset,
            "recall": point,
            "cluster_ci_low": float(low),
            "cluster_ci_high": float(high),
            "days": int((count.sum(axis=0) > 0).sum()),
        }
        if subset == "all violations":
            row["pre_registered_ci_low"] = ci_low[name]
            row["pre_registered_ci_high"] = ci_high[name]
        rows.append(row)
    out = pd.DataFrame(rows)
    pre_width = out["pre_registered_ci_high"] - out["pre_registered_ci_low"]
    out["width_ratio_cluster_to_pre_registered"] = (out["cluster_ci_high"] - out["cluster_ci_low"]) / pre_width
    return out


def tie_sensitivity(
    worlds: list[EvalWorld],
    raw: list[np.ndarray],
    amounts: list[pd.DataFrame],
    tau: float,
    settings: Settings,
) -> pd.DataFrame:
    """How coarse the calibrated probabilities are, and recall@k at sampling's effort when ties in the review order
    are broken by entry order (the pre-registered implementation), by the uncalibrated model score, or at random
    (expected over repetitions)."""
    p_all = np.concatenate([w.scores["xgboost_integrated"] for w in worlds])
    rows: list[dict[str, Any]] = [
        {"measure": "distinct calibrated probabilities, pooled test entries", "value": float(len(np.unique(p_all)))},
        {"measure": "test entries pooled", "value": float(len(p_all))},
        {
            "measure": "entries per replicate with probability exactly tau",
            "value": float(np.mean([(w.scores["xgboost_integrated"] == tau).sum() for w in worlds])),
        },
        {
            "measure": "entries per replicate at or above tau",
            "value": float(np.mean([(w.scores["xgboost_integrated"] >= tau).sum() for w in worlds])),
        },
    ]
    by_order: dict[str, list[np.ndarray]] = {
        "entry order (pre-registered implementation)": [],
        "uncalibrated score": [],
    }
    random_tie: list[np.ndarray] = []
    tied_at_k = []
    for w, score, entries in zip(worlds, raw, amounts, strict=True):
        assert w.rank_score is not None
        k = sampling.effort(entries, settings.per_month)
        by_order["entry order (pre-registered implementation)"].append(recall_at_k(w, k).astype(float))
        by_order["uncalibrated score"].append(recall_at_k(w, k, np.lexsort((-score, -w.rank_score))).astype(float))
        rng = np.random.default_rng(settings.seed + w.replicate)
        reps = [
            recall_at_k(w, k, np.lexsort((rng.random(len(score)), -w.rank_score))).astype(float)
            for _ in range(max(settings.reps // 10, 1))
        ]
        random_tie.append(np.mean(reps, axis=0))
        entries_k = max(k - min(w.segment_days, k), 0)
        cut = np.sort(w.rank_score)[::-1][entries_k - 1] if entries_k else np.inf
        tied_at_k.append(float((w.rank_score == cut).sum()))
    rows.append(
        {"measure": "entries per replicate tied at the k-th review position", "value": float(np.mean(tied_at_k))}
    )
    for label, groups in [*by_order.items(), ("random (expected)", random_tie)]:
        stat = _stat(groups, settings)
        rows.append(
            {
                "measure": f"recall@k at sampling effort, ties by {label}",
                "value": stat["mean"],
                "ci_low": stat["ci_low"],
                "ci_high": stat["ci_high"],
            }
        )
    return pd.DataFrame(rows)


@dataclass(frozen=True)
class Variant:
    """A refitted variant of the framework's Layer 3 model."""

    name: str
    description: str
    # Rules whose per-rule flag columns the model may see (None: all); aggregates are recomputed from them.
    flag_rules: frozenset[str] | None = None
    drop_columns: tuple[str, ...] = ()
    drop_risk_score: bool = False
    downgrade_secondary: bool = False
    calibration: str = ""  # "" = the main model's method


def variants(registry: dict[str, Rule]) -> list[Variant]:
    l1, l2 = decision_rules(registry)
    secondary = frozenset(r for r, x in registry.items() if x.current.verification == "secondary")
    return [
        Variant(
            "secondary rules downgraded, their flags removed",
            "secondary-cited rules neither flag nor feed the model",
            flag_rules=frozenset(r for r in registry if r not in secondary),
            downgrade_secondary=True,
        ),
        Variant(
            "flag features from decision rules only",
            "no interpretive, control or risk-indicator findings in the model (L1-TDS-03 among them)",
            flag_rules=frozenset(l1 + l2),
            drop_risk_score=True,
        ),
        Variant(
            "no time-position features",
            "fiscal month and days to month end removed (test months lie outside the train range)",
            drop_columns=TIME_POSITION,
        ),
        Variant("Platt calibration", "main model, sigmoid calibration on validation", calibration="sigmoid"),
    ]


def prepare(frame: pd.DataFrame, variant: Variant, registry: dict[str, Rule]) -> pd.DataFrame:
    """The variant's view of a feature frame: per-rule flags limited to `flag_rules`, and the decision counts and
    total recomputed from the per-rule columns kept (the same counts the feature builder makes from findings)."""
    if variant.flag_rules is None:
        return frame
    l1, l2 = decision_rules(registry, downgrade_secondary=variant.downgrade_secondary)
    rule_cols = [c for c in frame.columns if c.startswith(RULE_FLAG)]
    kept = [c for c in rule_cols if c[len(FLAG_PREFIX) :] in variant.flag_rules]
    out = frame.drop(columns=[c for c in rule_cols if c not in kept])
    counts = frame[kept].fillna(0)
    out["flag_l1_decision"] = counts[[c for c in kept if c[len(FLAG_PREFIX) :] in l1]].sum(axis=1)
    out["flag_l2_decision"] = counts[[c for c in kept if c[len(FLAG_PREFIX) :] in l2]].sum(axis=1)
    out["flag_total"] = counts.sum(axis=1)
    if variant.drop_risk_score:
        out = out.drop(columns=["flag_je_risk_score"], errors="ignore")
    return out


@dataclass
class Refit:
    variant: Variant
    model: train_mod.Trained
    tau: float
    l1: list[str]
    l2: list[str]

    def rules(self, frame: pd.DataFrame) -> np.ndarray:
        return any_flag(frame, self.l1) | any_flag(frame, self.l2)


def variant_columns(columns: list[str], variant: Variant) -> list[str]:
    out = [c for c in columns if c not in variant.drop_columns]
    if variant.flag_rules is not None:
        out = [c for c in out if not c.startswith(RULE_FLAG) or c[len(FLAG_PREFIX) :] in variant.flag_rules]
    if variant.drop_risk_score:
        out = [c for c in out if c != "flag_je_risk_score"]
    return out


def refit(
    variant: Variant,
    main: train_mod.Trained,
    train: pd.DataFrame,
    valid: pd.DataFrame,
    registry: dict[str, Rule],
    xgb_cfg: dict[str, Any],
    capacity: float,
    seed: int,
    n_jobs: int,
) -> Refit:
    """Fit the variant on train with the main model's hyperparameters (the Platt variant reuses the main model),
    calibrate on validation and choose tau on validation for the variant's decision rule."""
    from sklearn.calibration import CalibratedClassifierCV
    from sklearn.frozen import FrozenEstimator

    columns = variant_columns(list(main.columns), variant)
    tr, va = prepare(train, variant, registry), prepare(valid, variant, registry)
    y_tr, y_va = tr["label"].to_numpy(dtype=int), va["label"].to_numpy(dtype=int)
    if variant.calibration and not variant.drop_columns and variant.flag_rules is None:
        model = main.model
    else:
        params = {k: main.params[k] for k in ("n_estimators", "max_depth", "learning_rate", "min_child_weight")}
        model = train_mod.make_xgb(params, float((y_tr == 0).sum() / max(y_tr.sum(), 1)), seed, n_jobs, xgb_cfg)
        model.fit(tr[columns], y_tr)
    method = variant.calibration or main.calibration_method
    fitted = train_mod.Trained(variant.name, model, columns, params=dict(main.params))
    fitted.calibrator = CalibratedClassifierCV(FrozenEstimator(model), method=method).fit(va[columns], y_va)
    fitted.calibration_method = method
    l1, l2 = decision_rules(registry, downgrade_secondary=variant.downgrade_secondary)
    out = Refit(variant, fitted, 1.0, l1, l2)
    out.tau = train_mod.framework_threshold(y_va, out.rules(va), fitted.probability(va), capacity).value
    return out


def evaluate_refit(
    fit: Refit,
    worlds: list[EvalWorld],
    clean: EvalWorld,
    train_columns: list[str],
    registry: dict[str, Rule],
    settings: Settings,
) -> dict[str, Any]:
    """The variant framework (its rules OR its probability >= its tau) on the test replicates and the clean world."""
    fw_hits, l3_hits, rule_hits, pairs = [], [], [], []
    for w in worlds:
        x = prepare(align(w.frame, train_columns), fit.variant, registry)
        p = fit.model.probability(x)
        rules = fit.rules(x)
        flagged = rules | (p >= fit.tau)
        fw_hits.append(violation_detected(w, flagged, uses_layer2=True))
        l3_hits.append(violation_detected(w, p >= fit.tau, uses_layer2=False))
        rule_hits.append(violation_detected(w, rules, uses_layer2=True))
        pairs.append(np.column_stack([w.y, flagged.astype(float)]))
    x_clean = prepare(align(clean.frame, train_columns), fit.variant, registry)
    clean_flags = fit.rules(x_clean) | (fit.model.probability(x_clean) >= fit.tau)
    tds03 = _column(clean.frame, f"{FLAG_PREFIX}L1-TDS-03") > 0
    rec = _stat([h.astype(float) for h in fw_hits], settings)
    subtle = [_subtle(w) for w in worlds]
    return {
        "variant": fit.variant.name,
        "description": fit.variant.description,
        "tau": fit.tau,
        "framework_recall": rec["mean"],
        "recall_ci_low": rec["ci_low"],
        "recall_ci_high": rec["ci_high"],
        "layer3_recall": float(np.mean([h.mean() for h in l3_hits])),
        "layer3_incremental_recall": float(
            np.mean([f[~r].mean() for f, r in zip(fw_hits, rule_hits, strict=True) if (~r).any()])
        ),
        "subtle_type_recall": float(np.mean([f[s].mean() for f, s in zip(fw_hits, subtle, strict=True)])),
        "entry_precision": float(np.mean([entry_precision(q[:, 0], q[:, 1]) for q in pairs])),
        "fp_per_1000_negatives": float(np.mean([fp_per_1000(q[:, 0], q[:, 1]) for q in pairs])),
        "clean_world_flags": int(clean_flags.sum()),
        "clean_world_flags_with_L1-TDS-03": int((clean_flags & tds03).sum()),
    }


def variant_table(
    worlds: list[EvalWorld],
    clean: EvalWorld,
    bundle: ModelBundle,
    train: pd.DataFrame,
    valid: pd.DataFrame,
    registry: dict[str, Rule],
    xgb_cfg: dict[str, Any],
    capacity: float,
    seed: int,
    n_jobs: int,
    settings: Settings,
) -> pd.DataFrame:
    """The pre-registered framework (recomputed through the same code as a check), the ledger-only XGBoost as
    Layer 3, and the refitted variants. `train` and `valid` are the train and validation splits of their worlds,
    aligned to the train columns."""
    from ledgeraudit.config import derive_seed

    main = bundle.framework
    l1, l2 = decision_rules(registry)
    reference = Refit(
        Variant("pre-registered framework (reference)", "the reported model, calibration and tau"),
        main,
        bundle.tau,
        l1,
        l2,
    )
    ledger_model = bundle.models["xgboost"]
    ledger = Refit(
        Variant("ledger-only XGBoost as Layer 3", "no Layer 1/2 flag features; tau re-chosen on validation"),
        ledger_model,
        1.0,
        l1,
        l2,
    )
    y_va = valid["label"].to_numpy(dtype=int)
    ledger.tau = train_mod.framework_threshold(
        y_va, ledger.rules(valid), ledger_model.probability(valid), capacity
    ).value
    fits = [reference, ledger]
    for v in variants(registry):
        fits.append(
            refit(v, main, train, valid, registry, xgb_cfg, capacity, derive_seed(seed, "exploratory", v.name), n_jobs)
        )
    columns = list(bundle.train_columns)
    return pd.DataFrame([evaluate_refit(f, worlds, clean, columns, registry, settings) for f in fits])
