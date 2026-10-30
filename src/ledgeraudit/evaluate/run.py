"""Test-world evaluation (docs/analysis_plan.md §3-§8): metrics with replicate-stratified bootstrap CIs,
the periodic-sampling comparison and the H1 decision rule."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from ledgeraudit.baseline_sampling import sampling
from ledgeraudit.evaluate import metrics
from ledgeraudit.evaluate.detectors import (
    LAYER2_DETECTORS,
    EvalWorld,
    recall_at_k,
    violation_detected,
)
from ledgeraudit.parallel import Pool

DETECTORS = (
    "L1",
    "L2",
    "L1+L2",
    "isolation_forest",
    "ecod",
    "logistic_regression",
    "xgboost",
    "if_xgboost",
    "xgboost_integrated",
    "xgboost_no_kind",
    "L3 (framework model at tau)",
    "framework",
    "framework, secondary rules downgraded",
)
SCORED = (
    "isolation_forest",
    "ecod",
    "logistic_regression",
    "xgboost",
    "if_xgboost",
    "xgboost_integrated",
    "xgboost_no_kind",
    "framework",
)
CALIBRATED = ("logistic_regression", "xgboost", "if_xgboost", "xgboost_integrated", "xgboost_no_kind")


def average_precision(y: np.ndarray, score: np.ndarray) -> float:
    if y.sum() == 0 or y.sum() == len(y):
        return float("nan")
    return _precision_at_positives(y, np.argsort(-score, kind="stable"))


def _precision_at_positives(y: np.ndarray, order: np.ndarray) -> float:
    ys = y[order]
    tp = np.cumsum(ys)
    precision = tp / np.arange(1, len(ys) + 1)
    return float(precision[ys == 1].mean())


def score_ranks(score: np.ndarray) -> np.ndarray:
    """Dense rank of each score from the highest (0); equal scores share a rank. A stable sort of the ranks orders
    the units as a stable sort of the negated scores does."""
    return np.unique(-score, return_inverse=True)[1]


@dataclass(frozen=True)
class AveragePrecisions:
    """`average_precision` of each detector from rows (label, `score_ranks` of detector 1's scores, ...). Sorting
    small integers is much faster than sorting scores and gives the same order, so the same values."""

    def __call__(self, rows: np.ndarray) -> np.ndarray:
        y = rows[:, 0].astype(int)
        out = np.full(rows.shape[1] - 1, np.nan)
        if y.sum() == 0 or y.sum() == len(y):
            return out
        ranks = rows[:, 1:].astype(np.int16 if len(rows) < 1 << 15 else np.int64)
        for d in range(len(out)):
            out[d] = _precision_at_positives(y, np.argsort(ranks[:, d], kind="stable"))
        return out


@dataclass(frozen=True)
class RowsStat:
    """A statistic of (label, flag or score) rows; a class rather than a closure so that worker processes can
    receive it."""

    fn: Callable[[np.ndarray, np.ndarray], float]

    def __call__(self, rows: np.ndarray) -> float:
        return self.fn(rows[:, 0].astype(int), rows[:, 1])


def rows_stat(fn: Callable[[np.ndarray, np.ndarray], float]) -> RowsStat:
    return RowsStat(fn)


def _share(part: float, total: float) -> float:
    return part / total if total else float("nan")


def _fbeta(p: float, r: float, beta: float) -> float:
    if not p or not r or np.isnan(p) or np.isnan(r):
        return 0.0
    return (1 + beta**2) * p * r / (beta**2 * p + r)


def entry_precision(y: np.ndarray, f: np.ndarray) -> float:
    tp, fp = float(((y == 1) & (f > 0)).sum()), float(((y == 0) & (f > 0)).sum())
    return _share(tp, tp + fp)


def entry_recall(y: np.ndarray, f: np.ndarray) -> float:
    tp, fn = float(((y == 1) & (f > 0)).sum()), float(((y == 1) & (f == 0)).sum())
    return _share(tp, tp + fn)


@dataclass(frozen=True)
class EntryFbeta:
    beta: float

    def __call__(self, y: np.ndarray, f: np.ndarray) -> float:
        return _fbeta(entry_precision(y, f), entry_recall(y, f), self.beta)


def entry_fbeta(beta: float) -> EntryFbeta:
    return EntryFbeta(beta)


def fp_per_1000(y: np.ndarray, f: np.ndarray) -> float:
    neg = y == 0
    return 1000 * float((f[neg] > 0).mean()) if neg.any() else float("nan")


@dataclass(frozen=True)
class EntryMetrics:
    """ENTRY_METRICS of each detector from rows (label, flag of detector 1, ...), detector by detector, from the
    counts the single-metric functions use, so with the same values."""

    def __call__(self, rows: np.ndarray) -> np.ndarray:
        y = rows[:, 0].astype(int)
        pos, neg = (y == 1)[:, None], (y == 0)[:, None]
        flags = rows[:, 1:]
        tp = (pos & (flags > 0)).sum(axis=0).astype(float)
        fp = (neg & (flags > 0)).sum(axis=0).astype(float)
        fn = (pos & (flags == 0)).sum(axis=0).astype(float)
        negatives = float(neg.sum())
        out = []
        for d in range(flags.shape[1]):
            p, r = _share(tp[d], tp[d] + fp[d]), _share(tp[d], tp[d] + fn[d])
            fp_rate = 1000 * (fp[d] / negatives) if negatives else float("nan")
            out += [p, r, _fbeta(p, r, 1.0), _fbeta(p, r, 2.0), fp_rate]
        return np.array(out)


def column_means(rows: np.ndarray) -> np.ndarray:
    """The mean of each column. Sums of 0/1 values are exact in any order, so for hit indicators each value equals
    `np.mean` of the column alone."""
    return rows.mean(axis=0)


@dataclass
class Settings:
    resamples: int
    seed: int
    per_month: int
    reps: int
    # Bootstraps run in this pool when given (each on its own seed, so the results are the same).
    pool: Pool | None = None


Job = tuple[list[np.ndarray], Callable[[np.ndarray], np.ndarray]]


def bootstraps(jobs: list[Job], settings: Settings) -> list[list[dict[str, float]]]:
    """`metrics.replicate_bootstrap_many` for every (groups, statistics) job, each with the settings' seed."""
    if settings.pool is None:
        return [metrics.replicate_bootstrap_many(g, stats, settings.resamples, settings.seed) for g, stats in jobs]
    futures = [
        settings.pool.submit(metrics.replicate_bootstrap_many, g, stats, settings.resamples, settings.seed)
        for g, stats in jobs
    ]
    return [f.result() for f in futures]


ENTRY_METRICS = (
    ("entry_precision", entry_precision),
    ("entry_recall", entry_recall),
    ("entry_f1", entry_fbeta(1.0)),
    ("entry_f2", entry_fbeta(2.0)),
    ("fp_per_1000_negatives", fp_per_1000),
)


def detection_table(worlds: list[EvalWorld], settings: Settings) -> tuple[pd.DataFrame, dict[str, list[np.ndarray]]]:
    """Violation-level recall and entry-level metrics for every detector (mean over replicates, 95 % CI)."""
    detected = {
        name: [violation_detected(w, w.flags[name], uses_layer2=name in LAYER2_DETECTORS) for w in worlds]
        for name in DETECTORS
    }
    # Every detector's statistics share one job per kind (same units, so the same resamples).
    hits = [np.column_stack([detected[name][i] for name in DETECTORS]).astype(float) for i in range(len(worlds))]
    flags = [np.column_stack([w.y, *(w.flags[name].astype(float) for name in DETECTORS)]) for w in worlds]
    jobs: list[Job] = [(hits, column_means), (flags, EntryMetrics())]
    jobs += [
        ([np.column_stack([w.y, score_ranks(w.scores[name])]) for w in worlds], AveragePrecisions()) for name in SCORED
    ]
    recall, entry, *ranking = bootstraps(jobs, settings)
    pr_auc = {name: stats[0] for name, stats in zip(SCORED, ranking, strict=True)}
    rows = []
    for d, name in enumerate(DETECTORS):
        rec = recall[d]
        row: dict[str, Any] = {
            "detector": name,
            "violation_recall": rec["mean"],
            "recall_ci_low": rec["ci_low"],
            "recall_ci_high": rec["ci_high"],
            "recall_replicate_sd": rec["replicate_sd"],
        }
        for m, (label, _) in enumerate(ENTRY_METRICS):
            stat = entry[d * len(ENTRY_METRICS) + m]
            row[label], row[f"{label}_ci_low"], row[f"{label}_ci_high"] = stat["mean"], stat["ci_low"], stat["ci_high"]
        row["flagged_per_replicate"] = float(np.mean([w.flags[name].sum() for w in worlds]))
        if name in SCORED:
            ap = pr_auc[name]
            row["pr_auc"], row["pr_auc_ci_low"], row["pr_auc_ci_high"] = ap["mean"], ap["ci_low"], ap["ci_high"]
            row["roc_auc"] = float(np.mean([metrics.ranking(w.y, w.scores[name])["roc_auc"] for w in worlds]))
        rows.append(row)
    return pd.DataFrame(rows), detected


def per_type(
    worlds: list[EvalWorld], detected: dict[str, list[np.ndarray]], names: tuple[str, ...], settings: Settings
) -> pd.DataFrame:
    rows = []
    types = sorted(set(pd.concat([w.log["violation_type"] for w in worlds])))
    layer_of = dict(
        zip(
            pd.concat([w.log["violation_type"] for w in worlds]),
            pd.concat([w.log["target_layer"] for w in worlds]),
            strict=False,
        )
    )
    jobs: list[Job] = []
    for vtype in types:
        masks = [(w.log["violation_type"] == vtype).to_numpy() for w in worlds]
        jobs.append(
            (
                [np.column_stack([detected[name][i][m] for name in names]).astype(float) for i, m in enumerate(masks)],
                column_means,
            )
        )
    for vtype, stats in zip(types, bootstraps(jobs, settings), strict=True):
        row: dict[str, Any] = {
            "violation_type": vtype,
            "target_layer": layer_of[vtype],
            "instances": int(sum((w.log["violation_type"] == vtype).sum() for w in worlds)),
        }
        for name, stat in zip(names, stats, strict=True):
            row[name] = stat["mean"]
            if name == "framework":
                row["framework_ci_low"], row["framework_ci_high"] = stat["ci_low"], stat["ci_high"]
        rows.append(row)
    return pd.DataFrame(rows)


def by_group(worlds: list[EvalWorld], column: str, settings: Settings) -> pd.DataFrame:
    """Entry-level framework recall and precision by branch or document kind."""
    rows = []
    values = sorted(set(pd.concat([w.frame[column] for w in worlds])))
    groups = {
        value: [
            np.column_stack(
                [
                    w.y[(w.frame[column] == value).to_numpy()],
                    w.flags["framework"][(w.frame[column] == value).to_numpy()].astype(float),
                ]
            )
            for w in worlds
        ]
        for value in values
    }
    jobs: list[Job] = [(groups[v], EntryMetrics()) for v in values]
    for value, stats in zip(values, bootstraps(jobs, settings), strict=True):
        pairs = groups[value]
        pre, rec = stats[0], stats[1]
        rows.append(
            {
                column: value,
                "entries_per_replicate": float(np.mean([len(p) for p in pairs])),
                "positives_per_replicate": float(np.mean([p[:, 0].sum() for p in pairs])),
                "framework_entry_recall": rec["mean"],
                "recall_ci_low": rec["ci_low"],
                "recall_ci_high": rec["ci_high"],
                "framework_entry_precision": pre["mean"],
                "precision_ci_low": pre["ci_low"],
                "precision_ci_high": pre["ci_high"],
            }
        )
    return pd.DataFrame(rows)


def sampling_comparison(
    worlds: list[EvalWorld], amounts: list[pd.DataFrame], settings: Settings, framework_hits: list[np.ndarray]
) -> tuple[pd.DataFrame, dict[str, Any], pd.DataFrame]:
    """Framework vs attribute and monetary-unit sampling at equal review effort, both ways."""
    rows, per_injection = [], []
    for design in ("attribute", "mus"):
        at_k_fw, at_k_s, op_fw, op_s, efforts, op_sizes = [], [], [], [], [], []
        for w, entries, fw_hits in zip(worlds, amounts, framework_hits, strict=True):
            k = sampling.effort(entries, settings.per_month)
            efforts.append(k)
            seed = settings.seed + w.replicate * 7 + (0 if design == "attribute" else 1)
            p_sample = sampling.sampling_detection(
                entries, w.log, settings.per_month, None, settings.reps, seed, design
            )
            at_k_fw.append(recall_at_k(w, k).astype(float))
            at_k_s.append(p_sample)
            k_f = int(w.flags["framework"].sum()) + w.segment_days
            op_sizes.append(k_f)
            p_op = sampling.sampling_detection(entries, w.log, None, k_f, settings.reps, seed + 3, design)
            op_fw.append(fw_hits.astype(float))
            op_s.append(p_op)
            frame = w.log[["injection_id", "violation_type"]].copy()
            frame["design"], frame["replicate"] = design, w.replicate
            frame["framework_at_operating_point"], frame["sampling_at_operating_point"] = (
                fw_hits.astype(float),
                p_op,
            )
            frame["framework_recall_at_k"], frame["sampling_at_k"] = at_k_fw[-1], p_sample
            per_injection.append(frame)
        for effort, fw, smp, size in (
            ("sampling effort (59 per BS month)", at_k_fw, at_k_s, efforts),
            ("framework operating point", op_fw, op_s, op_sizes),
        ):
            f_stat = metrics.replicate_bootstrap(fw, np.mean, settings.resamples, settings.seed)
            s_stat = metrics.replicate_bootstrap(smp, np.mean, settings.resamples, settings.seed)
            d_stat = metrics.replicate_bootstrap(
                [a - b for a, b in zip(fw, smp, strict=True)], np.mean, settings.resamples, settings.seed
            )
            rows.append(
                {
                    "design": design,
                    "effort": effort,
                    "review_items_per_replicate": float(np.mean(size)),
                    "framework_recall": f_stat["mean"],
                    "framework_ci_low": f_stat["ci_low"],
                    "framework_ci_high": f_stat["ci_high"],
                    "sampling_recall": s_stat["mean"],
                    "sampling_ci_low": s_stat["ci_low"],
                    "sampling_ci_high": s_stat["ci_high"],
                    "difference": d_stat["mean"],
                    "difference_ci_low": d_stat["ci_low"],
                    "difference_ci_high": d_stat["ci_high"],
                }
            )
    table = pd.DataFrame(rows)
    detail = pd.concat(per_injection, ignore_index=True)
    return table, {"comparisons": rows}, detail


def per_type_sampling(detail: pd.DataFrame, settings: Settings) -> pd.DataFrame:
    """Per type, framework at its operating point vs attribute sampling at the same effort; Holm over types."""
    sub = detail[detail["design"] == "attribute"]
    rows = []
    for vtype, group in sub.groupby("violation_type"):
        groups = [
            (g["framework_at_operating_point"] - g["sampling_at_operating_point"]).to_numpy()
            for _, g in group.groupby("replicate")
        ]
        stat = metrics.replicate_bootstrap(groups, np.mean, settings.resamples, settings.seed)
        rows.append(
            {
                "violation_type": vtype,
                "framework_recall": float(group["framework_at_operating_point"].mean()),
                "sampling_recall": float(group["sampling_at_operating_point"].mean()),
                "difference": stat["mean"],
                "difference_ci_low": stat["ci_low"],
                "difference_ci_high": stat["ci_high"],
                "p_one_sided": stat["p_le_zero"],
            }
        )
    table = pd.DataFrame(rows)
    table["p_holm"] = metrics.holm(table["p_one_sided"].tolist())
    table["significant_after_holm"] = table["p_holm"] < 0.05
    return table


def h1_verdict(detection: pd.DataFrame, comparison: pd.DataFrame) -> dict[str, Any]:
    fw = detection.set_index("detector").loc["framework"]
    cond_i = bool(fw["violation_recall"] > 0.70)
    cond_ii = bool((comparison["difference_ci_low"] > 0).all())
    verdict = "supported" if cond_i and cond_ii else ("partly supported" if cond_i or cond_ii else "not supported")
    return {
        "condition_i_recall_above_0.70": cond_i,
        "framework_recall": float(detection.loc[detection["detector"] == "framework", "violation_recall"].iloc[0]),
        "framework_recall_ci": [
            float(detection.loc[detection["detector"] == "framework", "recall_ci_low"].iloc[0]),
            float(detection.loc[detection["detector"] == "framework", "recall_ci_high"].iloc[0]),
        ],
        "condition_ii_beats_sampling_at_equal_effort": cond_ii,
        "comparisons": comparison.to_dict("records"),
        "verdict": verdict,
    }


def calibration_table(worlds: list[EvalWorld]) -> tuple[pd.DataFrame, dict[str, list[dict[str, float]]]]:
    rows, diagrams = [], {}
    for name in CALIBRATED:
        stats = [metrics.calibration(w.y, w.scores[name]) for w in worlds]
        rows.append(
            {
                "model": name,
                "brier": float(np.mean([s["brier"] for s in stats])),
                "ece": float(np.mean([s["ece"] for s in stats])),
                "brier_replicate_sd": float(np.std([s["brier"] for s in stats], ddof=1)),
            }
        )
        y = np.concatenate([w.y for w in worlds])
        p = np.concatenate([w.scores[name] for w in worlds])
        diagrams[name] = metrics.reliability(y, p)
    return pd.DataFrame(rows), diagrams
