"""Metrics, calibration error, replicate-stratified bootstrap CIs and the Holm correction."""

from __future__ import annotations

from collections.abc import Callable, Sequence

import numpy as np
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score


def confusion(y: np.ndarray, flagged: np.ndarray) -> dict[str, float]:
    y, flagged = y.astype(bool), flagged.astype(bool)
    tp, fp = int((y & flagged).sum()), int((~y & flagged).sum())
    fn, tn = int((y & ~flagged).sum()), int((~y & ~flagged).sum())
    precision = tp / (tp + fp) if tp + fp else float("nan")
    recall = tp / (tp + fn) if tp + fn else float("nan")
    f1 = 2 * precision * recall / (precision + recall) if tp else 0.0
    f2 = 5 * precision * recall / (4 * precision + recall) if tp else 0.0
    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "f2": f2,
        "flagged": tp + fp,
        "fp_per_1000_negatives": 1000 * fp / (fp + tn) if fp + tn else float("nan"),
    }


def ranking(y: np.ndarray, score: np.ndarray) -> dict[str, float]:
    if y.min() == y.max():
        return {"pr_auc": float("nan"), "roc_auc": float("nan")}
    return {"pr_auc": float(average_precision_score(y, score)), "roc_auc": float(roc_auc_score(y, score))}


def expected_calibration_error(y: np.ndarray, p: np.ndarray, bins: int = 10) -> float:
    edges = np.linspace(0, 1, bins + 1)
    which = np.clip(np.digitize(p, edges[1:-1]), 0, bins - 1)
    total = 0.0
    for b in range(bins):
        mask = which == b
        if mask.any():
            total += mask.mean() * abs(float(y[mask].mean()) - float(p[mask].mean()))
    return float(total)


def calibration(y: np.ndarray, p: np.ndarray) -> dict[str, float]:
    p = np.clip(p, 0, 1)
    return {"brier": float(brier_score_loss(y, p)), "ece": expected_calibration_error(y, p)}


def reliability(y: np.ndarray, p: np.ndarray, bins: int = 10) -> list[dict[str, float]]:
    edges = np.linspace(0, 1, bins + 1)
    which = np.clip(np.digitize(p, edges[1:-1]), 0, bins - 1)
    out = []
    for b in range(bins):
        mask = which == b
        if mask.any():
            out.append(
                {
                    "bin": b,
                    "mean_predicted": float(p[mask].mean()),
                    "observed": float(y[mask].mean()),
                    "n": int(mask.sum()),
                }
            )
    return out


def replicate_bootstrap(
    groups: Sequence[np.ndarray],
    statistic: Callable[[np.ndarray], float],
    resamples: int,
    seed: int,
    level: float = 0.95,
) -> dict[str, float]:
    """Mean over replicates of `statistic` applied to each replicate's units, with a percentile CI from
    resampling the units within every replicate (stratified bootstrap)."""
    rng = np.random.default_rng(seed)
    point_values = [statistic(g) for g in groups if len(g)]
    draws = np.empty(resamples)
    for i in range(resamples):
        values = []
        for g in groups:
            if len(g):
                values.append(statistic(g[rng.integers(0, len(g), len(g))]))
        draws[i] = np.mean(values) if values else np.nan
    return _summary(np.asarray(point_values, dtype="float64"), draws, level)


def replicate_bootstrap_many(
    groups: Sequence[np.ndarray],
    statistics: Callable[[np.ndarray], np.ndarray],
    resamples: int,
    seed: int,
    level: float = 0.95,
) -> list[dict[str, float]]:
    """`replicate_bootstrap` of several statistics of the same units in one pass: `statistics(units)` returns one
    value per statistic. The resampled units are those `replicate_bootstrap` draws with the same seed, so each result
    equals `replicate_bootstrap` of that statistic alone. Needs at least one non-empty replicate."""
    rng = np.random.default_rng(seed)
    used = [g for g in groups if len(g)]
    if not used:
        raise ValueError("every replicate is empty")
    point_values = np.array([statistics(g) for g in used], dtype="float64").T.copy()
    draws = np.empty((len(point_values), resamples))
    values = np.empty_like(point_values)
    for i in range(resamples):
        for j, g in enumerate(used):
            values[:, j] = statistics(g[rng.integers(0, len(g), len(g))])
        for s, row in enumerate(values):
            draws[s, i] = np.mean(row)
    return [_summary(p, d, level) for p, d in zip(point_values, draws, strict=True)]


def _summary(point_values: np.ndarray, draws: np.ndarray, level: float) -> dict[str, float]:
    alpha = (1 - level) / 2
    low, high = np.nanpercentile(draws, [100 * alpha, 100 * (1 - alpha)])
    return {
        "mean": float(np.mean(point_values)) if len(point_values) else float("nan"),
        "ci_low": float(low),
        "ci_high": float(high),
        "replicate_sd": float(np.std(point_values, ddof=1)) if len(point_values) > 1 else float("nan"),
        "p_le_zero": float((np.sum(draws <= 0) + 1) / (len(draws) + 1)),
    }


def holm(pvalues: Sequence[float]) -> list[float]:
    """Holm-Bonferroni adjusted p-values (step-down, monotone)."""
    p = np.asarray(pvalues, dtype="float64")
    order = np.argsort(p, kind="stable")
    m = len(p)
    adjusted = np.empty(m)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (m - rank) * p[i]))
        adjusted[i] = running
    return adjusted.tolist()
