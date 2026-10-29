"""Periodic sampling baseline (NSA 530), pre-specified in docs/analysis_plan.md §6.

Attribute sampling at 95 % confidence and a 5 % tolerable deviation rate with zero expected deviations needs
n = ln(1 - 0.95) / ln(1 - 0.05) = 58.4 -> 59 items per BS month. Monetary-unit sampling uses the same n,
selecting monetary units systematically (probability proportional to entry amount). Every sampled violation is
assumed detected, which favours sampling.
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd


def attribute_sample_size(confidence: float, tolerable_rate: float) -> int:
    """Zero-deviation attribute sample size: the smallest n with (1 - rate)^n <= 1 - confidence."""
    return math.ceil(math.log(1 - confidence) / math.log(1 - tolerable_rate))


def derivation(confidence: float, tolerable_rate: float) -> dict[str, float]:
    exact = math.log(1 - confidence) / math.log(1 - tolerable_rate)
    return {
        "confidence": confidence,
        "tolerable_rate": tolerable_rate,
        "ln_1_minus_confidence": math.log(1 - confidence),
        "ln_1_minus_rate": math.log(1 - tolerable_rate),
        "n_exact": exact,
        "n": float(math.ceil(exact)),
    }


def allocate(month_sizes: np.ndarray, total: int) -> np.ndarray:
    """Spread `total` items over months in proportion to their size (largest remainder), capped by size."""
    if total <= 0 or month_sizes.sum() == 0:
        return np.zeros_like(month_sizes)
    share = month_sizes / month_sizes.sum() * total
    base = np.floor(share).astype(int)
    extra = total - base.sum()
    base[np.argsort(-(share - base), kind="stable")[:extra]] += 1
    return np.minimum(base, month_sizes)


def attribute_samples(months: np.ndarray, per_month: np.ndarray, reps: int, rng: np.random.Generator) -> np.ndarray:
    """Boolean matrix reps x entries: simple random sampling of per_month[m] entries within each month m."""
    chosen = np.zeros((reps, len(months)), dtype=bool)
    for m, size in enumerate(per_month):
        idx = np.flatnonzero(months == m)
        if size <= 0 or len(idx) == 0:
            continue
        keys = rng.random((reps, len(idx)))
        picked = np.argsort(keys, axis=1)[:, : min(size, len(idx))]
        rows = np.repeat(np.arange(reps), picked.shape[1])
        chosen[rows, idx[picked.ravel()]] = True
    return chosen


def mus_samples(
    months: np.ndarray, amounts: np.ndarray, per_month: np.ndarray, reps: int, rng: np.random.Generator
) -> np.ndarray:
    """Boolean matrix reps x entries: systematic monetary-unit selection of per_month[m] units within month m."""
    chosen = np.zeros((reps, len(months)), dtype=bool)
    for m, units in enumerate(per_month):
        idx = np.flatnonzero(months == m)
        if units <= 0 or len(idx) == 0:
            continue
        values = np.maximum(amounts[idx].astype("float64"), 1.0)
        cum = np.cumsum(values)
        interval = cum[-1] / units
        starts = rng.random(reps) * interval
        points = starts[:, None] + interval * np.arange(units)[None, :]
        hits = np.searchsorted(cum, points, side="right").clip(max=len(idx) - 1)
        rows = np.repeat(np.arange(reps), units)
        chosen[rows, idx[hits.ravel()]] = True
    return chosen


def detection_matrix(samples: np.ndarray, touched: list[np.ndarray]) -> np.ndarray:
    """reps x violations: whether any entry a violation touched was sampled."""
    out = np.zeros((samples.shape[0], len(touched)), dtype=bool)
    for j, idx in enumerate(touched):
        if len(idx):
            out[:, j] = samples[:, idx].any(axis=1)
    return out


def sampling_detection(
    entries: pd.DataFrame,
    injections: pd.DataFrame,
    per_month: int | None,
    total: int | None,
    reps: int,
    seed: int,
    design: str,
) -> np.ndarray:
    """Per violation: the probability (share of repetitions) that the sample contains one of its entries.

    `entries` has entry_id, month (BS period label) and amount; either `per_month` (n per BS month) or `total`
    (spread over months in proportion to their entries) sets the sample size.
    """
    rng = np.random.default_rng(seed)
    labels, months = np.unique(entries["month"].to_numpy(), return_inverse=True)
    sizes = np.bincount(months, minlength=len(labels))
    if per_month is not None:
        allocation = np.minimum(np.full(len(labels), per_month), sizes)
    else:
        allocation = allocate(sizes, int(total or 0))
    position = {e: i for i, e in enumerate(entries["entry_id"])}
    touched = [np.array([position[e] for e in es if e in position], dtype=int) for es in injections["entries"]]
    if design == "attribute":
        samples = attribute_samples(months, allocation, reps, rng)
    else:
        samples = mus_samples(months, entries["amount"].to_numpy(), allocation, reps, rng)
    return detection_matrix(samples, touched).mean(axis=0)


def effort(entries: pd.DataFrame, per_month: int) -> int:
    sizes = entries.groupby("month").size().to_numpy()
    return int(np.minimum(sizes, per_month).sum())
