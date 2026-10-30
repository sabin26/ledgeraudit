"""Conformal prediction on the framework model's score, calibrated on the validation world (the model was fitted on
train only, so validation is a proper calibration set).

- Conformal outlier p-values (Bates et al. 2023): with the clean validation entries as the reference, an entry's
  p-value is the share of reference scores at least as high as its own. Flagging p <= alpha keeps the false-positive
  rate at or below alpha for clean entries exchangeable with the reference; Benjamini-Hochberg on the same p-values
  controls the false discovery rate.
- Label-conditional (Mondrian) prediction sets (Vovk, Gammerman and Shafer 2005): a set of labels per entry with
  coverage of at least 1 - alpha within each class. The set {clean, violation} says the model cannot tell at that
  level, and an empty set says neither label conforms.

The guarantees need exchangeability; the test months follow the validation months, so they hold only
approximately, and the realised rates are what the tables report.
"""

from __future__ import annotations

import numpy as np


def pvalues(reference: np.ndarray, scores: np.ndarray) -> np.ndarray:
    """(1 + #{reference >= score}) / (n + 1) for each score."""
    ref = np.sort(np.asarray(reference, dtype=float))
    at_least = len(ref) - np.searchsorted(ref, scores, side="left")
    return (1.0 + at_least) / (len(ref) + 1.0)


def benjamini_hochberg(p: np.ndarray, q: float) -> np.ndarray:
    """Rejections of the Benjamini-Hochberg step-up procedure at level q."""
    n = len(p)
    order = np.argsort(p, kind="stable")
    below = p[order] <= q * np.arange(1, n + 1) / n
    out = np.zeros(n, dtype=bool)
    if below.any():
        out[order[: int(np.flatnonzero(below).max()) + 1]] = True
    return out


def prediction_sets(
    calibration_score: np.ndarray, calibration_y: np.ndarray, score: np.ndarray, alpha: float
) -> np.ndarray:
    """(n, 2) booleans: is "clean" (column 0) / "violation" (column 1) in each entry's set. Nonconformity is the
    score for the clean class and minus the score for the violation class, each calibrated within its class."""
    p_clean = pvalues(calibration_score[calibration_y == 0], score)
    p_violation = pvalues(-calibration_score[calibration_y == 1], -score)
    return np.column_stack([p_clean > alpha, p_violation > alpha])
