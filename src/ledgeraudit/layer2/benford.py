"""Benford first-digit and first-two-digit profiles with Nigrini (2012) MAD conformity bands.

Population-level only: a Benford departure says something about a population of amounts, never about a
single entry.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

# Nigrini (2012), Benford's Law, mean absolute deviation conformity ranges.
FIRST_DIGIT_BANDS = (
    (0.006, "close conformity"),
    (0.012, "acceptable conformity"),
    (0.015, "marginally acceptable conformity"),
    (np.inf, "nonconformity"),
)
FIRST_TWO_BANDS = (
    (0.0012, "close conformity"),
    (0.0018, "acceptable conformity"),
    (0.0022, "marginally acceptable conformity"),
    (np.inf, "nonconformity"),
)


def expected(digits: int) -> pd.Series:
    """Benford probabilities for first digits 1-9 (digits=1) or first-two digits 10-99 (digits=2)."""
    low, high = (1, 9) if digits == 1 else (10, 99)
    values = np.arange(low, high + 1)
    return pd.Series(np.log10(1 + 1 / values), index=values)


def leading_digits(amounts_paisa: pd.Series, digits: int) -> pd.Series:
    """Leading digits of positive amounts of at least NPR 10 (Nigrini's usual floor for small amounts)."""
    values = amounts_paisa[amounts_paisa >= 1000].astype("int64").astype("str")
    return values.str[:digits].astype("int64")


def profile(amounts_paisa: pd.Series, digits: int) -> pd.DataFrame:
    lead = leading_digits(amounts_paisa, digits)
    exp = expected(digits)
    observed = lead.value_counts().reindex(exp.index, fill_value=0)
    n = int(observed.sum())
    share = observed / n if n else observed.astype("float64")
    return pd.DataFrame(
        {
            "digit": exp.index,
            "count": observed.to_numpy(),
            "observed": share.to_numpy(),
            "expected": exp.to_numpy(),
        }
    )


def mad(amounts_paisa: pd.Series, digits: int) -> tuple[float, int]:
    table = profile(amounts_paisa, digits)
    n = int(table["count"].sum())
    if n == 0:
        return float("nan"), 0
    return float((table["observed"] - table["expected"]).abs().mean()), n


def conformity(mad_value: float, digits: int) -> str:
    if np.isnan(mad_value):
        return "not assessed"
    bands = FIRST_DIGIT_BANDS if digits == 1 else FIRST_TWO_BANDS
    return next(label for limit, label in bands if mad_value <= limit)
