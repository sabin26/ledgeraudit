"""Money as integer paisa (1 NPR = 100 paisa), parsed exactly from decimal strings."""

from __future__ import annotations

import numpy as np
import pandas as pd

PAISA_PER_RUPEE = 100
_DECIMAL = r"^(-?)(\d+)(?:\.(\d{1,2}))?$"


class MoneyFormatError(ValueError):
    pass


def to_paisa(values: pd.Series, *, empty_as_zero: bool = False) -> pd.Series:
    """Parse NPR decimal strings ("1234.5", "-0.07", "12") into int64 paisa without floats."""
    text = values.astype("str")
    if empty_as_zero:
        text = text.where(text != "", "0")
    parts = text.str.extract(_DECIMAL)
    bad = parts[1].isna()
    if bad.any():
        examples = text[bad].head(3).tolist()
        raise MoneyFormatError(f"{int(bad.sum())} values are not NPR amounts, e.g. {examples}")
    rupees = parts[1].astype("int64")
    fraction = parts[2].fillna("0").str.ljust(2, "0").astype("int64")
    sign = np.where(parts[0] == "-", -1, 1)
    return pd.Series(sign * (rupees * PAISA_PER_RUPEE + fraction), index=values.index, dtype="int64")


def format_npr(paisa: int) -> str:
    """Exact decimal string for a paisa amount, e.g. 123456 -> '1234.56'."""
    sign = "-" if paisa < 0 else ""
    whole, fraction = divmod(abs(int(paisa)), PAISA_PER_RUPEE)
    return f"{sign}{whole}.{fraction:02d}"


def format_npr_grouped(paisa: int) -> str:
    """Display form with thousands separators, e.g. 'NPR 1,234.56'."""
    sign = "-" if paisa < 0 else ""
    whole, fraction = divmod(abs(int(paisa)), PAISA_PER_RUPEE)
    return f"{sign}NPR {whole:,}.{fraction:02d}"


def npr_series(paisa: pd.Series) -> pd.Series:
    """Exact NPR decimal strings for a paisa series."""
    return paisa.astype("int64").map(format_npr).astype("str")


def apply_rate(base_paisa: pd.Series | np.ndarray, rate_bp: int) -> np.ndarray:
    """Tax at a basis-point rate, rounded half away from zero to the paisa, in integer arithmetic."""
    base = np.asarray(base_paisa, dtype=np.int64)
    scaled = base * rate_bp
    return np.sign(scaled) * ((np.abs(scaled) + 5000) // 10000)


def apply_rate_scalar(base_paisa: int, rate_bp: int) -> int:
    scaled = int(base_paisa) * rate_bp
    sign = -1 if scaled < 0 else 1
    return sign * ((abs(scaled) + 5000) // 10000)


def scale_paisa(base_paisa: int, factor: float) -> int:
    """Scale an amount by a model-drawn factor and round to the paisa (used only by injectors)."""
    return round(int(base_paisa) * factor)
