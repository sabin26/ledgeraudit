"""Temporal split by BS month of FY 2083/84, and expanding-window CV folds inside train."""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from ledgeraudit.calendar import fy_month_index
from ledgeraudit.config import Config

SPLITS: tuple[str, ...] = ("train", "validation", "test")


class SplitCountError(RuntimeError):
    pass


def split_of_month(cfg: Config) -> dict[int, str]:
    mapping: dict[int, str] = {}
    for split in SPLITS:
        for month in cfg["split"][f"{split}_bs_months"]:
            mapping[int(month)] = split
    if sorted(mapping) != list(range(1, 13)):
        raise ValueError("split months must cover BS months 1-12 exactly once")
    return mapping


def assign_split(bs_month: pd.Series, cfg: Config) -> pd.Series:
    return bs_month.map(split_of_month(cfg)).astype("str")


def entry_splits(clean_entries: pd.DataFrame, cfg: Config, *, check: bool = True) -> pd.DataFrame:
    """entry_id -> split for the clean population, checked against the expected counts."""
    out = clean_entries[["entry_id", "business_date_ad", "bs_year", "bs_month"]].copy()
    out["split"] = assign_split(out["bs_month"], cfg)
    out["fy_month"] = fy_month_index(out["bs_month"])
    if check:
        counts = out["split"].value_counts().to_dict()
        expected = cfg["split"]["expected_entries"]
        wrong = {s: (counts.get(s, 0), n) for s, n in expected.items() if counts.get(s, 0) != n}
        if wrong:
            raise SplitCountError(f"split sizes (actual, expected) differ: {wrong}")
    return out


def split_date_ranges(splits: pd.DataFrame) -> pd.DataFrame:
    return (
        splits.groupby("split")["business_date_ad"]
        .agg(first="min", last="max", entries="size")
        .reindex(list(SPLITS))
        .reset_index()
    )


@dataclass(frozen=True)
class Fold:
    number: int
    train_fy_months: tuple[int, ...]
    valid_fy_month: int


def expanding_folds(train_fy_months: list[int], min_train: int) -> list[Fold]:
    """Expanding-window folds (Bergmeir and Benitez 2012): train on months 1..k, validate on k+1."""
    months = sorted(train_fy_months)
    folds = [
        Fold(i + 1, tuple(months[: min_train + i]), months[min_train + i])
        for i in range(len(months) - min_train)
    ]
    if len(folds) < 3:
        raise ValueError("at least 3 expanding-window folds are required")
    return folds
