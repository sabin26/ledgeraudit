"""Feature tables per world and the column sets each model sees."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from ledgeraudit.features.build import FLAG_PREFIX, KIND_PREFIX
from ledgeraudit.models.train import Dataset

META = (
    "split",
    "label",
    "violation_types",
    "fy_month_meta",
    "business_date",
    "branch_code",
    "document_kind",
    "world",
)


def load_features(directory: Path, world: str) -> pd.DataFrame:
    return pd.read_parquet(directory / f"{world}.parquet")


def columns(frame: pd.DataFrame, kind: str) -> list[str]:
    """`base`: ledger-derived features; `integrated`: plus Layer 1 / Layer 2 flags; `no_kind`: base without
    the
    document-kind indicators (ablation for injection-design bias, docs/decisions.md D-30)."""
    feats = [c for c in frame.columns if c not in META]
    base = [c for c in feats if not c.startswith(FLAG_PREFIX)]
    if kind == "base":
        return base
    if kind == "integrated":
        return feats
    if kind == "no_kind":
        return [c for c in base if not c.startswith(KIND_PREFIX)]
    raise ValueError(kind)


def dataset(frame: pd.DataFrame, split: str) -> Dataset:
    part = frame[frame["split"] == split]
    return Dataset(part, part["label"].to_numpy(dtype=int), part["fy_month_meta"].to_numpy(dtype=int))


def union_columns(frames: list[pd.DataFrame]) -> list[str]:
    seen: dict[str, None] = {}
    for f in frames:
        for c in f.columns:
            seen.setdefault(c, None)
    return list(seen)


def align(frame: pd.DataFrame, wanted: list[str]) -> pd.DataFrame:
    """Same columns as train (a flag that never fired in a world is 0 there)."""
    out = frame.copy()
    for c in wanted:
        if c not in out:
            out[c] = 0.0 if c.startswith(FLAG_PREFIX) else np.nan
    return out


def rule_flags(frame: pd.DataFrame) -> np.ndarray:
    """The deterministic part of the framework decision rule: any critical / high Layer 1 rule or any Layer 2
    integrity / chronology check attributed to the entry."""
    l1 = frame["flag_l1_decision"] if "flag_l1_decision" in frame else pd.Series(0.0, index=frame.index)
    l2 = frame["flag_l2_decision"] if "flag_l2_decision" in frame else pd.Series(0.0, index=frame.index)
    return ((l1.fillna(0) > 0) | (l2.fillna(0) > 0)).to_numpy()
