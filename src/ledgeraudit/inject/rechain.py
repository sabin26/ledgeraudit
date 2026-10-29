"""Editing the hash-chained audit trail: inserting, deleting and re-hashing events.

Non-audit injections model an insider with database access who writes plausible events and re-chains the
hashes from the edit point, so the chain itself stays valid. Only the audit-tamper types leave a broken or
unanchored chain (docs/decisions.md D-21)."""

from __future__ import annotations

import numpy as np
import pandas as pd

from ledgeraudit.layer2 import chain


def renumber(events: pd.DataFrame, start: int = 0) -> pd.DataFrame:
    """Make tenant_sequence contiguous from position `start` (positions are row order)."""
    out = events.reset_index(drop=True).copy()
    if start >= len(out):
        return out
    first = int(out["tenant_sequence"].to_numpy()[start - 1]) + 1 if start > 0 else 1
    out.loc[start:, "tenant_sequence"] = np.arange(first, first + len(out) - start, dtype="int64")
    return out


def insert_events(events: pd.DataFrame, new: pd.DataFrame) -> tuple[pd.DataFrame, int]:
    """Insert events at their entered-at positions and renumber; returns the events and the first changed
    position. New events go after every existing event entered at or before them."""
    if new.empty:
        return events.reset_index(drop=True), len(events)
    base = events.reset_index(drop=True)
    # Batch sealing makes small timestamp regressions, so search the running maximum of entry times.
    running = base["entered_at"].cummax().to_numpy()
    positions = np.searchsorted(running, new["entered_at"].to_numpy(), side="right")
    order = np.argsort(positions, kind="stable")
    new = new.iloc[order].reset_index(drop=True)
    positions = positions[order]
    keys = np.concatenate(
        [np.arange(len(base), dtype="float64"), positions - 0.5 + np.arange(len(new)) * 1e-6]
    )
    merged = pd.concat([base, new], ignore_index=True)
    merged = merged.iloc[np.argsort(keys, kind="stable")].reset_index(drop=True)
    first = int(positions.min()) if len(positions) else len(base)
    return renumber(merged, first), first


def delete_events(
    events: pd.DataFrame, sequences: list[int], *, renumber_after: bool
) -> tuple[pd.DataFrame, int]:
    """Remove events by tenant_sequence and optionally close the gap.

    Returns the events and the first changed position."""
    base = events.reset_index(drop=True)
    drop = base["tenant_sequence"].isin(sequences)
    if not drop.any():
        return base, len(base)
    first = int(np.flatnonzero(drop.to_numpy())[0])
    out = base[~drop].reset_index(drop=True)
    return (renumber(out, first) if renumber_after else out), first


def rechain_from(events: pd.DataFrame, start: int) -> pd.DataFrame:
    return chain.rechain(events, start)
