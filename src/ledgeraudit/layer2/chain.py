"""The audit trail's SHA-256 hash chain (DATASET.md, "Audit hash chain"; reference: extraction/verify.py).

`event_hash = SHA-256` over: the ASCII tag, `tenant_sequence` as a raw 8-byte big-endian integer, then
length-prefixed fields (8-byte big-endian length + bytes): prior hash (32 bytes), four 16-byte UUIDs,
the service principal, three more UUIDs, and eleven UTF-8 strings with `entered_at_utc` in RFC 3339 with
the trailing zeros of the fraction removed. An empty optional UUID is written with length 0.
"""

from __future__ import annotations

import hashlib
import struct
from collections.abc import Sequence

import numpy as np
import pandas as pd

TAG = b"ird-platform/audit-event/v1"
ZERO_HASH = "0" * 64
UUID_FIELDS_A = ("event_id", "tenant_id", "branch_id", "actor_id")
UUID_FIELDS_B = ("session_id", "request_id", "command_id")
TEXT_FIELDS = (
    "action_name",
    "resource_kind",
    "resource_id",
    "result_code",
    "reason_text",
    "policy_version",
    "before_ref",
    "after_ref",
    "entered_at_utc",
    "originating_host",
    "release_id",
)
_PACK = struct.Struct(">Q")
_TAG_FIELD = _PACK.pack(len(TAG)) + TAG
_PRIOR_LEN = _PACK.pack(32)


def rfc3339(timestamp: str) -> str:
    """'2026-07-17T02:21:18.912480Z' -> '2026-07-17T02:21:18.91248Z' (trailing fraction zeros removed)."""
    if "." not in timestamp:
        return timestamp
    stamp, fraction = timestamp[:-1].split(".")
    fraction = fraction.rstrip("0")
    return stamp + ("." + fraction if fraction else "") + "Z"


def _field(value: bytes) -> bytes:
    return _PACK.pack(len(value)) + value


def _uuid(value: str) -> bytes:
    return bytes.fromhex(value.replace("-", "")) if value else b""


def payloads(events: pd.DataFrame) -> list[bytes]:
    """The hashed bytes of each event that follow the prior hash (everything but sequence and prior)."""
    cols_a = [events[c].tolist() for c in UUID_FIELDS_A]
    principal = events["service_principal"].tolist()
    cols_b = [events[c].tolist() for c in UUID_FIELDS_B]
    texts = [events[c].tolist() for c in TEXT_FIELDS]
    stamp_index = TEXT_FIELDS.index("entered_at_utc")
    out: list[bytes] = []
    for i in range(len(events)):
        parts = [_field(_uuid(col[i])) for col in cols_a]
        parts.append(_field(principal[i].encode()))
        parts.extend(_field(_uuid(col[i])) for col in cols_b)
        for j, col in enumerate(texts):
            value = rfc3339(col[i]) if j == stamp_index else col[i]
            parts.append(_field(value.encode()))
        out.append(b"".join(parts))
    return out


def hash_event(sequence: int, prior_hex: str, payload: bytes) -> str:
    digest = hashlib.sha256()
    digest.update(_TAG_FIELD)
    digest.update(_PACK.pack(sequence))
    digest.update(_PRIOR_LEN)
    digest.update(bytes.fromhex(prior_hex))
    digest.update(payload)
    return digest.hexdigest()


def recompute(events: pd.DataFrame) -> np.ndarray:
    """Each event's hash recomputed from its own stored prior hash (no propagation)."""
    sequences = events["tenant_sequence"].tolist()
    priors = events["prior_chain_hash"].tolist()
    return np.array(
        [hash_event(s, p, b) for s, p, b in zip(sequences, priors, payloads(events), strict=True)],
        dtype=object,
    )


def rechain(events: pd.DataFrame, start: int = 0, prior: str | None = None) -> pd.DataFrame:
    """Re-link and re-hash every event from position `start` (an insider re-hashing after an edit).

    `events` must be in chain order. Earlier events are untouched; the event at `start` links to the
    event before it (or to `prior`, or to the zero hash at the head of the chain).
    """
    out = events.reset_index(drop=True).copy()
    if start >= len(out):
        return out
    if prior is None:
        prior = ZERO_HASH if start == 0 else str(out.at[start - 1, "event_hash"])
    tail = out.iloc[start:]
    new_priors: list[str] = []
    new_hashes: list[str] = []
    for sequence, payload in zip(tail["tenant_sequence"].tolist(), payloads(tail), strict=True):
        new_priors.append(prior)
        prior = hash_event(sequence, prior, payload)
        new_hashes.append(prior)
    out.loc[start:, "prior_chain_hash"] = new_priors
    out.loc[start:, "event_hash"] = new_hashes
    return out


def chain_heads(events: pd.DataFrame, group: Sequence[object] | pd.Series) -> pd.DataFrame:
    """Last event of each group (e.g. NPT day) in chain order: the hash an auditor would anchor."""
    frame = pd.DataFrame(
        {
            "group": list(group),
            "tenant_sequence": events["tenant_sequence"].to_numpy(),
            "event_hash": events["event_hash"].to_numpy(),
        }
    )
    heads = frame.groupby("group", sort=True).agg(
        first_sequence=("tenant_sequence", "min"),
        last_sequence=("tenant_sequence", "max"),
        events=("tenant_sequence", "size"),
        head_hash=("event_hash", "last"),
    )
    return heads.reset_index()
