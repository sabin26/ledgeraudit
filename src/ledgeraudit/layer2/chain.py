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
import pyarrow as pa
import pyarrow.compute as pc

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
# Payloads are built column-wise in chunks of this many events.
_CHUNK = 1 << 16
_UUID_DASHES = [8, 13, 18, 23]
_UUID_HEX = [i for i in range(36) if i not in _UUID_DASHES]
_HEX_VALUE = np.full(256, -1, dtype=np.int16)
for _i, _c in enumerate("0123456789abcdef"):
    _HEX_VALUE[ord(_c)] = _HEX_VALUE[ord(_c.upper())] = _i
_STAMP = r"^[0-9]{4}-[0-9]{2}-[0-9]{2}T[0-9]{2}:[0-9]{2}:[0-9]{2}(\.[0-9]+)?Z$"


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
    """The hashed bytes of each event that follow the prior hash (everything but sequence and prior).

    Built column-wise with Arrow and numpy; a chunk with a value outside the shapes that path handles (a UUID not in
    canonical 8-4-4-4-12 form, a timestamp not in strict RFC 3339 UTC form, a missing value) is built by
    `payloads_by_row`, which gives the same bytes."""
    out: list[bytes] = []
    for start in range(0, len(events), _CHUNK):
        chunk = events.iloc[start : start + _CHUNK]
        built = _payloads_by_column(chunk)
        out.extend(built if built is not None else payloads_by_row(chunk))
    return out


def _text(values: pd.Series) -> pa.Array | None:
    data = pa.array(values)
    if isinstance(data, pa.ChunkedArray):
        data = data.combine_chunks()
    if not (pa.types.is_string(data.type) or pa.types.is_large_string(data.type)) or data.null_count:
        return None
    return data.cast(pa.large_binary())


def _uuid_bytes(data: pa.Array) -> pa.Array | None:
    """The 16 bytes of each canonical UUID text and nothing for an empty value; None if any value is neither."""
    offsets = np.frombuffer(data.buffers()[1], dtype=np.int64)[data.offset : data.offset + len(data) + 1]
    lengths = np.diff(offsets)
    full = lengths == 36
    if not (full | (lengths == 0)).all():
        return None
    raw = np.empty((0, 16), dtype=np.uint8)
    if full.any():
        text = np.frombuffer(data.buffers()[2], dtype=np.uint8)[offsets[:-1][full, None] + np.arange(36)]
        nibbles = _HEX_VALUE[text[:, _UUID_HEX]]
        if not (text[:, _UUID_DASHES] == ord("-")).all() or (nibbles < 0).any():
            return None
        raw = ((nibbles[:, 0::2] << 4) | nibbles[:, 1::2]).astype(np.uint8)
    out_offsets = np.concatenate([[0], np.cumsum(np.where(full, 16, 0))]).astype(np.int64)
    return pa.Array.from_buffers(
        pa.large_binary(), len(data), [None, pa.py_buffer(out_offsets.tobytes()), pa.py_buffer(raw.tobytes())]
    )


def _stamps(data: pa.Array) -> pa.Array | None:
    """`rfc3339` of every value; None unless every value is in strict RFC 3339 UTC form."""
    text = data.cast(pa.large_string())
    if not pc.all(pc.match_substring_regex(text, _STAMP)).as_py():
        return None
    trimmed = pc.replace_substring_regex(text, r"^(.*)\.([0-9]*?)0*Z$", r"\1.\2Z")
    return pc.replace_substring_regex(trimmed, r"\.Z$", "Z").cast(pa.large_binary())


def _length_prefixed(data: pa.Array) -> list[pa.Array]:
    """`_field` of every value: its 8-byte big-endian length, then the value."""
    lengths = pc.binary_length(data).to_numpy().astype(">u8")
    offsets = np.arange(0, 8 * len(data) + 1, 8, dtype=np.int64)
    prefix = pa.Array.from_buffers(
        pa.large_binary(), len(data), [None, pa.py_buffer(offsets.tobytes()), pa.py_buffer(lengths.tobytes())]
    )
    return [prefix, data]


def _payloads_by_column(events: pd.DataFrame) -> list[bytes] | None:
    if events.empty:
        return []
    parts: list[pa.Array] = []
    for column in (*UUID_FIELDS_A, "service_principal", *UUID_FIELDS_B, *TEXT_FIELDS):
        data = _text(events[column])
        if data is not None and column in UUID_FIELDS_A + UUID_FIELDS_B:
            data = _uuid_bytes(data)
        elif data is not None and column == "entered_at_utc":
            data = _stamps(data)
        if data is None:
            return None
        parts.extend(_length_prefixed(data))
    joined = pc.binary_join_element_wise(*parts, pa.scalar(b"", type=pa.large_binary()))
    payload: list[bytes] = joined.to_pylist()
    return payload


def payloads_by_row(events: pd.DataFrame) -> list[bytes]:
    """`payloads`, one event at a time in Python (the reference implementation)."""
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
