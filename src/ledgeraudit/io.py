"""Typed, validated loading of the read-only export, with a manifest check and a Parquet cache.

The dataset directory is never written to. The cache lives in the git-ignored `.cache/` and is keyed
by the manifest digest, so a changed export can never be served from a stale cache.
"""

from __future__ import annotations

import hashlib
import logging
import time
from pathlib import Path

import pandas as pd

from ledgeraudit.config import Config
from ledgeraudit.money import to_paisa
from ledgeraudit.schema import SPECS, TABLES, TableSpec, validate_all

log = logging.getLogger(__name__)

# receivable_balances.last_settled_on uses this sentinel for "never settled".
NEVER_SETTLED_SENTINEL = "1000-01-01"


class ManifestMismatchError(RuntimeError):
    pass


def sha256_file(path: Path, chunk: int = 1 << 22) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        while block := handle.read(chunk):
            digest.update(block)
    return digest.hexdigest()


def read_manifest(manifest: Path) -> dict[str, str]:
    """Map file name (e.g. 'journal_entries.csv') to its pinned SHA-256."""
    pinned: dict[str, str] = {}
    for line in manifest.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        digest, _, rel = line.partition("  ")
        pinned[Path(rel.strip()).name] = digest.strip()
    return pinned


def verify_manifest(data_dir: Path, manifest: Path) -> str:
    """Check every pinned file; return the manifest's own SHA-256 (recorded with each run)."""
    pinned = read_manifest(manifest)
    expected_files = {f"{name}.csv" for name in TABLES}
    if set(pinned) != expected_files:
        raise ManifestMismatchError(f"manifest lists {sorted(set(pinned) ^ expected_files)} unexpectedly")
    bad = [name for name, digest in sorted(pinned.items()) if sha256_file(data_dir / name) != digest]
    if bad:
        raise ManifestMismatchError(f"files differ from {manifest}: {bad}; refusing to run")
    return sha256_file(manifest)


def read_csv_text(path: Path) -> pd.DataFrame:
    return pd.read_csv(path, dtype=str, keep_default_na=False, engine="pyarrow")


def type_table(spec: TableSpec, raw: pd.DataFrame) -> pd.DataFrame:
    frame = raw.copy()
    if spec.name == "audit_events":
        frame["entered_at"] = frame["entered_at_utc"]
    for col in spec.money:
        frame[col] = to_paisa(frame[col], empty_as_zero=col in spec.money_empty_as_zero)
    for col in spec.ints:
        if (frame[col] == "").any():
            raise ValueError(f"{spec.name}.{col} has empty integers")
        frame[col] = frame[col].astype("int64")
    for col in spec.nullable_ints:
        frame[col] = pd.to_numeric(frame[col].replace("", None)).astype("Int64")
    for col in spec.floats:
        frame[col] = frame[col].astype("float64")
    for col in spec.flags:
        values = set(frame[col].unique())
        if not values <= {"0", "1"}:
            raise ValueError(f"{spec.name}.{col} has non-flag values {sorted(values)[:5]}")
        frame[col] = frame[col] == "1"
    for col in spec.dates:
        text = frame[col].where(~frame[col].isin(["", NEVER_SETTLED_SENTINEL]), None)
        frame[col] = pd.to_datetime(text, format="%Y-%m-%d")
    for col in spec.timestamps:
        text = frame[col].where(frame[col] != "", None)
        frame[col] = pd.to_datetime(text, format="ISO8601", utc=True)
    return frame


def load_tables(cfg: Config, *, use_cache: bool = True, validate: bool = True) -> dict[str, pd.DataFrame]:
    """All 32 tables, typed. Verifies the manifest first and refuses to run on a mismatch."""
    started = time.perf_counter()
    manifest_digest = verify_manifest(cfg.data_dir, cfg.manifest)
    cache = cfg.cache_dir / "raw" / manifest_digest[:16]
    tables: dict[str, pd.DataFrame] = {}
    if use_cache and all((cache / f"{name}.parquet").exists() for name in TABLES):
        for name in TABLES:
            tables[name] = pd.read_parquet(cache / f"{name}.parquet")
        log.info("loaded %d tables from cache in %.1fs", len(tables), time.perf_counter() - started)
        return tables
    for name in TABLES:
        tables[name] = type_table(SPECS[name], read_csv_text(cfg.data_dir / f"{name}.csv"))
    if validate:
        validate_all(tables)
    if use_cache:
        cache.mkdir(parents=True, exist_ok=True)
        for name, frame in tables.items():
            frame.to_parquet(cache / f"{name}.parquet", index=False)
    log.info("loaded and validated %d tables in %.1fs", len(tables), time.perf_counter() - started)
    return tables


def manifest_digest(cfg: Config) -> str:
    return sha256_file(cfg.manifest)
