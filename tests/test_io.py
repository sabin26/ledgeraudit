import hashlib
from pathlib import Path

import pandas as pd
import pytest

from ledgeraudit.io import ManifestMismatchError, read_manifest, type_table, verify_manifest
from ledgeraudit.schema import SPECS, TABLES


def _write_dataset(root: Path) -> Path:
    data = root / "data"
    data.mkdir()
    lines = []
    for name in TABLES:
        path = data / f"{name}.csv"
        path.write_text(f"header\n{name}\n", encoding="utf-8")
        lines.append(f"{hashlib.sha256(path.read_bytes()).hexdigest()}  data/{name}.csv")
    manifest = root / "MANIFEST.sha256"
    manifest.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return manifest


def test_manifest_verifies_and_refuses_on_change(tmp_path: Path) -> None:
    manifest = _write_dataset(tmp_path)
    assert len(read_manifest(manifest)) == len(TABLES)
    assert len(verify_manifest(tmp_path / "data", manifest)) == 64
    (tmp_path / "data" / "accounts.csv").write_text("tampered\n", encoding="utf-8")
    with pytest.raises(ManifestMismatchError):
        verify_manifest(tmp_path / "data", manifest)


def test_type_table_converts_money_dates_flags_and_sentinels() -> None:
    raw = pd.DataFrame(
        {
            "invoice_number": ["INV-1", "INV-2"],
            "branch_code": ["HO", "HO"],
            "buyer_party_code": ["SYS-CUSTOMER", "C00001"],
            "issued_on": ["2026-07-17", "2026-07-17"],
            "due_on": ["2026-07-17", "2026-08-16"],
            "total": ["4456.72", "13749.84"],
            "settled": ["4456.72", "0.00"],
            "last_settled_on": ["2026-07-18", "1000-01-01"],
            "open_state": ["0", "1"],
        },
        dtype="str",
    )
    typed = type_table(SPECS["receivable_balances"], raw)
    assert typed["total"].tolist() == [445672, 1374984]
    assert typed["open_state"].tolist() == [False, True]
    assert pd.isna(typed["last_settled_on"].iloc[1])
    assert str(typed["issued_on"].dtype).startswith("datetime64")


def test_type_table_rejects_bad_flags() -> None:
    raw = pd.DataFrame({"branch_code": ["HO"], "display_name": ["x"], "is_head_office": ["yes"]}, dtype="str")
    with pytest.raises(ValueError):
        type_table(SPECS["branches"], raw)
