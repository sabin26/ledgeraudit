import pandas as pd
import pytest

from ledgeraudit.schema import SchemaViolationError, referential_violations, validate_all, validate_table

Tables = dict[str, pd.DataFrame]


def test_fixture_ledger_validates(ledger: Tables) -> None:
    validate_all(ledger)


def test_duplicate_key_is_rejected(ledger: Tables) -> None:
    entries = ledger["journal_entries"]
    with pytest.raises(SchemaViolationError):
        validate_table("journal_entries", pd.concat([entries, entries.head(1)], ignore_index=True))


def test_wrong_dtype_is_rejected(ledger: Tables) -> None:
    lines = ledger["journal_lines"].assign(debit=ledger["journal_lines"]["debit"].astype("float64"))
    with pytest.raises(SchemaViolationError):
        validate_table("journal_lines", lines)


def test_orphan_foreign_key_is_reported(ledger: Tables) -> None:
    lines = ledger["journal_lines"].copy()
    lines.loc[0, "entry_id"] = "00000000-0000-7000-8000-000000000000"
    ledger["journal_lines"] = lines
    problems = referential_violations(ledger)
    assert any(p.startswith("journal_lines.entry_id") for p in problems)
