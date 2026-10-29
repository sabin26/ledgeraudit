import pandas as pd

from ledgeraudit import baseline

Tables = dict[str, pd.DataFrame]


def _failed(tables: Tables) -> set[str]:
    result = baseline.run_checks(tables)
    return set(result.loc[~result["passed"], "check_id"])


def test_all_39_checks_pass_on_a_clean_ledger(ledger: Tables) -> None:
    result = baseline.run_checks(ledger)
    assert len(result) == 39
    assert result["passed"].all()


def test_unbalanced_line_fails_balance_and_tb(ledger: Tables) -> None:
    lines = ledger["journal_lines"].copy()
    lines.loc[0, "debit"] += 1 if lines.loc[0, "debit"] > 0 else 0
    lines.loc[0, "credit"] += 1 if lines.loc[0, "credit"] > 0 else 0
    ledger["journal_lines"] = lines
    assert {"B01", "B02", "B06"} <= _failed(ledger)


def test_invoice_number_gap_fails_numbering(ledger: Tables) -> None:
    inv = ledger["sales_invoices"].copy()
    inv = inv[inv["invoice_number"] != "INV-2"]
    ledger["sales_invoices"] = inv
    assert "B09" in _failed(ledger)


def test_edited_audit_event_fails_hash(ledger: Tables) -> None:
    audit = ledger["audit_events"].copy()
    audit.loc[5, "result_code"] = "TAMPERED"
    ledger["audit_events"] = audit
    assert _failed(ledger) == {"B36"}


def test_screening_facts_on_fixture(ledger: Tables) -> None:
    facts = baseline.screening_facts(ledger).set_index("finding")["count"]
    assert facts["purchase orders approved by their creator"] == 3
    assert facts["invoice lines not at a list price"] == 0
    assert facts["credit sale to the walk-in customer"] == 0
