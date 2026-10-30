import pandas as pd
import pytest

from ledgeraudit.layer2 import chain

Tables = dict[str, pd.DataFrame]


def test_rfc3339_trims_fraction_zeros() -> None:
    assert chain.rfc3339("2026-07-17T02:21:18.912480Z") == "2026-07-17T02:21:18.91248Z"
    assert chain.rfc3339("2026-07-17T02:21:18.000000Z") == "2026-07-17T02:21:18Z"


def test_recompute_matches_fixture_chain(ledger: Tables) -> None:
    audit = ledger["audit_events"]
    assert (chain.recompute(audit) == audit["event_hash"].to_numpy()).all()


def test_edit_breaks_hash_and_rechain_repairs(ledger: Tables) -> None:
    audit = ledger["audit_events"].copy()
    audit.loc[10, "actor_id"] = ""
    recomputed = chain.recompute(audit)
    assert (recomputed != audit["event_hash"].to_numpy()).sum() == 1
    repaired = chain.rechain(audit, 10)
    assert (chain.recompute(repaired) == repaired["event_hash"].to_numpy()).all()
    assert (repaired["event_hash"].iloc[:10] == audit["event_hash"].iloc[:10]).all()
    assert repaired.loc[11, "prior_chain_hash"] == repaired.loc[10, "event_hash"]


def test_chain_heads_take_the_last_hash_per_group(ledger: Tables) -> None:
    audit = ledger["audit_events"]
    groups = audit["entered_at"].dt.date.astype("str")
    heads = chain.chain_heads(audit, groups)
    last = audit.groupby(groups)["event_hash"].last()
    assert heads.set_index("group")["head_hash"].equals(last.rename("head_hash").rename_axis("group"))


def test_column_payloads_equal_the_row_by_row_reference(ledger: Tables, monkeypatch: pytest.MonkeyPatch) -> None:
    audit = ledger["audit_events"].copy()
    # Optional UUIDs left empty, a whole-second timestamp, a fraction of zeros and non-ASCII text.
    audit.loc[3, "session_id"] = ""
    audit.loc[4, "entered_at_utc"] = "2026-07-17T02:21:18Z"
    audit.loc[5, "entered_at_utc"] = "2026-07-17T02:21:18.000000Z"
    audit.loc[6, "reason_text"] = "भुक्तानी फिर्ता"
    assert chain._payloads_by_column(audit) == chain.payloads_by_row(audit)
    # Several chunks, and a chunk with a non-canonical UUID that is built row by row.
    monkeypatch.setattr(chain, "_CHUNK", 7)
    audit.loc[20, "event_id"] = audit.loc[20, "event_id"].replace("-", "")
    assert chain._payloads_by_column(audit.iloc[14:21]) is None
    assert chain.payloads(audit) == chain.payloads_by_row(audit)
