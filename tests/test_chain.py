import pandas as pd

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
