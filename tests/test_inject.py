"""Injectors: property tests (the intended detector fires and no unrelated decision rule does) and unit
tests of the editing helpers, on hand-built mini-ledgers."""

from __future__ import annotations

from functools import lru_cache

import numpy as np
import pandas as pd
import pytest
from hypothesis import HealthCheck, assume, given, settings
from hypothesis import strategies as st

from ledgeraudit.calendar import npt_date
from ledgeraudit.inject.base import Plan, fit_train_model, numbers_by_entry
from ledgeraudit.inject.carriers import build_pools
from ledgeraudit.inject.catalogue import CATALOGUE, CODES, ViolationType
from ledgeraudit.inject.ops import (
    SERIES_RE,
    MatchedSlots,
    World,
    allocate_vat,
    insert_entry,
    seal,
    series_numbers,
    shift_series,
)
from ledgeraudit.inject.pipeline import WorldSpec, entry_labels, injection_frame, type_counts
from ledgeraudit.inject.rechain import rechain_from
from ledgeraudit.layer1.base import LedgerView
from ledgeraudit.layer1.engine import run_layer1
from ledgeraudit.layer2 import chain
from ledgeraudit.layer2.analytics import build_reference
from ledgeraudit.layer2.engine import run_layer2
from ledgeraudit.layer2.integrity import checkpoints
from ledgeraudit.registry import load_registry
from tests.fixtures.builder import standard_ledger

REG = load_registry()
# Rules whose firing flags an entry for review (docs/decisions.md D-12): critical / high / medium Layer 1
# rules
# and the Layer 2 integrity and chronology checks. Low-severity interpretive rules are natural findings.
DECISION = {
    r
    for r, x in REG.items()
    if (x.layer == 1 and x.severity in ("critical", "high", "medium"))
    or (x.layer == 2 and x.category in ("integrity", "chronology"))
}
Tables = dict[str, pd.DataFrame]


@lru_cache(maxsize=4)
def fixture(seed: int) -> Tables:
    return standard_ledger(seed=seed, n_sales=60)


def fired(world: Tables, anchors: pd.DataFrame, ref: object) -> set[str]:
    f1 = run_layer1(world, REG).findings
    f2 = run_layer2(world, REG, ref, anchors).findings  # type: ignore[arg-type]
    return (set(f1["rule_id"]) | set(f2["rule_id"])) & DECISION


def apply(
    vtype: ViolationType, base: Tables, rng_seed: int, matched: bool = False
) -> tuple[World, pd.DataFrame, list[dict[str, object]]]:
    entries = set(base["journal_entries"]["entry_id"])
    je = base["journal_entries"]
    plan = Plan(
        vtype.code,
        "train",
        1,
        build_pools(base, entries)[vtype.pool],
        fit_train_model(base, entries),
        1.0,
        set(),
        (je["business_date_ad"].min(), je["business_date_ad"].max()),
    )
    rng = np.random.default_rng(rng_seed)
    world = World(dict(base))
    if matched:
        after_all = je["business_date_ad"].max() + pd.Timedelta(days=1)
        world.slots = MatchedSlots.from_ledger(je, after_all, np.random.default_rng(rng_seed + 1))
    if vtype.phase == "contemporaneous":
        world, recs = vtype.injector(world, rng, plan)
        world = seal(world)
        return world, checkpoints(world["audit_events"]), recs
    world = seal(world)
    anchors = checkpoints(world["audit_events"])
    world, recs = vtype.injector(world, rng, plan)
    if vtype.phase == "tamper_rehash":
        events = world["audit_events"].reset_index(drop=True)
        dirty = np.flatnonzero(events["event_id"].isin(world.pending.dirty_event_ids).to_numpy())
        if len(dirty):
            world["audit_events"] = rechain_from(events, int(dirty[0]))
    return world, anchors, recs


@pytest.mark.parametrize("vtype", CATALOGUE, ids=[f"{v.code}-{v.phase}" for v in CATALOGUE])
@settings(max_examples=3, deadline=None, suppress_health_check=[HealthCheck.too_slow])
@given(seed=st.integers(0, 2), rng_seed=st.integers(0, 10_000))
def test_injection_fires_only_its_detectors(vtype: ViolationType, seed: int, rng_seed: int) -> None:
    base = fixture(seed)
    ref = build_reference(LedgerView(base), set(base["journal_entries"]["entry_id"]), REG)
    before = fired(base, checkpoints(base["audit_events"]), ref)
    world, anchors, recs = apply(vtype, base, rng_seed)
    assume(len(recs) > 0)
    after = fired(world, anchors, ref) - before
    assert after <= set(vtype.expected_rules), (vtype.code, after)
    if vtype.expected_rules:
        assert after & set(vtype.expected_rules), (vtype.code, "intended detector silent")
    else:
        assert not after
    touched = set(recs[0]["entries"])  # type: ignore[arg-type]
    known = set(world["journal_entries"]["entry_id"])
    assert touched and touched <= known


@pytest.mark.parametrize("vtype", CATALOGUE, ids=[f"{v.code}-{v.phase}" for v in CATALOGUE])
@settings(max_examples=2, deadline=None, suppress_health_check=[HealthCheck.too_slow])
@given(seed=st.integers(0, 2), rng_seed=st.integers(0, 10_000))
def test_matched_slots_keep_detectors_and_business_day(vtype: ViolationType, seed: int, rng_seed: int) -> None:
    """The exploratory matched slot rule (D-75) changes where new entries sit, not what fires, and keeps each new
    entry on its business day and in time order."""
    base = fixture(seed)
    ref = build_reference(LedgerView(base), set(base["journal_entries"]["entry_id"]), REG)
    before = fired(base, checkpoints(base["audit_events"]), ref)
    world, anchors, recs = apply(vtype, base, rng_seed, matched=True)
    assume(len(recs) > 0)
    after = fired(world, anchors, ref) - before
    assert after <= set(vtype.expected_rules), (vtype.code, after)
    je = world["journal_entries"].sort_values("voucher_seq")
    new = je[je["entry_id"].isin(world.pending.new_entries)]
    assert (npt_date(new["entered_at_utc"]) == new["business_date_ad"]).all()
    assert (je["entered_at_utc"].cummax() - je["entered_at_utc"]).dt.total_seconds().max() < 60


def test_every_type_is_catalogued_with_a_rule_and_layer() -> None:
    assert len(CODES) == 30
    for v in CATALOGUE:
        assert v.target_layer in ("L1", "L2", "L3")
        assert (v.rule_id in REG) == (v.target_layer != "L3")
        assert v.expected_rules <= set(REG)


def test_sealed_world_keeps_chain_and_trial_balance_consistent() -> None:
    base = fixture(0)
    world, _, recs = apply(next(v for v in CATALOGUE if v.code == "V21"), base, 1)
    assert recs
    events = world["audit_events"]
    assert (chain.recompute(events) == events["event_hash"].to_numpy()).all()
    assert (events["tenant_sequence"].diff().dropna() == 1).all()
    tb = world["trial_balance_monthly"]
    assert int(tb["debit"].sum()) == int(world["journal_lines"]["debit"].sum())


def test_allocate_vat_sums_to_the_header_and_stays_within_a_paisa() -> None:
    taxables = np.array([394400, 1, 50, 150, 99999, 12345678], dtype="int64")
    vats = allocate_vat(taxables)
    assert int(vats.sum()) == (int((taxables * 1300).sum()) + 5000) // 10000
    assert (np.abs(vats - taxables * 0.13) <= 1).all()
    assert allocate_vat(np.array([], dtype="int64")).size == 0


def test_shift_series_renumbers_every_reference() -> None:
    w = World(dict(fixture(0)))
    shift_series(w, "INV-", 3, 2)
    numbers = set(w["sales_invoices"]["invoice_number"])
    assert "INV-3" not in numbers and "INV-2" in numbers
    for table in ("sales_invoice_lines", "receivable_balances", "inventory_movements"):
        refs = set(w[table]["invoice_number"]) - {""}
        assert refs <= numbers


@given(
    st.lists(st.text(alphabet="INV-PKR1029\n", max_size=9), min_size=1, max_size=30),
    st.sampled_from(["INV-", "PKR-INV-", "", "INV-1", "IN"]),
    st.booleans(),
)
def test_series_numbers_match_the_series_regex(values: list[str], prefix: str, non_ascii: bool) -> None:
    column = pd.Series([*values, "INV-१२"] if non_ascii else values, dtype="str")
    parts = column.str.extract(SERIES_RE)
    expected = pd.to_numeric(parts[1], errors="coerce").where(parts[0] == prefix)
    pd.testing.assert_series_equal(series_numbers(column, prefix), expected.astype("float64"), check_names=False)


def test_numbers_by_entry_equal_the_last_number_of_each_entry() -> None:
    w = World(dict(fixture(0)))
    inv = w["sales_invoices"]
    w["sales_invoices"] = pd.concat([inv, inv.iloc[[0]].assign(invoice_number="INV-999")], ignore_index=True)
    receipts = w["payments"][["payment_entry_id", "entry_id"]].merge(
        w["payment_allocations"][["payment_entry_id", "invoice_number"]], on="payment_entry_id"
    )
    for kind, rows, column in (
        ("INVOICE", w["sales_invoices"], "invoice_number"),
        ("CREDIT_NOTE", w["credit_notes"], "credit_note_number"),
        ("MANUAL_JOURNAL", receipts, "invoice_number"),
    ):
        assert numbers_by_entry(w, kind).to_dict() == dict(zip(rows["entry_id"], rows[column], strict=True))
    assert numbers_by_entry(w, "INVOICE")[inv["entry_id"].iloc[0]] == "INV-999"


def test_insert_entry_keeps_voucher_order_and_balances() -> None:
    w = World(dict(fixture(0)))
    template = str(w["journal_entries"].iloc[5]["entry_id"])
    seq = int(w["journal_entries"].iloc[5]["voucher_seq"])
    day = w["journal_entries"].iloc[5]["business_date_ad"]
    new = insert_entry(
        w,
        np.random.default_rng(0),
        template_entry=template,
        business_date=day,
        kind="MANUAL_JOURNAL",
        document_id="doc",
        rule="builtin-manual-journal",
        created_by="USER-01",
        branch="HO",
        lines=[("1000", 100, 0, "Customer payment"), ("1100", 0, 100, "Customer payment")],
        split="train",
    )
    je = w["journal_entries"].set_index("entry_id")
    assert je.loc[new, "voucher_seq"] == seq + 1
    assert je["voucher_seq"].is_unique
    assert je.loc[new, "debit_total"] == je.loc[new, "credit_total"] == 100
    assert w.pending.new_entries == {new: "train"}


def test_type_counts_and_labels() -> None:
    counts = type_counts(7085, 0.03)
    assert sum(counts.values()) == round(0.03 * 7085) and len(counts) == 30
    assert max(counts.values()) - min(counts.values()) <= 1
    records = [
        {
            "violation_type": "V01",
            "variant": "x",
            "entries": ["e1"],
            "documents": [],
            "lines": [],
            "movements": [],
            "payments": [],
            "audit_events": [],
            "parameters": {},
            "magnitude_paisa": 5,
            "target_layer": "L1",
            "rule_id": "L1-DE-01",
            "expected_rules": ["L1-DE-01"],
            "phase": "contemporaneous",
        },
        {
            "violation_type": "V24",
            "variant": "y",
            "entries": ["e1", "e2"],
            "documents": [],
            "lines": [],
            "movements": [],
            "payments": [],
            "audit_events": [],
            "parameters": {},
            "magnitude_paisa": 7,
            "target_layer": "L3",
            "rule_id": "",
            "expected_rules": [],
            "phase": "contemporaneous",
        },
    ]
    frame = injection_frame(records, WorldSpec("w", "test", 1, 0.03, 1.0, 1))
    assert frame["injection_id"].tolist() == ["w-V01-001", "w-V24-001"]
    assert frame["magnitude_npr"].tolist() == ["0.05", "0.07"]
    labels = entry_labels(frame).set_index("entry_id")
    assert labels.loc["e1", "violation_types"] == ["V01", "V24"]
    assert labels.loc["e2", "violation_types"] == ["V24"]
