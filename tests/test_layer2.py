"""Positive and negative cases for every Layer 2 analytic on the hand-built mini-ledger."""

import numpy as np
import pandas as pd

from ledgeraudit.inject.rechain import delete_events, rechain_from
from ledgeraudit.layer1.base import LedgerView
from ledgeraudit.layer2 import analytics, chain, chronology, integrity
from ledgeraudit.layer2.engine import ORDER, run_layer2
from ledgeraudit.registry import load_registry

Tables = dict[str, pd.DataFrame]
REG = load_registry()


def reference(t: Tables) -> analytics.Reference:
    return analytics.build_reference(LedgerView(t), set(t["journal_entries"]["entry_id"]), REG)


def commit_position(t: Tables, entry_id: str) -> int:
    events = t["audit_events"]
    return int(
        np.flatnonzero(
            ((events["action_name"] == "journal.commit") & (events["resource_id"] == entry_id)).to_numpy()
        )[0]
    )


def a_sale_entry(t: Tables) -> str:
    inv = t["sales_invoices"]
    return str(inv.loc[inv["payment_method"] == "CREDIT", "entry_id"].iloc[1])


def test_clean_fixture_raises_only_expected_findings(ledger: Tables) -> None:
    anchors = integrity.checkpoints(ledger["audit_events"])
    result = run_layer2(ledger, REG, reference(ledger), anchors)
    integrity_rules = {"L2-AT-01", "L2-AT-02", "L2-AT-03", "L2-CHR-01", "L2-CHR-02", "L2-DUP-01", "L2-JE-01"}
    assert not set(result.findings["rule_id"]) & integrity_rules
    assert set(result.coverage["rule_id"]) == set(ORDER)


def test_at01_naive_edit_is_attributed_to_its_entry(ledger: Tables) -> None:
    entry = a_sale_entry(ledger)
    pos = commit_position(ledger, entry)
    events = ledger["audit_events"].copy()
    events.loc[pos, "after_ref"] = "ird-platform/resolved-posting/v2:sha256:" + "0" * 64
    ledger["audit_events"] = events
    rows = integrity.at01_chain(LedgerView(ledger), REG["L2-AT-01"]).rows
    assert rows["entry_id"].tolist() == [entry]


def test_at01_naive_delete_breaks_link_and_sequence(ledger: Tables) -> None:
    entry = a_sale_entry(ledger)
    seq = int(ledger["audit_events"].iloc[commit_position(ledger, entry)]["tenant_sequence"])
    events, _ = delete_events(ledger["audit_events"], [seq], renumber_after=False)
    ledger["audit_events"] = events
    rows = integrity.at01_chain(LedgerView(ledger), REG["L2-AT-01"]).rows
    assert (rows["entity_type"] == "audit_segment").all() and len(rows) == 1
    assert "prior hash does not link" in rows["observed"].iloc[0]
    assert rows["evidence"].iloc[0]["first_break"] == seq + 1


def test_at01_timestamp_regression_over_limit(ledger: Tables) -> None:
    events = ledger["audit_events"].copy()
    events.loc[20, "entered_at"] = events.loc[19, "entered_at"] - pd.Timedelta(seconds=120)
    ledger["audit_events"] = events
    rows = integrity.at01_chain(LedgerView(ledger), REG["L2-AT-01"]).rows
    assert rows["observed"].str.contains("s earlier").any()


def test_at02_full_rehash_is_localised_to_its_day(ledger: Tables) -> None:
    anchors = integrity.checkpoints(ledger["audit_events"])
    entry = a_sale_entry(ledger)
    pos = commit_position(ledger, entry)
    events = ledger["audit_events"].copy()
    events.loc[pos, "actor_id"] = "019f6de0-d057-7488-93af-0fdc548c49c2"
    ledger["audit_events"] = rechain_from(events, pos)
    assert integrity.at01_chain(LedgerView(ledger), REG["L2-AT-01"]).rows.empty  # chain is self-consistent
    rows = integrity.at02_checkpoints(LedgerView(ledger), REG["L2-AT-02"], anchors).rows
    day = integrity.event_days(events).iloc[pos]
    assert rows["entity_id"].tolist() == [f"day {day}"]
    assert entry in rows["evidence"].iloc[0]["entries_in_segment"]


def test_at02_rechained_delete_with_renumbering_flags_one_day(ledger: Tables) -> None:
    anchors = integrity.checkpoints(ledger["audit_events"])
    entry = a_sale_entry(ledger)
    seq = int(ledger["audit_events"].iloc[commit_position(ledger, entry)]["tenant_sequence"])
    events, first = delete_events(ledger["audit_events"], [seq], renumber_after=True)
    ledger["audit_events"] = rechain_from(events, first)
    assert integrity.at01_chain(LedgerView(ledger), REG["L2-AT-01"]).rows.empty
    rows = integrity.at02_checkpoints(LedgerView(ledger), REG["L2-AT-02"], anchors).rows
    assert len(rows) == 1
    assert integrity.at02_checkpoints(LedgerView(ledger), REG["L2-AT-02"], None).rows.empty


def test_at03_missing_commit_document_and_posting_event(ledger: Tables) -> None:
    entry = a_sale_entry(ledger)
    seq = int(ledger["audit_events"].iloc[commit_position(ledger, entry)]["tenant_sequence"])
    events, first = delete_events(ledger["audit_events"], [seq], renumber_after=True)
    ledger["audit_events"] = rechain_from(events, first)
    rows = integrity.at03_coverage(LedgerView(ledger), REG["L2-AT-03"]).rows
    assert rows["entry_id"].tolist() == [entry]
    je = ledger["journal_entries"].copy()
    receipt = je.index[je["document_kind"] == "MANUAL_JOURNAL"][0]
    je.loc[receipt, "document_id"] = "019f0000-0000-7000-8000-000000000000"
    ledger["journal_entries"] = je
    rows = integrity.at03_coverage(LedgerView(ledger), REG["L2-AT-03"]).rows
    assert {"document missing", "no posting event for the document"} <= set(rows["observed"])


def backdate(t: Tables, entry: str, days: int) -> None:
    je = t["journal_entries"].copy()
    mask = je["entry_id"] == entry
    je.loc[mask, "business_date_ad"] = je.loc[mask, "business_date_ad"] - pd.Timedelta(days=days)
    cal = t["calendar"].set_index("ad_date")
    day = je.loc[mask, "business_date_ad"].iloc[0]
    je.loc[mask, "bs_year"] = int(cal.loc[day, "bs_year"])
    je.loc[mask, "bs_month"] = int(cal.loc[day, "bs_month"])
    t["journal_entries"] = je


def test_chr01_backdated_entry_and_filed_period(ledger: Tables) -> None:
    je = ledger["journal_entries"]
    entry = str(je.loc[je["business_date_ad"].idxmax(), "entry_id"])
    backdate(ledger, entry, 45)
    rows = chronology.chr01_chronology(LedgerView(ledger), REG["L2-CHR-01"]).rows
    assert set(rows["entry_id"]) == {entry}
    assert rows["observed"].str.contains("days after its business date").any()
    assert rows["observed"].str.contains("after the deadline").any()


def test_chr01_quiet_on_same_day_entries(ledger: Tables) -> None:
    assert chronology.chr01_chronology(LedgerView(ledger), REG["L2-CHR-01"]).rows.empty


def test_chr01_voucher_order_inversion(ledger: Tables) -> None:
    je = ledger["journal_entries"].copy()
    late = je["voucher_seq"].idxmax()
    first = je["voucher_seq"].idxmin()
    je.loc[late, "voucher_seq"], je.loc[first, "voucher_seq"] = (
        je.loc[first, "voucher_seq"],
        je.loc[late, "voucher_seq"],
    )
    ledger["journal_entries"] = je
    rows = chronology.chr01_chronology(LedgerView(ledger), REG["L2-CHR-01"]).rows
    assert rows["expected"].str.startswith("voucher order").any()


def test_chr02_simulated_close(ledger: Tables) -> None:
    assert chronology.chr02_closed_period(LedgerView(ledger), REG["L2-CHR-02"]).rows.empty
    entry = a_sale_entry(ledger)
    je = ledger["journal_entries"].copy()
    mask = je["entry_id"] == entry
    je.loc[mask, "entered_at_utc"] = je.loc[mask, "entered_at_utc"] + pd.Timedelta(days=60)
    ledger["journal_entries"] = je
    assert chronology.chr02_closed_period(LedgerView(ledger), REG["L2-CHR-02"]).rows["entry_id"].tolist() == [
        entry
    ]


def test_mat01_flags_entries_above_performance_materiality(ledger: Tables) -> None:
    ref = reference(ledger)
    rows = analytics.mat01_materiality(LedgerView(ledger), REG["L2-MAT-01"], ref).rows
    above = ledger["journal_entries"]["debit_total"] > ref.performance_materiality
    assert len(rows) == int(above.sum())
    assert ref.performance_materiality == round(ref.overall_materiality * 0.6)


def test_an01_flags_cells_outside_the_interval(ledger: Tables) -> None:
    view = LedgerView(ledger)
    cells = analytics.monthly_cells(view)
    cell = cells.iloc[0]
    ref = reference(ledger)
    ref.cell_rate = pd.DataFrame(
        {
            "account_code": [cell["account_code"]],
            "branch_code": [cell["branch_code"]],
            "mean": [cell["net"] / cell["days"] * 10],
            "std": [1.0],
            "count": [5],
        }
    )
    ref.ratio_expectation = ref.ratio_expectation.iloc[0:0]
    rows = analytics.an01_analytics(view, REG["L2-AN-01"], ref).rows
    assert rows["entity_id"].str.startswith(f"{cell['account_code']}/{cell['branch_code']}/").any()
    ref.cell_rate["mean"] = cell["net"] / cell["days"]
    ref.cell_rate["std"] = abs(cell["net"]) + 1.0
    assert analytics.an01_analytics(view, REG["L2-AN-01"], ref).rows.empty


def test_dup01_duplicate_payment_same_branch_only(ledger: Tables) -> None:
    pay = ledger["supplier_payments"]
    goods = pay[pay["withholding_rule"] == "EXEMPT_PAYMENT"].iloc[[0]].copy()
    goods["payment_id"] = "dup-1"
    goods["reference"] = "PAY-DUP-1"
    goods["entry_id"] = "dup-entry"
    goods["payment_date"] = goods["payment_date"] + pd.Timedelta(days=2)
    ledger["supplier_payments"] = pd.concat([pay, goods], ignore_index=True)
    rows = analytics.dup01_duplicates(LedgerView(ledger), REG["L2-DUP-01"]).rows
    assert "dup-entry" in set(rows["entry_id"])
    other = goods.assign(branch_code="BTL" if goods["branch_code"].iloc[0] != "BTL" else "HO")
    ledger["supplier_payments"] = pd.concat([pay, other], ignore_index=True)
    assert analytics.dup01_duplicates(LedgerView(ledger), REG["L2-DUP-01"]).rows.empty


def test_dup01_document_paid_twice_and_split_expenses(ledger: Tables) -> None:
    alloc = ledger["supplier_payment_allocations"]
    extra = alloc.iloc[[0]].copy()
    extra["payment_id"] = ledger["supplier_payments"]["payment_id"].iloc[-1]
    ledger["supplier_payment_allocations"] = pd.concat([alloc, extra], ignore_index=True)
    rows = analytics.dup01_duplicates(LedgerView(ledger), REG["L2-DUP-01"]).rows
    assert rows["expected"].str.contains("paid at most once").any()
    ex = ledger["purchase_expenses"]
    parts = ex.iloc[[0, 0]].copy()
    parts["expense_id"] = ["split-a", "split-b"]
    parts["entry_id"] = ["split-ea", "split-eb"]
    parts["total"] = [4_600_000, 4_700_000]
    ledger["purchase_expenses"] = pd.concat([ex, parts], ignore_index=True)
    rows = analytics.dup01_duplicates(LedgerView(ledger), REG["L2-DUP-01"]).rows
    assert {"split-ea", "split-eb"} <= set(rows["entry_id"])


def test_ben01_nonconforming_population(ledger: Tables) -> None:
    rule = REG["L2-BEN-01"]
    lines = ledger["journal_lines"]
    big = pd.concat([lines] * 40, ignore_index=True)
    rng = np.random.default_rng(0)
    big["debit"] = np.where(big["debit"] > 0, rng.integers(500_000, 599_999, len(big)), 0)
    big["credit"] = np.where(big["credit"] > 0, rng.integers(500_000, 599_999, len(big)), 0)
    ledger["journal_lines"] = big
    rows = analytics.ben01_benford(LedgerView(ledger), rule).rows
    assert len(rows) >= 1 and rows["observed"].str.contains("nonconformity").all()


def test_je01_manual_journal_to_revenue(ledger: Tables) -> None:
    ref = reference(ledger)
    assert analytics.je01_risk(LedgerView(ledger), REG["L2-JE-01"], ref).rows.empty
    je = ledger["journal_entries"]
    receipt = je.loc[je["document_kind"] == "MANUAL_JOURNAL", "entry_id"].iloc[0]
    lines = ledger["journal_lines"].copy()
    lines.loc[(lines["entry_id"] == receipt) & (lines["account_code"] == "1100"), "account_code"] = "4000"
    ledger["journal_lines"] = lines
    rows = analytics.je01_risk(LedgerView(ledger), REG["L2-JE-01"], ref).rows
    assert rows["entry_id"].tolist() == [receipt]
    assert "manual_to_revenue" in rows["observed"].iloc[0] and "rare_pair" in rows["observed"].iloc[0]


def test_sod01_self_approved_purchase_orders(ledger: Tables) -> None:
    assert len(analytics.sod01_segregation(LedgerView(ledger), REG["L2-SOD-01"]).rows) == 3
    po = ledger["purchase_orders"].copy()
    po["approved_by_creator"] = False
    ledger["purchase_orders"] = po
    assert analytics.sod01_segregation(LedgerView(ledger), REG["L2-SOD-01"]).rows.empty


def test_checkpoints_cover_every_day(ledger: Tables) -> None:
    anchors = integrity.checkpoints(ledger["audit_events"])
    assert anchors["events"].sum() == len(ledger["audit_events"])
    assert anchors["head_hash"].iloc[-1] == ledger["audit_events"]["event_hash"].iloc[-1]
    assert chain.ZERO_HASH not in set(anchors["head_hash"])
