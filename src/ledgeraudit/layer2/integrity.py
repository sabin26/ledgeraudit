"""Audit-trail integrity: L2-AT-01 (chain recomputes), L2-AT-02 (auditor checkpoints), L2-AT-03 (coverage)."""

from __future__ import annotations

import numpy as np
import pandas as pd

from ledgeraudit.calendar import npt_date
from ledgeraudit.layer1.base import LedgerView, Outcome, evidence_from, no_rows
from ledgeraudit.layer2 import chain
from ledgeraudit.registry import Rule

# The event that posts each document kind (resource_id = the entry's document_id).
POSTING_EVENT: dict[str, str] = {
    "INVOICE": "billing.invoice.issue",
    "CREDIT_NOTE": "billing.credit-note.issue",
    "MANUAL_JOURNAL": "receivables.receipt.post",
    "PURCHASE_BILL": "payables.bill.post",
    "PURCHASE_STOCK_RECEIPT": "purchasing.stock_receipt.post",
    "SUPPLIER_PAYMENT_ALLOCATION": "payables.payment.allocate",
    "PURCHASE_EXPENSE": "purchasing.expense.create",
}
# The table and key holding each document kind's document.
DOCUMENT_TABLE: dict[str, tuple[str, str]] = {
    "INVOICE": ("sales_invoices", "invoice_id"),
    "CREDIT_NOTE": ("credit_notes", "credit_note_id"),
    "MANUAL_JOURNAL": ("payments", "payment_entry_id"),
    "PURCHASE_BILL": ("purchase_bills", "bill_id"),
    "PURCHASE_STOCK_RECEIPT": ("goods_receipts", "goods_receipt_id"),
    "SUPPLIER_PAYMENT_ALLOCATION": ("supplier_payments", "payment_id"),
    "PURCHASE_EXPENSE": ("purchase_expenses", "expense_id"),
}


def event_entries(view: LedgerView, events: pd.DataFrame) -> pd.Series:
    """The journal entry an audit event concerns: its resource is the entry or the entry's document."""
    entries = view.t["journal_entries"]
    by_entry = pd.Series(entries["entry_id"].to_numpy(), index=entries["entry_id"].to_numpy())
    by_document = entries.drop_duplicates("document_id").set_index("document_id")["entry_id"]
    resolved = events["resource_id"].map(by_entry)
    return resolved.fillna(events["resource_id"].map(by_document)).fillna("").astype("str")


def event_days(events: pd.DataFrame) -> pd.Series:
    return npt_date(events["entered_at"]).dt.strftime("%Y-%m-%d")


def at01_chain(view: LedgerView, rule: Rule, payload: list[bytes] | None = None) -> Outcome:
    """Recompute every hash and link; report each broken event, the first break and its affected range."""
    events = view.t["audit_events"].reset_index(drop=True)
    limit = float(rule.params()["regression_seconds"])
    payload = payload if payload is not None else chain.payloads(events)
    recomputed = np.array(
        [
            chain.hash_event(s, p, b)
            for s, p, b in zip(
                events["tenant_sequence"].tolist(), events["prior_chain_hash"].tolist(), payload, strict=True
            )
        ],
        dtype=object,
    )
    stored = events["event_hash"].to_numpy()
    previous = np.concatenate([[chain.ZERO_HASH], stored[:-1]])
    bad_hash = recomputed != stored
    bad_link = events["prior_chain_hash"].to_numpy() != previous
    seq = events["tenant_sequence"].to_numpy()
    gap_after = np.concatenate([[seq[0] != 1], np.diff(seq) != 1])
    seconds = events["entered_at"].diff().dt.total_seconds().fillna(0).to_numpy()
    regression = seconds < -limit
    entries = event_entries(view, events)
    parts = []
    hashes = events[bad_hash].assign(entry_id=entries[bad_hash])
    if not hashes.empty:
        parts.append(
            pd.DataFrame(
                {
                    "entity_id": "seq " + hashes["tenant_sequence"].astype("str"),
                    "entity_type": "audit_event",
                    "entry_id": hashes["entry_id"],
                    "document_ref": hashes["resource_id"],
                    "expected": "event_hash recomputes from the event's fields",
                    "observed": "stored hash differs (" + hashes["action_name"] + ")",
                    "evidence": evidence_from(
                        hashes, ["tenant_sequence", "action_name", "resource_id", "event_hash"]
                    ),
                }
            )
        )
    breaks = events[bad_link | gap_after]
    if not breaks.empty:
        first = int(breaks["tenant_sequence"].iloc[0])
        last = int(seq[-1])
        kinds = np.where(bad_link[breaks.index], "prior hash does not link", "sequence gap before this event")
        parts.append(
            pd.DataFrame(
                {
                    "entity_id": "seq " + breaks["tenant_sequence"].astype("str"),
                    "entity_type": "audit_segment",
                    "entry_id": "",
                    "expected": "contiguous sequence linked to the previous event's hash",
                    "observed": [f"{k}; chain unverifiable from seq {first} to {last}" for k in kinds],
                    "evidence": [
                        {
                            "tenant_sequence": int(s),
                            "first_break": first,
                            "affected_until": last,
                            "previous_sequence": int(seq[i - 1]) if i > 0 else 0,
                        }
                        for i, s in zip(breaks.index, breaks["tenant_sequence"], strict=True)
                    ],
                }
            )
        )
    late = events[regression].assign(entry_id=entries[regression], seconds=seconds[regression])
    if not late.empty:
        parts.append(
            pd.DataFrame(
                {
                    "entity_id": "seq " + late["tenant_sequence"].astype("str"),
                    "entity_type": "audit_event",
                    "entry_id": late["entry_id"],
                    "document_ref": late["resource_id"],
                    "expected": f"entered no more than {limit:.0f} s before the previous event",
                    "observed": late["seconds"].map(lambda v: f"{-v:.1f} s earlier"),
                    "evidence": evidence_from(
                        late, ["tenant_sequence", "action_name", "entered_at_utc", "seconds"]
                    ),
                }
            )
        )
    out = pd.concat(parts, ignore_index=True) if parts else no_rows()
    return Outcome(out, len(events))


def checkpoints(events: pd.DataFrame) -> pd.DataFrame:
    """Daily chain-head anchors an auditor keeps off-system: day, first/last sequence, count, head hash."""
    events = events.reset_index(drop=True)
    heads = chain.chain_heads(events, event_days(events))
    return heads.rename(columns={"group": "day"})


def at02_checkpoints(
    view: LedgerView, rule: Rule, anchors: pd.DataFrame | None, payload: list[bytes] | None = None
) -> Outcome:
    """Re-hash each day's current events from the previous day's anchored head, with the anchored sequence
    numbers, and compare with that day's anchor. A day whose content changed is localised; days that were
    only re-chained (or renumbered) after an earlier edit pass."""
    if anchors is None or anchors.empty:
        return Outcome(no_rows(), 0, note="no checkpoints supplied")
    events = view.t["audit_events"].reset_index(drop=True)
    days = event_days(events)
    payload = payload if payload is not None else chain.payloads(events)
    groups = pd.Series(np.arange(len(events))).groupby(days.to_numpy())
    anchors = anchors.sort_values("first_sequence", kind="stable").reset_index(drop=True)
    entries = event_entries(view, events)
    rows = []
    prior = chain.ZERO_HASH
    current_heads = chain.chain_heads(events, days).set_index("group")["head_hash"].to_dict()
    entry_list = entries.tolist()
    for record in anchors.to_dict("records"):
        day, head = str(record["day"]), str(record["head_hash"])
        first_seq, count = int(record["first_sequence"]), int(record["events"])
        positions = np.asarray(groups.indices.get(day, []), dtype=int)
        intact = len(positions) == count
        if intact:
            digest = prior
            for offset, pos in enumerate(positions):
                digest = chain.hash_event(first_seq + offset, digest, payload[pos])
            intact = digest == head
        if not intact:
            current_head = str(current_heads.get(day, ""))
            touched = sorted({entry_list[i] for i in positions if entry_list[i]})
            rows.append(
                {
                    "entity_id": f"day {day}",
                    "entity_type": "audit_segment",
                    "entry_id": "",
                    "business_date": day,
                    "expected": f"{count} events re-hashing to anchor {head[:12]}",
                    "observed": f"{len(positions)} events; head {current_head[:12]}",
                    "evidence": {
                        "day": day,
                        "first_sequence": first_seq,
                        "last_sequence": int(record["last_sequence"]),
                        "entries_in_segment": touched,
                    },
                }
            )
        prior = head
    unanchored = sorted(set(days) - set(anchors["day"]))
    for day in unanchored:
        rows.append(
            {
                "entity_id": f"day {day}",
                "entity_type": "audit_segment",
                "entry_id": "",
                "business_date": day,
                "expected": "every day anchored",
                "observed": "events on a day with no checkpoint",
                "evidence": {"day": day, "entries_in_segment": []},
            }
        )
    out = pd.DataFrame(rows) if rows else no_rows()
    return Outcome(out, len(anchors))


def at03_coverage(view: LedgerView, rule: Rule) -> Outcome:
    t = view.t
    events = t["audit_events"]
    entries = t["journal_entries"]
    committed = set(events.loc[events["action_name"] == "journal.commit", "resource_id"])
    parts = []
    orphan_entries = entries[~entries["entry_id"].isin(committed)]
    parts.append(
        pd.DataFrame(
            {
                "entity_id": orphan_entries["entry_id"],
                "entity_type": "journal_entry",
                "entry_id": orphan_entries["entry_id"],
                "document_ref": orphan_entries["document_id"],
                "expected": "a journal.commit audit event",
                "observed": "no journal.commit event",
                "amount_paisa": orphan_entries["debit_total"],
                "evidence": evidence_from(orphan_entries, ["voucher_seq", "document_kind", "created_by"]),
            }
        )
    )
    commits = events[events["action_name"] == "journal.commit"]
    orphan_events = commits[~commits["resource_id"].isin(set(entries["entry_id"]))]
    parts.append(
        pd.DataFrame(
            {
                "entity_id": "seq " + orphan_events["tenant_sequence"].astype("str"),
                "entity_type": "audit_event",
                "entry_id": "",
                "expected": "journal.commit for an existing entry",
                "observed": "commit of unknown entry " + orphan_events["resource_id"],
                "evidence": evidence_from(orphan_events, ["tenant_sequence", "resource_id"]),
            }
        )
    )
    for kind, action in POSTING_EVENT.items():
        docs = entries[entries["document_kind"] == kind]
        posted = set(events.loc[events["action_name"] == action, "resource_id"])
        missing_event = docs[~docs["document_id"].isin(posted)]
        parts.append(
            pd.DataFrame(
                {
                    "entity_id": missing_event["entry_id"],
                    "entity_type": "journal_entry",
                    "entry_id": missing_event["entry_id"],
                    "document_ref": missing_event["document_id"],
                    "expected": f"document posted by {action}",
                    "observed": "no posting event for the document",
                    "amount_paisa": missing_event["debit_total"],
                    "evidence": evidence_from(missing_event, ["document_kind", "document_id"]),
                }
            )
        )
        table, key = DOCUMENT_TABLE[kind]
        missing_doc = docs[~docs["document_id"].isin(set(t[table][key]))]
        parts.append(
            pd.DataFrame(
                {
                    "entity_id": missing_doc["entry_id"],
                    "entity_type": "journal_entry",
                    "entry_id": missing_doc["entry_id"],
                    "document_ref": missing_doc["document_id"],
                    "expected": f"the entry's document in {table}",
                    "observed": "document missing",
                    "amount_paisa": missing_doc["debit_total"],
                    "evidence": evidence_from(missing_doc, ["document_kind", "document_id"]),
                }
            )
        )
    out = (
        pd.concat([p for p in parts if not p.empty], ignore_index=True)
        if any(not p.empty for p in parts)
        else no_rows()
    )
    return Outcome(out, len(entries) + len(commits))
