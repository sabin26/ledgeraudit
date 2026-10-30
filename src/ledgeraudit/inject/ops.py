"""Consistent edits to a world: re-posting documents, inserting entries and numbers, cloning audit events.

A `World` is the complete recorded ledger (all tables) plus the audit edits waiting to be sealed. Every
injector edits a copy and leaves every related table consistent, so that the only signal is the violation
itself. `seal` inserts pending audit events, re-hashes the chain from the earliest edit (an insider with
database access) and refreshes the trial-balance rollup from the journal.
"""

from __future__ import annotations

import datetime as dt
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

from ledgeraudit.calendar import NPT_OFFSET
from ledgeraudit.inject.rechain import insert_events, rechain_from

COMMIT = "journal.commit"
SERIES_RE = r"^(.*?)(\d+)$"


@dataclass
class Pending:
    """Audit edits made by injectors, applied when the world is sealed."""

    new_events: list[pd.DataFrame] = field(default_factory=list)
    dirty_event_ids: set[str] = field(default_factory=set)
    new_entries: dict[str, str] = field(default_factory=dict)  # entry_id -> split


class World(dict[str, pd.DataFrame]):
    def __init__(
        self, tables: dict[str, pd.DataFrame], pending: Pending | None = None, slots: MatchedSlots | None = None
    ) -> None:
        super().__init__(tables)
        self.pending = pending or Pending()
        # None: the pre-registered slot rule (D-29). Set only by the exploratory slot check (D-75).
        self.slots = slots

    def copy(self) -> World:
        return World(
            dict(self),
            Pending(
                list(self.pending.new_events),
                set(self.pending.dirty_event_ids),
                dict(self.pending.new_entries),
            ),
            self.slots,
        )


# ------------------------------------------------------------------------------------------------ identifiers


def uuid_near(rng: np.random.Generator, near: str) -> str:
    """A version-7 UUID whose millisecond prefix sits just after a neighbouring real identifier."""
    hex_ = near.replace("-", "")
    ms = int(hex_[:12], 16) + int(rng.integers(0, 40))
    rand_a = int(rng.integers(0, 1 << 12))
    rand_b = int(rng.integers(0, 1 << 62, dtype=np.int64))
    value = (ms << 80) | (0x7 << 76) | (rand_a << 64) | (0b10 << 62) | rand_b
    text = f"{value:032x}"
    return f"{text[:8]}-{text[8:12]}-{text[12:16]}-{text[16:20]}-{text[20:]}"


def uuid_at(rng: np.random.Generator, ms: int) -> str:
    rand_a = int(rng.integers(0, 1 << 12))
    rand_b = int(rng.integers(0, 1 << 62, dtype=np.int64))
    value = (int(ms) << 80) | (0x7 << 76) | (rand_a << 64) | (0b10 << 62) | rand_b
    text = f"{value:032x}"
    return f"{text[:8]}-{text[8:12]}-{text[12:16]}-{text[16:20]}-{text[20:]}"


def uuid_ms(value: str) -> int:
    return int(value.replace("-", "")[:12], 16)


def slot_after(
    world: World,
    rng: np.random.Generator,
    template_entry: str,
    kind: str | None = None,
    reuse: pd.Timestamp | None = None,
) -> tuple[pd.Timestamp, str]:
    """An entry time and entry id between a template voucher and the next one, interpolating both the
    timestamp and the UUID's millisecond prefix, so that a new entry looks like its neighbours. Under the
    exploratory matched rule (`world.slots`, D-75) the same draws are taken from `rng` and then replaced by the
    matched placement of a `kind` entry; `reuse` keeps the placement already returned for that moment."""
    moment, entry_id = _split_slot(world, rng, template_entry)
    if world.slots is None:
        return moment, entry_id
    return world.slots.place(world, template_entry, kind, reuse, (moment, entry_id))


def _split_slot(world: World, rng: np.random.Generator, template_entry: str) -> tuple[pd.Timestamp, str]:
    """The pre-registered rule (D-29): a point at 20-80 % of the gap after the template voucher."""
    je = world["journal_entries"]
    template = je.loc[je["entry_id"] == template_entry].iloc[0]
    later = je[je["voucher_seq"] > template["voucher_seq"]]
    start, start_ms = pd.Timestamp(template["entered_at_utc"]), uuid_ms(str(template["entry_id"]))
    if len(later):
        nxt = later.loc[later["voucher_seq"].idxmin()]
        end, end_ms = pd.Timestamp(nxt["entered_at_utc"]), uuid_ms(str(nxt["entry_id"]))
        if end > start and end_ms > start_ms:
            frac = float(rng.uniform(0.2, 0.8))
            micros = int((end - start) / pd.Timedelta(microseconds=1) * frac)
            ms = start_ms + max(1, int((end_ms - start_ms) * frac))
            return start + pd.Timedelta(microseconds=max(micros, 1)), uuid_at(rng, ms)
    gap = float(rng.uniform(0.05, 0.25))
    return start + pd.Timedelta(microseconds=int(gap * 1_000_000)), uuid_at(rng, start_ms + int(gap * 1000))


@dataclass
class MatchedSlots:
    """Exploratory slot rule (D-75). A new entry takes the gaps to its previous and next voucher of a recorded entry
    of its document kind, drawn from the months before the split, and goes into the recorded gap of its business
    day closest in length to their sum, anchored on the side of the shorter one. It stays on its business day
    (Nepal time). Draws come from its own generator, so the injectors' own draws are those of the pre-registered
    rule."""

    rng: np.random.Generator
    # document kind -> rows of (previous gap s, next gap s, previous gap ms, next gap ms)
    gaps: dict[str, np.ndarray]
    last: tuple[pd.Timestamp, str, str] | None = None  # moment, entry id, entry it follows

    @classmethod
    def from_ledger(cls, je: pd.DataFrame, before: pd.Timestamp, rng: np.random.Generator) -> MatchedSlots:
        ordered = je.sort_values("voucher_seq", kind="stable").reset_index(drop=True)
        t = ordered["entered_at_utc"]
        ms = pd.Series([float(uuid_ms(str(e))) for e in ordered["entry_id"]])
        gaps = pd.DataFrame(
            {
                "prev_s": t.diff().dt.total_seconds(),
                "next_s": -t.diff(-1).dt.total_seconds(),
                "prev_ms": ms.diff(),
                "next_ms": -ms.diff(-1),
            }
        )
        keep = (ordered["business_date_ad"] < before) & ~ordered["harness_burst_day"] & (gaps > 0).all(axis=1)
        return cls(rng, {k: g.to_numpy() for k, g in gaps[keep].groupby(ordered.loc[keep, "document_kind"])})

    def place(
        self,
        world: World,
        template_entry: str,
        kind: str | None,
        reuse: pd.Timestamp | None,
        fallback: tuple[pd.Timestamp, str],
    ) -> tuple[pd.Timestamp, str]:
        if reuse is not None and self.last is not None and self.last[0] == reuse:
            return self.last[0], self.last[1]
        je = world["journal_entries"].sort_values("voucher_seq", kind="stable").reset_index(drop=True)
        template = je.loc[je["entry_id"] == template_entry].iloc[0]
        day = pd.Timestamp(template["business_date_ad"]).normalize()
        pool = self.gaps.get(kind or str(template["document_kind"]))
        on_day = np.flatnonzero((je["business_date_ad"] == day).to_numpy())
        self.last = (fallback[0], fallback[1], template_entry)
        if pool is None or not len(on_day):
            return self._on_day(je, template, day, fallback)
        # Candidate gaps: between consecutive vouchers, from the one before the day's first to its last.
        a = np.arange(max(on_day[0] - 1, 0), min(on_day[-1], len(je) - 2) + 1)
        t = je["entered_at_utc"]
        t_a, t_b = t.iloc[a].reset_index(drop=True), t.iloc[a + 1].reset_index(drop=True)
        ids = je["entry_id"].astype("str").to_numpy()
        ms_a = np.array([uuid_ms(i) for i in ids[a]], dtype="float64")
        ms_b = np.array([uuid_ms(i) for i in ids[a + 1]], dtype="float64")
        span = (t_b - t_a).dt.total_seconds().to_numpy()
        for _ in range(20):
            d1, d2, m1, m2 = pool[int(self.rng.integers(0, len(pool)))]
            if d1 <= d2:
                moment, ms = t_a + pd.to_timedelta(d1, unit="s"), ms_a + m1
            else:
                moment, ms = t_b - pd.to_timedelta(d2, unit="s"), ms_b - m2
            valid = (
                (moment > t_a).to_numpy()
                & (moment < t_b).to_numpy()
                & (ms > ms_a)
                & (ms < ms_b)
                & ((moment.dt.tz_convert(None) + NPT_OFFSET).dt.normalize() == day).to_numpy()
            )
            if valid.any():
                cost = np.where(valid, np.abs(np.log(np.maximum(span, 1e-9)) - np.log(d1 + d2)), np.inf)
                best = int(np.argmin(cost))
                chosen = moment.iloc[best].floor("us")
                self.last = (chosen, uuid_at(self.rng, int(ms[best])), str(ids[a[best]]))
                return self.last[0], self.last[1]
        return self._on_day(je, template, day, fallback)

    def _on_day(
        self, je: pd.DataFrame, template: pd.Series, day: pd.Timestamp, fallback: tuple[pd.Timestamp, str]
    ) -> tuple[pd.Timestamp, str]:
        """No recorded gap fits: the pre-registered placement, or, when that falls past midnight (Nepal time),
        halfway between the template voucher and the earlier of the next voucher and the end of the day."""
        if (fallback[0].tz_convert(None) + NPT_OFFSET).normalize() == day:
            return fallback
        start = pd.Timestamp(template["entered_at_utc"])
        later = je[je["voucher_seq"] > template["voucher_seq"]]
        day_end = (day + pd.Timedelta(days=1) - NPT_OFFSET - pd.Timedelta(milliseconds=1)).tz_localize("UTC")
        end = min(pd.Timestamp(later["entered_at_utc"].iloc[0]), day_end) if len(later) else day_end
        moment = (start + (end - start) / 2).floor("us")
        ms = uuid_ms(str(template["entry_id"])) + max(1, int((moment - start).total_seconds() * 1000))
        self.last = (moment, uuid_at(self.rng, ms), str(template["entry_id"]))
        return self.last[0], self.last[1]


def hex_digest(rng: np.random.Generator) -> str:
    return "".join(f"{int(b):02x}" for b in rng.integers(0, 256, 32))


def after(moment: pd.Timestamp, rng: np.random.Generator, low: float = 0.05, high: float = 4.0) -> pd.Timestamp:
    """A later instant with microsecond precision, like the system's timestamps."""
    micros = int(rng.uniform(low, high) * 1_000_000)
    return moment + pd.Timedelta(microseconds=micros)


def utc_text(moment: pd.Timestamp) -> str:
    return moment.tz_convert("UTC").strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def npt_text(moment: pd.Timestamp) -> str:
    return (moment.tz_convert(None) + NPT_OFFSET).strftime("%Y-%m-%dT%H:%M:%S.%f") + "+05:45"


def num(value: Any) -> int:
    """An integer from a pandas scalar."""
    return int(value)


# ------------------------------------------------------------------------------------------------ frames


def set_where(frame: pd.DataFrame, mask: Any, **values: Any) -> pd.DataFrame:
    out = frame.copy()
    for column, value in values.items():
        out.loc[mask, column] = value
    return out


def append_rows(frame: pd.DataFrame, rows: list[dict[str, object]]) -> pd.DataFrame:
    """Append rows keeping the frame's columns and dtypes (missing text columns become empty)."""
    if not rows:
        return frame
    new = pd.DataFrame(rows)
    for column in frame.columns:
        if column in new:
            continue
        dtype = frame[column].dtype
        if pd.api.types.is_bool_dtype(dtype):
            new[column] = False
        elif pd.api.types.is_string_dtype(dtype):
            new[column] = ""
        elif pd.api.types.is_datetime64_any_dtype(dtype):
            new[column] = pd.NaT
        elif str(dtype) == "int64":
            new[column] = 0
        else:
            new[column] = pd.NA
    new = new[list(frame.columns)].astype(frame.dtypes.to_dict())
    return pd.concat([frame, new], ignore_index=True)


# ------------------------------------------------------------------------------------------------ journal


def entry_row(world: World, entry_id: str) -> pd.Series:
    je = world["journal_entries"]
    return je.loc[je["entry_id"] == entry_id].iloc[0]


def rewrite_entry(world: World, entry_id: str, lines: list[tuple[str, int, int, str]]) -> None:
    """Replace an entry's lines (line_no 1..n) and refresh its header totals and line count."""
    jl = world["journal_lines"]
    keep = jl[jl["entry_id"] != entry_id]
    rows = [
        {
            "entry_id": entry_id,
            "line_no": i,
            "account_code": a,
            "currency": "NPR",
            "debit": int(d),
            "credit": int(c),
            "description": text,
        }
        for i, (a, d, c, text) in enumerate(lines, start=1)
    ]
    world["journal_lines"] = append_rows(keep, rows)
    debit, credit = sum(int(x[1]) for x in lines), sum(int(x[2]) for x in lines)
    world["journal_entries"] = set_where(
        world["journal_entries"],
        world["journal_entries"]["entry_id"] == entry_id,
        debit_total=debit,
        credit_total=credit,
        line_count=len(lines),
    )


def entry_lines(world: World, entry_id: str) -> list[tuple[str, int, int, str]]:
    jl = world["journal_lines"]
    sel = jl[jl["entry_id"] == entry_id].sort_values("line_no")
    return [
        (str(a), int(d), int(c), str(t))
        for a, d, c, t in zip(sel["account_code"], sel["debit"], sel["credit"], sel["description"], strict=True)
    ]


def mark_commit_dirty(world: World, rng: np.random.Generator, entry_ids: list[str]) -> None:
    """A changed posting gets a new resolved-posting digest on its journal.commit event."""
    events = world["audit_events"]
    mask = (events["action_name"] == COMMIT) & events["resource_id"].isin(entry_ids)
    if not mask.any():
        return
    prefix = "ird-platform/resolved-posting/v2:sha256:"
    events = events.copy()
    events.loc[mask, "after_ref"] = [prefix + hex_digest(rng) for _ in range(int(mask.sum()))]
    world["audit_events"] = events
    world.pending.dirty_event_ids.update(events.loc[mask, "event_id"].tolist())


# ------------------------------------------------------------------------------------------------ invoices


def invoice(world: World, number: str) -> pd.Series:
    inv = world["sales_invoices"]
    return inv.loc[inv["invoice_number"] == number].iloc[0]


def settlement_line(world: World, entry_id: str) -> tuple[str, str]:
    """The account and description of an invoice entry's first (settlement) line."""
    first = entry_lines(world, entry_id)[0]
    return first[0], first[3]


def recompute_invoice(
    world: World,
    number: str,
    *,
    lines: list[int] | None = None,
    keep_vat: bool = False,
    settlement: tuple[str, str] | None = None,
) -> None:
    """Recompute changed lines, the header, the posting, counter-sale payment and the receivable.

    `lines` are the line numbers whose quantity, price or discount changed; with `keep_vat` the VAT already
    on those lines is kept (to inject a wrong rate) instead of being recomputed at 13 %.
    """
    head = invoice(world, number)
    il = world["sales_invoice_lines"]
    mask = il["invoice_number"] == number
    if lines:
        sel = mask & il["line_no"].isin(lines)
        part = il.loc[sel].copy()
        part["gross"] = np.round(part["quantity"] * part["unit_price"]).astype("int64")
        part["taxable"] = part["gross"] - part["discount"]
        part["total"] = part["taxable"] + part["vat"]
        il = il.copy()
        il.loc[sel, ["gross", "taxable", "total"]] = part[["gross", "taxable", "total"]].astype("int64")
        if not keep_vat:
            taxed = mask & (il["tax_category_code"] == "VAT13")
            il.loc[taxed, "vat"] = allocate_vat(il.loc[taxed, "taxable"].to_numpy(dtype="int64"))
            il.loc[mask & (il["tax_category_code"] != "VAT13"), "vat"] = 0
        il.loc[mask, "total"] = il.loc[mask, "taxable"] + il.loc[mask, "vat"]
        world["sales_invoice_lines"] = il
    rows = world["sales_invoice_lines"][world["sales_invoice_lines"]["invoice_number"] == number]
    taxable = int(rows.loc[rows["tax_category_code"] == "VAT13", "taxable"].sum())
    exempt = int(rows.loc[rows["tax_category_code"] != "VAT13", "taxable"].sum())
    vat, total, discount = int(rows["vat"].sum()), int(rows["total"].sum()), int(rows["discount"].sum())
    world["sales_invoices"] = set_where(
        world["sales_invoices"],
        world["sales_invoices"]["invoice_number"] == number,
        taxable_sales_vat=taxable,
        tax_exempted_sales=exempt,
        vat=vat,
        total_amount=total,
        total_sales=total,
        discount=discount,
    )
    repost_invoice(world, number, settlement=settlement)
    if head["payment_method"] != "CREDIT":
        alloc = world["payment_allocations"]
        a_mask = alloc["invoice_number"] == number
        pay_ids = alloc.loc[a_mask, "payment_entry_id"].tolist()
        world["payment_allocations"] = set_where(alloc, a_mask, amount=total)
        world["payments"] = set_where(
            world["payments"], world["payments"]["payment_entry_id"].isin(pay_ids), amount=total
        )
    refresh_receivables(world, [number])


def allocate_vat(taxables: np.ndarray, rate_bp: int = 1300) -> np.ndarray:
    """Line VAT that sums exactly to the invoice VAT (13 % of the total, rounded half up), each line within
    1 paisa of its own 13 % (largest-remainder allocation)."""
    if len(taxables) == 0:
        return taxables
    scaled = taxables * rate_bp
    floors, remainders = scaled // 10000, scaled % 10000
    header = (int(scaled.sum()) + 5000) // 10000
    extra = header - int(floors.sum())
    out = floors.copy()
    if extra > 0:
        out[np.argsort(-remainders, kind="stable")[:extra]] += 1
    return out


def repost_invoice(world: World, number: str, *, settlement: tuple[str, str] | None = None) -> None:
    head = invoice(world, number)
    entry_id = str(head["entry_id"])
    account, text = settlement or settlement_line(world, entry_id)
    mov = world["inventory_movements"]
    issues = mov[(mov["invoice_number"] == number) & (mov["movement_kind"] == "ISSUE")]
    cost = int(-issues["value_delta"].sum())
    lines = [
        (account, int(head["total_amount"]), 0, text),
        ("4000", 0, int(head["taxable_sales_vat"] + head["tax_exempted_sales"]), "sales revenue"),
    ]
    if int(head["vat"]) != 0:
        lines.append(("2100", 0, int(head["vat"]), "output VAT"))
    lines += [("1200", 0, cost, "inventory relief"), ("5000", cost, 0, "cost of sale")]
    rewrite_entry(world, entry_id, lines)
    inventory_line = len(lines) - 1
    world["inventory_movements"] = set_where(
        mov,
        (mov["invoice_number"] == number) & (mov["movement_kind"] == "ISSUE"),
        entry_line_no=inventory_line,
    )


def refresh_receivables(world: World, numbers: list[str]) -> None:
    """Receivable total, settled (payments + credit notes) and open state for the given invoices."""
    recv = world["receivable_balances"]
    inv = world["sales_invoices"].set_index("invoice_number")
    alloc = world["payment_allocations"]
    cn = world["credit_notes"]
    out = recv.copy()
    for number in numbers:
        mask = out["invoice_number"] == number
        if not mask.any():
            continue
        total = num(inv.loc[number, "total_amount"])
        settled = int(
            alloc.loc[alloc["invoice_number"] == number, "amount"].sum()
            + cn.loc[cn["source_invoice_number"] == number, "total_amount"].sum()
        )
        out.loc[mask, "total"] = total
        out.loc[mask, "settled"] = settled
        out.loc[mask, "open_state"] = total > settled
    world["receivable_balances"] = out


def stock_headroom(world: World, warehouse: str, item: str, since: pd.Timestamp) -> float:
    """How much more can be issued at `since` without any later stock position going negative."""
    mov = world["inventory_movements"]
    sel = mov[(mov["warehouse_code"] == warehouse) & (mov["item_code"] == item)].sort_values(
        ["created_at_utc", "movement_id"], kind="stable"
    )
    running = sel["quantity"].cumsum()
    later = running[sel["created_at_utc"] >= since]
    return float(later.min()) if len(later) else float(running.iloc[-1]) if len(running) else 0.0


# ------------------------------------------------------------------------------------------------ numbering


def split_number(number: str) -> tuple[str, int]:
    parts = pd.Series([number]).str.extract(SERIES_RE).iloc[0]
    return str(parts[0]), int(parts[1])


def series_numbers(values: pd.Series, prefix: str) -> pd.Series:
    """The number of each value that SERIES_RE splits into `prefix` and digits; NaN for every other value.

    For ASCII text without line breaks that is exactly `prefix` followed by one or more of 0-9, found with string
    kernels instead of a regex over every value; other text goes through SERIES_RE itself. SERIES_RE's lazy prefix
    never ends in a digit, so a prefix that does matches nothing."""
    if prefix and prefix[-1] in "0123456789":
        return pd.Series(np.nan, index=values.index)
    if values.str.isascii().all() and not values.str.contains("\n", regex=False).any():
        rest = values.str.slice(len(prefix))
        hit = (values.str.startswith(prefix) & rest.str.fullmatch("[0-9]+")).to_numpy(dtype=bool)
        numbers = np.full(len(values), np.nan)
        numbers[hit] = rest[hit].astype("int64").to_numpy()
        return pd.Series(numbers, index=values.index)
    parts = values.str.extract(SERIES_RE)
    return pd.to_numeric(parts[1], errors="coerce").where(parts[0] == prefix)


def shift_series(world: World, prefix: str, from_seq: int, delta: int, *, credit_notes: bool = False) -> None:
    """Renumber every document of a series from `from_seq` on by `delta`, in every referencing table."""
    if credit_notes:
        refs = {
            "credit_notes": ["credit_note_number"],
            "credit_note_lines": ["credit_note_number"],
            "inventory_movements": ["credit_note_number"],
        }
    else:
        refs = {
            "sales_invoices": ["invoice_number"],
            "sales_invoice_lines": ["invoice_number"],
            "payment_allocations": ["invoice_number"],
            "receivable_balances": ["invoice_number"],
            "credit_notes": ["source_invoice_number"],
            "inventory_movements": ["invoice_number"],
        }
    for table, columns in refs.items():
        frame = world[table]
        for column in columns:
            seq = series_numbers(frame[column], prefix)
            hit = seq >= from_seq
            if hit.any():
                frame = frame.copy()
                frame.loc[hit, column] = prefix + (seq[hit] + delta).astype("int64").astype("str")
        world[table] = frame


def next_free_in_series(world: World, prefix: str, after_date: pd.Timestamp, *, credit_notes: bool = False) -> int:
    """The sequence number for a document issued on `after_date`; shifts the series tail to make room."""
    table, number_col, date_col = (
        ("credit_notes", "credit_note_number", "legal_date_ad")
        if credit_notes
        else ("sales_invoices", "invoice_number", "legal_date_ad")
    )
    frame = world[table]
    seq = series_numbers(frame[number_col], prefix)
    before = seq[seq.notna() & (frame[date_col] <= after_date)]
    position = int(before.max()) + 1 if len(before) else 1
    shift_series(world, prefix, position, 1, credit_notes=credit_notes)
    return position


# ------------------------------------------------------------------------------------------------ entries


def insert_entry(
    world: World,
    rng: np.random.Generator,
    *,
    template_entry: str,
    business_date: pd.Timestamp,
    kind: str,
    document_id: str,
    rule: str,
    created_by: str,
    branch: str,
    lines: list[tuple[str, int, int, str]],
    split: str,
    entered_at: pd.Timestamp | None = None,
) -> str:
    """A new journal entry placed in posting order just after a template entry of the same day."""
    template = entry_row(world, template_entry)
    slot_time, entry_id = slot_after(world, rng, template_entry, kind, entered_at)
    moment = entered_at if entered_at is not None else slot_time
    je = world["journal_entries"]
    seq = int(template["voucher_seq"]) + 1
    if world.slots is not None and world.slots.last is not None:
        seq = int(entry_row(world, world.slots.last[2])["voucher_seq"]) + 1
    je = set_where(je, je["voucher_seq"] >= seq, voucher_seq=je.loc[je["voucher_seq"] >= seq, "voucher_seq"] + 1)
    cal = world["calendar"].set_index("ad_date")
    day = pd.Timestamp(business_date).normalize()
    row = {
        "entry_id": entry_id,
        "voucher_seq": seq,
        "business_date_ad": day,
        "bs_year": num(cal.loc[day, "bs_year"]),
        "bs_month": num(cal.loc[day, "bs_month"]),
        "bs_day": num(cal.loc[day, "bs_day"]),
        "fiscal_year": "2083/84",
        "system_fiscal_year_label": template["system_fiscal_year_label"],
        "entered_at_utc": moment,
        "entered_at_npt": npt_text(moment),
        "branch_code": branch,
        "document_kind": kind,
        "document_id": document_id,
        "posting_rule_code": rule,
        "reversal_of_entry_id": "",
        "created_by": created_by,
        "debit_total": 0,
        "credit_total": 0,
        "line_count": 0,
        "harness_burst_day": False,
    }
    world["journal_entries"] = append_rows(je, [row])
    rewrite_entry(world, entry_id, lines)
    world.pending.new_entries[entry_id] = split
    return entry_id


def branch_ids(world: World) -> dict[str, str]:
    """branch_code -> the audit branch_id, read from invoice-preparation events."""
    events = world["audit_events"]
    prep = events.loc[events["action_name"] == "billing.invoice.prepare", ["resource_id", "branch_id"]]
    inv = world["sales_invoices"][["invoice_id", "branch_code"]]
    joined = prep.merge(inv, left_on="resource_id", right_on="invoice_id").drop_duplicates("branch_code")
    return dict(zip(joined["branch_code"], joined["branch_id"], strict=True))


def new_events(
    world: World, rng: np.random.Generator, specs: list[tuple[str, str, str]], at: pd.Timestamp, branch: str
) -> list[str]:
    """Plausible events cloned from a template of each action.

    `specs` are (action, resource_id, after_prefix)."""
    events = world["audit_events"]
    ids = branch_ids(world)
    rows: list[dict[str, Any]] = []
    moment = at
    for action, resource, prefix in specs:
        # The first event of the action, located without filtering every column of the audit trail.
        template = events.iloc[int(np.flatnonzero((events["action_name"] == action).to_numpy())[0])]
        moment = after(moment, rng, 0.001, 0.3)
        row = {str(k): v for k, v in template.to_dict().items()}
        row.update(
            {
                "event_id": uuid_near(rng, str(template["event_id"]) if not rows else rows[-1]["event_id"]),
                "request_id": uuid_near(
                    rng, str(template["request_id"]) if template["request_id"] else str(template["event_id"])
                ),
                "command_id": uuid_near(
                    rng, str(template["command_id"]) if template["command_id"] else str(template["event_id"])
                ),
                "resource_id": resource,
                "entered_at": moment,
                "entered_at_utc": utc_text(moment),
                "after_ref": (prefix + hex_digest(rng)) if prefix else template["after_ref"],
                "branch_id": ids.get(branch, template["branch_id"]) if template["branch_id"] else "",
                "harness_burst_day": False,
                "prior_chain_hash": "",
                "event_hash": "",
            }
        )
        rows.append(row)
    frame = pd.DataFrame(rows)
    world.pending.new_events.append(frame)
    return [r["event_id"] for r in rows]


def delete_entry_events(world: World, entry_id: str) -> None:
    events = world["audit_events"]
    world["audit_events"] = events[~((events["action_name"] == COMMIT) & (events["resource_id"] == entry_id))]


# ------------------------------------------------------------------------------------------------ sealing


def trial_balance(world: World) -> pd.DataFrame:
    """The monthly rollup the system keeps, recomputed from the journal (AD month x account x branch)."""
    jl = world["journal_lines"].merge(
        world["journal_entries"][["entry_id", "business_date_ad", "branch_code"]], on="entry_id"
    )
    jl["month_start"] = jl["business_date_ad"].dt.to_period("M").dt.to_timestamp()
    tb = jl.groupby(["month_start", "account_code", "branch_code"], as_index=False).agg(
        debit=("debit", "sum"), credit=("credit", "sum"), line_count=("line_no", "size")
    )
    tb["month_start"] = tb["month_start"].astype(world["trial_balance_monthly"]["month_start"].dtype)
    return tb[list(world["trial_balance_monthly"].columns)]


def seal(world: World) -> World:
    """Insert pending events, re-hash from the earliest edit, and refresh the trial balance."""
    out = world.copy()
    events = out["audit_events"].reset_index(drop=True)
    start = len(events)
    if out.pending.new_events:
        new = pd.concat(out.pending.new_events, ignore_index=True)
        new = new[list(events.columns)].astype(events.dtypes.to_dict())
        events, first = insert_events(events, new)
        start = min(start, first)
    if out.pending.dirty_event_ids:
        dirty = np.flatnonzero(events["event_id"].isin(out.pending.dirty_event_ids).to_numpy())
        if len(dirty):
            start = min(start, int(dirty[0]))
    if start < len(events):
        events = rechain_from(events, start)
    out["audit_events"] = events
    out["trial_balance_monthly"] = trial_balance(out)
    out.pending = Pending(new_entries=dict(out.pending.new_entries))
    return out


def day_of(moment: pd.Timestamp) -> dt.date:
    return (moment.tz_convert(None) + NPT_OFFSET).date()
