import datetime as dt

import pandas as pd
import pytest

from ledgeraudit import calendar, clean, split
from ledgeraudit.config import load_config
from tests.fixtures.builder import standard_ledger


def test_burst_rows_are_tagged_and_dropped() -> None:
    tables = standard_ledger(seed=1, burst=True)
    tagged = clean.tag_burst(tables)
    burst = tagged["journal_entries"]["harness_burst_day"]
    assert burst.any()
    lines_flag = tagged["journal_lines"].merge(
        tagged["journal_entries"][["entry_id", "harness_burst_day"]], on="entry_id", suffixes=("", "_entry")
    )
    assert (lines_flag["harness_burst_day"] == lines_flag["harness_burst_day_entry"]).all()
    cleaned = clean.clean_tables(tagged)
    assert len(cleaned["journal_entries"]) == int((~burst).sum())
    assert len(cleaned["audit_events"]) == len(tables["audit_events"])  # never dropped
    log = clean.cleaning_log(tagged).set_index("table")
    assert log.loc["journal_entries", "rows_removed"] == int(burst.sum())
    assert log.loc["audit_events", "rows_removed"] == 0


def test_unexpected_clean_counts_fail_loudly() -> None:
    tagged = clean.tag_burst(standard_ledger(seed=1, burst=True))
    with pytest.raises(clean.CleaningCountError):
        clean.clean_tables(tagged, {"entries": 1, "lines": 1, "invoices": 1, "days": 1})


def test_split_assignment_by_bs_month() -> None:
    cfg = load_config()
    months = pd.Series([4, 10, 11, 12, 1, 3])
    assert split.assign_split(months, cfg).tolist() == [
        "train",
        "train",
        "validation",
        "validation",
        "test",
        "test",
    ]
    entries = pd.DataFrame(
        {
            "entry_id": ["a"],
            "business_date_ad": [pd.Timestamp("2026-07-17")],
            "bs_year": [2083],
            "bs_month": [4],
        }
    )
    with pytest.raises(split.SplitCountError):
        split.entry_splits(entries, cfg)
    assert split.entry_splits(entries, cfg, check=False)["split"].tolist() == ["train"]


def test_expanding_folds() -> None:
    folds = split.expanding_folds([1, 2, 3, 4, 5, 6, 7], 3)
    assert [f.valid_fy_month for f in folds] == [4, 5, 6, 7]
    assert folds[0].train_fy_months == (1, 2, 3)
    assert folds[-1].train_fy_months == (1, 2, 3, 4, 5, 6)
    with pytest.raises(ValueError):
        split.expanding_folds([1, 2, 3, 4], 3)


def test_calendar_annotation_and_fy_month() -> None:
    tables = standard_ledger(seed=0)
    cal = tables["calendar"]
    months = calendar.month_table(cal)
    assert len(months) == 12
    assert months.iloc[0]["bs_period"] == "2083-04" and months.iloc[0]["fy_month"] == 1
    frame = pd.DataFrame({"d": pd.to_datetime(["2026-07-17", "2026-08-16", "2027-04-14"])})
    out = calendar.annotate(frame, "d", cal)
    assert out["bs_period"].tolist() == ["2083-04", "2083-04", "2084-01"]
    assert out["days_to_month_end"].tolist() == [30, 0, 30]
    assert calendar.fy_month_index(3) == 12
    stamp = pd.Series(pd.to_datetime(["2026-07-17T20:00:00Z"]))
    assert calendar.npt_date(stamp).iloc[0] == pd.Timestamp(dt.date(2026, 7, 18))
