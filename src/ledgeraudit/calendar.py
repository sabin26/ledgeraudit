"""Bikram Sambat (BS) periods from the official calendar export (calendar.csv).

Nepal's fiscal year runs from Shrawan (BS month 4) to Asar (BS month 3). VAT tax periods are BS months
(VAT Act s.2(q1), s.18), so period logic always goes through this calendar, never through AD months.
"""

from __future__ import annotations

import pandas as pd

NPT_OFFSET = pd.Timedelta(hours=5, minutes=45)
FY_FIRST_BS_MONTH = 4


def fy_month_index(bs_month: pd.Series | int) -> pd.Series | int:
    """Shrawan (4) = 1 ... Asar (3) = 12."""
    return (bs_month - FY_FIRST_BS_MONTH) % 12 + 1


def bs_period_label(bs_year: pd.Series, bs_month: pd.Series) -> pd.Series:
    return bs_year.astype("str") + "-" + bs_month.astype("str").str.zfill(2)


def month_table(calendar: pd.DataFrame) -> pd.DataFrame:
    """One row per BS month of the fiscal year with its AD start and end dates."""
    months = (
        calendar.groupby(["bs_year", "bs_month"], as_index=False)
        .agg(start=("ad_date", "min"), end=("ad_date", "max"), days=("ad_date", "size"))
        .sort_values("start", kind="stable")
        .reset_index(drop=True)
    )
    months["bs_period"] = bs_period_label(months["bs_year"], months["bs_month"])
    months["fy_month"] = fy_month_index(months["bs_month"])
    return months


def annotate(frame: pd.DataFrame, date_col: str, calendar: pd.DataFrame, prefix: str = "") -> pd.DataFrame:
    """Add BS year, month, period label, FY month index and days to the BS month end for a date column."""
    months = month_table(calendar)
    lookup = calendar[["ad_date", "bs_year", "bs_month", "bs_day"]].rename(columns={"ad_date": date_col})
    out = frame.drop(columns=[c for c in ("bs_year", "bs_month", "bs_day") if prefix == "" and c in frame])
    out = out.merge(lookup, on=date_col, how="left", validate="many_to_one")
    out = out.merge(
        months[["bs_year", "bs_month", "bs_period", "fy_month", "end"]],
        on=["bs_year", "bs_month"],
        how="left",
    )
    out["days_to_month_end"] = (out["end"] - out[date_col]).dt.days
    out = out.rename(columns={"end": "bs_month_end"})
    if prefix:
        renamed = [
            "bs_year",
            "bs_month",
            "bs_day",
            "bs_period",
            "fy_month",
            "bs_month_end",
            "days_to_month_end",
        ]
        out = out.rename(columns={c: prefix + c for c in renamed})
    return out


def npt_date(timestamps: pd.Series) -> pd.Series:
    """Calendar date in Nepal time (UTC+05:45) of UTC timestamps, as naive midnight datetimes."""
    return (timestamps.dt.tz_convert(None) + NPT_OFFSET).dt.normalize()
