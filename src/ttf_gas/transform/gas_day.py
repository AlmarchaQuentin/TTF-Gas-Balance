"""DST-safe European gas-day (06:00 -> 06:00 local CET/CEST) timestamp utilities.

Fix #2: Naive subtraction of 6 hours on a UTC or tz-aware index mishandles DST transitions.
The correct European gas-day rule converts timestamps to local wall-clock time
(``Europe/Amsterdam``), drops the timezone offset, subtracts 6 hours, and takes the calendar
date. This guarantees:
- Spring DST transition gas day (e.g. 2025-03-29 06:00 CET -> 2025-03-30 06:00 CEST): 23 hours.
- Fall DST transition gas day (e.g. 2025-10-25 06:00 CEST -> 2025-10-26 06:00 CET): 25 hours.
"""

from __future__ import annotations

import pandas as pd


def to_gas_day(hourly_index: pd.DatetimeIndex, tz: str = "Europe/Amsterdam") -> pd.Index:
    """Map an hourly (or sub-hourly) DatetimeIndex to European gas-day start dates.

    Parameters
    ----------
    hourly_index:
        DatetimeIndex of timestamps (tz-aware in UTC or any zone, or already local naive).
    tz:
        IANA timezone name for the gas-day boundary (default ``Europe/Amsterdam``).

    Returns
    -------
    pd.Index
        Index of ``datetime.date`` objects labelling each timestamp's gas day
        (06:00 local -> 06:00 local next day).
    """
    idx = pd.DatetimeIndex(hourly_index)
    local_naive = idx.tz_convert(tz).tz_localize(None) if idx.tz is not None else idx
    gas_days = (local_naive - pd.Timedelta(hours=6)).date
    return pd.Index(gas_days, name="gas_day")


def aggregate_hourly_to_gas_day(
    series: pd.Series,
    tz: str = "Europe/Amsterdam",
    agg: str = "sum",
    min_hours: int = 23,
) -> pd.Series:
    """Aggregate an hourly time series onto European gas days (06:00 -> 06:00 local).

    Incomplete boundary gas days with fewer than ``min_hours`` observations are dropped
    (default ``min_hours=23`` preserves the 23-hour spring DST gas day and the 25-hour
    fall DST gas day while dropping truncated start/end fragments).
    """
    if not isinstance(series.index, pd.DatetimeIndex):
        raise TypeError("series.index must be a pandas.DatetimeIndex")

    if series.empty:
        return pd.Series(dtype="float64", index=pd.DatetimeIndex([], name="Date"), name=series.name)

    gas_day_labels = to_gas_day(series.index, tz=tz)
    grouped = series.groupby(gas_day_labels).agg([agg, "count"])
    grouped.index = pd.to_datetime(grouped.index)
    grouped.index.name = "Date"

    complete = grouped.loc[grouped["count"] >= min_hours, agg]
    complete.name = series.name
    return complete
