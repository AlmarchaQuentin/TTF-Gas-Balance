"""DST gas-day boundary regression tests (Fix #2).

Verifies that `to_gas_day` assigns hourly timestamps using wall-clock Europe/Amsterdam
gas days (06:00 -> 06:00 local time), producing 23 hours on Spring DST and 25 hours on
Fall DST, and proves why the legacy tz-aware UTC shift failed on both transitions.
"""

from __future__ import annotations

import datetime as dt

import pandas as pd

from ttf_gas.transform.gas_day import aggregate_hourly_to_gas_day, to_gas_day


def _as_date_index(gas_days: pd.Index) -> pd.Index:
    return pd.Index([pd.Timestamp(d).date() for d in gas_days])


def test_spring_dst_2025_gas_day_has_23_hours() -> None:
    """Spring forward (2025-03-30 02:00->03:00): gas day 2025-03-29 must have 23 hours."""
    hourly = pd.date_range(
        "2025-03-29 06:00",
        "2025-03-31 05:00",
        freq="h",
        tz="Europe/Amsterdam",
    )
    gas_days = _as_date_index(to_gas_day(hourly, tz="Europe/Amsterdam"))
    counts = pd.Series(1, index=hourly).groupby(gas_days).sum().to_dict()

    assert counts[dt.date(2025, 3, 29)] == 23
    assert counts[dt.date(2025, 3, 30)] == 24

    # Explicit boundary check: 05:00 CEST belongs to 2025-03-29, 06:00 CEST starts 2025-03-30
    ts_05 = pd.Timestamp("2025-03-30 05:00", tz="Europe/Amsterdam")
    ts_06 = pd.Timestamp("2025-03-30 06:00", tz="Europe/Amsterdam")
    boundary_days = _as_date_index(to_gas_day(pd.DatetimeIndex([ts_05, ts_06])))
    assert boundary_days[0] == dt.date(2025, 3, 29)
    assert boundary_days[1] == dt.date(2025, 3, 30)

    # Also verify 05:00 CET on normal day belongs to prior gas day
    ts_prev_05 = pd.Timestamp("2025-03-29 05:00", tz="Europe/Amsterdam")
    assert _as_date_index(to_gas_day(pd.DatetimeIndex([ts_prev_05])))[0] == dt.date(2025, 3, 28)


def test_fall_dst_2025_gas_day_has_25_hours() -> None:
    """Fall back (2025-10-26 02:00 repeated): gas day 2025-10-25 must have 25 hours."""
    hourly = pd.date_range(
        "2025-10-25 06:00",
        "2025-10-27 05:00",
        freq="h",
        tz="Europe/Amsterdam",
    )
    gas_days = _as_date_index(to_gas_day(hourly, tz="Europe/Amsterdam"))
    counts = pd.Series(1, index=hourly).groupby(gas_days).sum().to_dict()

    assert counts[dt.date(2025, 10, 25)] == 25
    assert counts[dt.date(2025, 10, 26)] == 24

    # Both 02:00 CEST (+02:00) and 02:00 CET (+01:00) belong to gas day 2025-10-25
    ts_02_cest = pd.Timestamp("2025-10-26 02:00:00+02:00").tz_convert("Europe/Amsterdam")
    ts_02_cet = pd.Timestamp("2025-10-26 02:00:00+01:00").tz_convert("Europe/Amsterdam")
    ts_05_cet = pd.Timestamp("2025-10-26 05:00:00+01:00").tz_convert("Europe/Amsterdam")
    ts_06_cet = pd.Timestamp("2025-10-26 06:00:00+01:00").tz_convert("Europe/Amsterdam")

    ambig_days = _as_date_index(
        to_gas_day(pd.DatetimeIndex([ts_02_cest, ts_02_cet, ts_05_cet, ts_06_cet]))
    )
    assert list(ambig_days) == [
        dt.date(2025, 10, 25),
        dt.date(2025, 10, 25),
        dt.date(2025, 10, 25),
        dt.date(2025, 10, 26),
    ]


def test_legacy_tz_aware_shift_bug_vs_fixed_to_gas_day() -> None:
    """Prove why the legacy `(idx - 6h).date` shifted 06:00/05:00 across DST boundaries."""
    # Spring DST: legacy shifted 06:00 CEST (04:00 UTC) back 6 elapsed hours -> Mar 29 23:00 CET!
    spring_idx = pd.date_range(
        "2025-03-29 06:00",
        "2025-03-31 05:00",
        freq="h",
        tz="Europe/Amsterdam",
    )
    legacy_spring = pd.Series(1, index=spring_idx).groupby(
        (spring_idx - pd.Timedelta(hours=6)).date
    ).sum()
    assert legacy_spring[dt.date(2025, 3, 29)] == 24  # WRONG (stole 06:00 CEST from Mar 30)
    assert legacy_spring[dt.date(2025, 3, 30)] == 23  # WRONG

    fixed_spring = pd.Series(1, index=spring_idx).groupby(
        _as_date_index(to_gas_day(spring_idx))
    ).sum()
    assert fixed_spring[dt.date(2025, 3, 29)] == 23  # RIGHT
    assert fixed_spring[dt.date(2025, 3, 30)] == 24  # RIGHT

    # Fall DST: legacy shifted 05:00 CET (04:00 UTC) back 6 elapsed hours -> Oct 26 00:00 CEST!
    fall_idx = pd.date_range(
        "2025-10-25 06:00",
        "2025-10-27 05:00",
        freq="h",
        tz="Europe/Amsterdam",
    )
    legacy_fall = pd.Series(1, index=fall_idx).groupby(
        (fall_idx - pd.Timedelta(hours=6)).date
    ).sum()
    assert legacy_fall[dt.date(2025, 10, 25)] == 24  # WRONG (dropped 05:00 CET into Oct 26)
    assert legacy_fall[dt.date(2025, 10, 26)] == 25  # WRONG

    fixed_fall = pd.Series(1, index=fall_idx).groupby(
        _as_date_index(to_gas_day(fall_idx))
    ).sum()
    assert fixed_fall[dt.date(2025, 10, 25)] == 25  # RIGHT
    assert fixed_fall[dt.date(2025, 10, 26)] == 24  # RIGHT


def test_to_gas_day_accepts_utc_index_and_aggregates_hourly() -> None:
    """UTC-indexed hourly series converted to Europe/Amsterdam aggregates cleanly to gas days."""
    utc_idx = pd.date_range("2025-03-29 05:00", "2025-03-31 03:00", freq="h", tz="UTC")
    series = pd.Series(10.0, index=utc_idx, name="power_mwh")

    daily = aggregate_hourly_to_gas_day(series, tz="Europe/Amsterdam", agg="sum")
    daily_by_date = {pd.Timestamp(k).date(): float(v) for k, v in daily.items()}

    assert daily_by_date[dt.date(2025, 3, 29)] == 230.0  # 23 hours * 10 MWh
    assert daily_by_date[dt.date(2025, 3, 30)] == 240.0  # 24 hours * 10 MWh
