"""TTF forward curve hygiene and fixed-delivery seasonal spread construction.

Fix #4 improvements:
- Flags frozen holiday rows (~20-23 UK/EU bank holidays) where ``M1..M24`` identically repeat
  ``t-1`` (``is_frozen_holiday``).
- Flags bad BCFV quarter-end prints (including ``2026-03-31``, ``2026-06-30``, ``2026-09-30``)
  where front quarter ``Q1`` deviates sharply from the MWh-weighted ``M1..M3`` strip, and
  repairs the corrupted quarter-end ``Q1`` (and seasonal strip if distorted) from ``M1..M24``.
- Constructs MWh-weighted (DST-adjusted calendar hours per delivery month) fixed-delivery
  seasonal contracts (``Win25``, ``Sum26``, ``Win26``, ``Sum27``, ``Win27``, ``Sum28``,
  ``Win28``) and fixed-delivery spreads (``Win26_Sum26``, ``Win27_Sum27``, ``Win28_Sum28``,
  plus continuous active ``Win_Sum_Fixed``) that eliminate the Oct-1/Apr-1 ``WIN1-SUM1`` roll
  jump.
"""

from __future__ import annotations

import calendar
from functools import lru_cache

import numpy as np
import pandas as pd

MONTH_COLS = [f"M{i}" for i in range(1, 25)]

FIXED_SEASONS: list[tuple[str, list[tuple[int, int]]]] = [
    ("Win25", [(2025, 10), (2025, 11), (2025, 12), (2026, 1), (2026, 2), (2026, 3)]),
    ("Sum26", [(2026, 4), (2026, 5), (2026, 6), (2026, 7), (2026, 8), (2026, 9)]),
    ("Win26", [(2026, 10), (2026, 11), (2026, 12), (2027, 1), (2027, 2), (2027, 3)]),
    ("Sum27", [(2027, 4), (2027, 5), (2027, 6), (2027, 7), (2027, 8), (2027, 9)]),
    ("Win27", [(2027, 10), (2027, 11), (2027, 12), (2028, 1), (2028, 2), (2028, 3)]),
    ("Sum28", [(2028, 4), (2028, 5), (2028, 6), (2028, 7), (2028, 8), (2028, 9)]),
    ("Win28", [(2028, 10), (2028, 11), (2028, 12), (2029, 1), (2029, 2), (2029, 3)]),
]


@lru_cache(maxsize=512)
def delivery_month_hours(year: int, month: int) -> int:
    """Return European CET/CEST gas delivery hours for a calendar month.

    March loses 1 hour (spring DST -> 743h) and October gains 1 hour (fall DST -> 745h).
    """
    days = calendar.monthrange(year, month)[1]
    hours = days * 24
    if month == 3:
        hours -= 1
    elif month == 10:
        hours += 1
    return hours


def _add_months(year: int, month: int, offset: int) -> tuple[int, int]:
    total = (year * 12 + (month - 1)) + offset
    return total // 12, (total % 12) + 1


def _mwh_weighted_strip(
    dated_prices: dict[tuple[int, int], float],
    months: list[tuple[int, int]],
) -> float:
    """Compute MWh-weighted strip price if all component months have valid prices."""
    num = 0.0
    den = 0.0
    for ym in months:
        px = dated_prices.get(ym)
        if px is None or np.isnan(px):
            return np.nan
        hrs = delivery_month_hours(ym[0], ym[1])
        num += px * hrs
        den += hrs
    return num / den if den > 0 else np.nan


def _detect_frozen_holidays(df: pd.DataFrame, min_month_tenors: int = 6) -> pd.Series:
    """Flag rows where all available M1..M24 quotes identically repeat the prior trading day."""
    available_m = [c for c in MONTH_COLS if c in df.columns]
    if not available_m:
        return pd.Series(False, index=df.index, dtype=bool)

    m_vals = df[available_m]
    prev_vals = m_vals.shift(1)
    both_na = m_vals.isna() & prev_vals.isna()
    same_val = (m_vals - prev_vals).abs() <= 1e-9
    all_equal = (same_val | both_na).all(axis=1)
    enough_tenors = m_vals.notna().sum(axis=1) >= min_month_tenors

    frozen = (all_equal & enough_tenors).fillna(False)
    if len(frozen) > 0:
        frozen.iloc[0] = False
    return frozen.astype(bool)


def _detect_and_repair_bad_quarter_ends(
    df: pd.DataFrame,
    *,
    rel_threshold: float = 0.045,
    abs_threshold: float = 1.5,
) -> tuple[pd.DataFrame, pd.Series]:
    """Detect bad BCFV quarter-end prints (Q1 deviating from M1..M3) and repair Q1."""
    out = df.copy()
    bad_flag = pd.Series(False, index=out.index, dtype=bool)

    if not all(c in out.columns for c in ("Q1", "M1", "M2", "M3")):
        return out, bad_flag

    dates = pd.to_datetime(out["trade_date"])
    next_months = dates.dt.month.shift(-1)
    is_last_td_of_quarter = dates.dt.month.isin([3, 6, 9, 12]) & (
        (next_months != dates.dt.month) | (dates.dt.day >= 28)
    )

    for idx in out.index[is_last_td_of_quarter]:
        dt = dates.loc[idx]
        m1, m2, m3 = out.loc[idx, "M1"], out.loc[idx, "M2"], out.loc[idx, "M3"]
        q1 = out.loc[idx, "Q1"]
        if any(pd.isna(v) for v in (m1, m2, m3, q1)):
            continue

        dated = {
            _add_months(dt.year, dt.month, k): float(out.loc[idx, f"M{k}"])
            for k in range(1, 4)
        }
        q1_months = [_add_months(dt.year, dt.month, k) for k in range(1, 4)]
        implied_q1 = _mwh_weighted_strip(dated, q1_months)
        if np.isnan(implied_q1) or implied_q1 <= 0:
            continue

        abs_err = abs(float(q1) - implied_q1)
        rel_err = abs_err / implied_q1
        if rel_err > rel_threshold and abs_err > abs_threshold:
            bad_flag.loc[idx] = True
            out.loc[idx, "Q1"] = round(implied_q1, 3)

            # Repair WIN1 / SUM1 if corrupted on the same quarter-end print
            has_m6 = all(
                f"M{k}" in out.columns and pd.notna(out.loc[idx, f"M{k}"]) for k in range(1, 7)
            )
            if dt.month == 9 and "WIN1" in out.columns and has_m6:
                win_months = [_add_months(dt.year, dt.month, k) for k in range(1, 7)]
                dated6 = {
                    _add_months(dt.year, dt.month, k): float(out.loc[idx, f"M{k}"])
                    for k in range(1, 7)
                }
                implied_win1 = _mwh_weighted_strip(dated6, win_months)
                win1_val = out.loc[idx, "WIN1"]
                if pd.notna(win1_val) and abs(float(win1_val) - implied_win1) / implied_win1 > 0.02:
                    out.loc[idx, "WIN1"] = round(implied_win1, 3)
            elif dt.month == 3 and "SUM1" in out.columns and has_m6:
                sum_months = [_add_months(dt.year, dt.month, k) for k in range(1, 7)]
                dated6 = {
                    _add_months(dt.year, dt.month, k): float(out.loc[idx, f"M{k}"])
                    for k in range(1, 7)
                }
                implied_sum1 = _mwh_weighted_strip(dated6, sum_months)
                sum1_val = out.loc[idx, "SUM1"]
                if pd.notna(sum1_val) and abs(float(sum1_val) - implied_sum1) / implied_sum1 > 0.02:
                    out.loc[idx, "SUM1"] = round(implied_sum1, 3)

    return out, bad_flag


def _build_fixed_spreads(
    clean_df: pd.DataFrame,
) -> pd.DataFrame:
    """Build MWh-weighted fixed-delivery seasonal contracts & spreads from M1..M24."""
    available_m = [c for c in MONTH_COLS if c in clean_df.columns]
    m_offsets = [(int(c[1:]), c) for c in available_m]

    rows: list[dict[str, object]] = []
    for row in clean_df.itertuples(index=False):
        dt = pd.Timestamp(row.trade_date)
        yr, mo = dt.year, dt.month

        dated_prices: dict[tuple[int, int], float] = {}
        for k, col_name in m_offsets:
            val = getattr(row, col_name)
            if pd.notna(val):
                dated_prices[_add_months(yr, mo, k)] = float(val)

        rec: dict[str, object] = {
            "trade_date": dt,
            "is_frozen_holiday": bool(row.is_frozen_holiday),
            "is_bad_quarter_end": bool(row.is_bad_quarter_end),
        }

        # Standard prompt calendar spreads
        m1 = getattr(row, "M1", np.nan)
        m2 = getattr(row, "M2", np.nan)
        q1 = getattr(row, "Q1", np.nan)
        q2 = getattr(row, "Q2", np.nan)
        y1 = getattr(row, "Y1", np.nan)
        y2 = getattr(row, "Y2", np.nan)
        rec["M1_M2"] = round(float(m1) - float(m2), 4) if pd.notna(m1) and pd.notna(m2) else np.nan
        rec["Q1_Q2"] = round(float(q1) - float(q2), 4) if pd.notna(q1) and pd.notna(q2) else np.nan
        rec["Y1_Y2"] = round(float(y1) - float(y2), 4) if pd.notna(y1) and pd.notna(y2) else np.nan

        # Explicit fixed-delivery seasonal strips
        season_vals: dict[str, float] = {}
        for name, months in FIXED_SEASONS:
            val = _mwh_weighted_strip(dated_prices, months)
            season_vals[name] = val
            rec[name] = round(val, 4) if pd.notna(val) else np.nan

        # Explicit fixed-delivery seasonal spreads (Winter YY - Summer YY)
        for yy in ("26", "27", "28"):
            w_val = season_vals.get(f"Win{yy}", np.nan)
            s_val = season_vals.get(f"Sum{yy}", np.nan)
            rec[f"Win{yy}_Sum{yy}"] = (
                round(w_val - s_val, 4) if pd.notna(w_val) and pd.notna(s_val) else np.nan
            )

        # Continuous active front fixed-delivery Winter - Summer spread (switches only on Apr 1
        # when the front summer expires into delivery; never suffers the Oct-1 WIN1-SUM1 roll jump)
        active_year = yr if mo < 4 else yr + 1
        sum_months = [(active_year, m) for m in range(4, 10)]
        win_months = [(active_year, m) for m in (10, 11, 12)] + [
            (active_year + 1, m) for m in (1, 2, 3)
        ]
        front_sum = _mwh_weighted_strip(dated_prices, sum_months)
        front_win = _mwh_weighted_strip(dated_prices, win_months)
        if pd.notna(front_win) and pd.notna(front_sum):
            rec["Win_Sum_Fixed"] = round(front_win - front_sum, 4)
            rec["Win_Sum_Fixed_Label"] = f"Win{active_year % 100:02d}-Sum{active_year % 100:02d}"
        else:
            rec["Win_Sum_Fixed"] = np.nan
            rec["Win_Sum_Fixed_Label"] = None

        rows.append(rec)

    spreads_df = pd.DataFrame(rows)
    spreads_df["trade_date"] = pd.to_datetime(spreads_df["trade_date"])

    # Compute roll-free daily change within each fixed-delivery seasonal pair
    same_contract = (
        spreads_df["Win_Sum_Fixed_Label"].notna()
        & (spreads_df["Win_Sum_Fixed_Label"] == spreads_df["Win_Sum_Fixed_Label"].shift(1))
    )
    spreads_df["Win_Sum_Fixed_Daily_Chg"] = (
        spreads_df["Win_Sum_Fixed"].diff().where(same_contract, np.nan).round(4)
    )
    return spreads_df


def clean_ttf_curve(raw_curve_df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Clean raw TTF forward curve prices and construct fixed-delivery seasonal spreads.

    Parameters
    ----------
    raw_curve_df:
        DataFrame with ``trade_date`` column (or index) and tenor columns (``DA``,
        ``M1``..``M24``, ``Q1``..``Q8``, ``WIN1``, ``SUM1``, ``Y1``, ``Y2``, etc.).

    Returns
    -------
    tuple[pd.DataFrame, pd.DataFrame]
        ``(curve_clean_df, spreads_fixed_df)`` where ``curve_clean_df`` preserves all dates
        with ``is_frozen_holiday`` and ``is_bad_quarter_end`` boolean flags and repaired
        quarter-end prints, and ``spreads_fixed_df`` provides MWh-weighted fixed-delivery
        seasonal strips and spreads.
    """
    df = raw_curve_df.copy()
    if "trade_date" not in df.columns:
        df = df.reset_index()
        if "trade_date" not in df.columns:
            df = df.rename(columns={df.columns[0]: "trade_date"})

    df["trade_date"] = pd.to_datetime(df["trade_date"])
    if df["trade_date"].dt.tz is not None:
        df["trade_date"] = df["trade_date"].dt.tz_localize(None)
    df["trade_date"] = df["trade_date"].dt.normalize()
    df = df.drop_duplicates(subset=["trade_date"], keep="last").sort_values("trade_date")
    df = df.reset_index(drop=True)

    # Coerce numeric price columns and remove any non-positive prices
    meta_cols = {
        "trade_date",
        "is_frozen_holiday",
        "is_bad_quarter_end",
        "is_clean_trading_day",
    }
    price_cols = [c for c in df.columns if c not in meta_cols]
    for col in price_cols:
        vals = pd.to_numeric(df[col], errors="coerce")
        df[col] = vals.where(vals > 0, np.nan)

    is_frozen = _detect_frozen_holidays(df)
    repaired_df, is_bad_qe = _detect_and_repair_bad_quarter_ends(df)

    repaired_df["is_frozen_holiday"] = is_frozen.astype(bool)
    repaired_df["is_bad_quarter_end"] = is_bad_qe.astype(bool)
    repaired_df["is_clean_trading_day"] = (~(is_frozen | is_bad_qe)).astype(bool)

    spreads_df = _build_fixed_spreads(repaired_df)
    return repaired_df, spreads_df
