"""Causal balance-aware outlier detection and explicit missing-value cleaning.

Fix #5 improvements over legacy transformation.ipynb:
- Explicit boundary NaN handling (interior time interpolation + explicit boundary backfill/ffill
  logged in ``ttf_cleaning_log`` so boundary NaNs can never silently sum to zero into UIG).
- Strict causal trailing rolling MAD (``center=False``) with zero-MAD protection (IQR fallback
  and minimum scale floor so flat/idle flows like BBL never false-trigger).
- Always logs numeric ``Raw_Value`` (never NULL on negative or balance-spike outliers) and
  ``Clean_Value`` in ``ttf_cleaning_log``.
- Handles zero cleaned rows gracefully with a typed empty DataFrame.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

CLEANING_LOG_COLUMNS = ["Date", "Column_Name", "Reason", "Raw_Value", "Clean_Value"]
_MAD_SCALE = 1.4826
_IQR_SCALE = 1.349


def empty_cleaning_log() -> pd.DataFrame:
    """Return an empty cleaning log DataFrame with the exact frozen schema."""
    return pd.DataFrame(
        {
            "Date": pd.Series(dtype="datetime64[ns]"),
            "Column_Name": pd.Series(dtype="object"),
            "Reason": pd.Series(dtype="object"),
            "Raw_Value": pd.Series(dtype="float64"),
            "Clean_Value": pd.Series(dtype="float64"),
        }
    )


def causal_robust_deviation(
    series: pd.Series,
    window: int,
    *,
    min_periods: int = 5,
    min_scale: float = 1.0,
) -> tuple[pd.Series, pd.Series]:
    """Compute strictly causal trailing deviation from rolling median and guarded robust scale.

    Uses ``series.shift(1)`` with ``center=False`` so day ``t`` never peeks at future
    observations and never contaminates its own baseline median or MAD. When the rolling MAD
    is zero (e.g., flat or idle series such as BBL), falls back to rolling IQR / 1.349 and
    finally to ``min_scale``.
    """
    hist = series.shift(1)
    median = hist.rolling(window=window, center=False, min_periods=min_periods).median()
    mad = (hist - median).abs().rolling(
        window=window, center=False, min_periods=min_periods
    ).median() * _MAD_SCALE

    q75 = hist.rolling(window=window, center=False, min_periods=min_periods).quantile(0.75)
    q25 = hist.rolling(window=window, center=False, min_periods=min_periods).quantile(0.25)
    iqr_scale = (q75 - q25) / _IQR_SCALE

    robust_std = mad.where(mad > 1e-6, iqr_scale)
    robust_std = robust_std.where(robust_std > min_scale, min_scale)
    robust_std = robust_std.where(median.notna(), np.nan)

    return series - median, robust_std


def _fill_series_explicit(series: pd.Series) -> pd.Series:
    """Time-interpolate interior NaNs, then explicitly backfill/forward-fill boundary NaNs."""
    filled = series.interpolate(method="time", limit_area="inside")
    if filled.isna().any():
        filled = filled.bfill().ffill()
    return filled


def clean_balance_flows(
    df: pd.DataFrame,
    supply_cols: list[str],
    demand_cols: list[str],
    *,
    gap_window: int = 31,
    col_window: int = 15,
    min_periods: int = 5,
    sigma_threshold: float = 6.0,
    min_gap_gwh: float = 150.0,
    min_col_gwh: float = 100.0,
    min_scale: float = 1.0,
    max_iterations: int = 5,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series]:
    """Clean missing values, negative flows, and balance-spike outliers in physical flows.

    Returns
    -------
    cleaned_df:
        Copy of ``df`` with all flow columns finite and non-negative.
    cleaning_log_df:
        Structured log with columns ``[Date, Column_Name, Reason, Raw_Value, Clean_Value]``.
    cleaning_flag:
        Per-date human-readable summary string (or ``NaN`` when untouched), aligned to ``df.index``.
    """
    work = df.copy()
    flow_cols = list(supply_cols) + list(demand_cols)
    events: list[dict[str, Any]] = []

    def _record(day: pd.Timestamp, col: str, reason: str, raw_val: float) -> None:
        events.append(
            {
                "Date": pd.Timestamp(day),
                "Column_Name": col,
                "Reason": reason,
                "Raw_Value": float(raw_val) if pd.notna(raw_val) else np.nan,
                "Clean_Value": np.nan,
            }
        )

    # Step 1: Detect and fill missing values (interior + explicit boundary handling)
    for col in flow_cols:
        missing_mask = work[col].isna()
        if missing_mask.any():
            first_valid = work[col].first_valid_index()
            last_valid = work[col].last_valid_index()
            for day in work.index[missing_mask]:
                is_boundary = (
                    first_valid is None
                    or last_valid is None
                    or day < first_valid
                    or day > last_valid
                )
                reason = "missing (boundary)" if is_boundary else "missing"
                _record(day, col, reason, np.nan)
            work[col] = _fill_series_explicit(work[col])

    # Step 2: Rule 1 — negative gross flows are physically impossible; always log Raw_Value
    for col in flow_cols:
        neg_mask = work[col] < 0
        if neg_mask.any():
            for day in work.index[neg_mask]:
                raw_val = float(work.loc[day, col])
                _record(day, col, "outlier (negative)", raw_val)
                work.loc[day, col] = np.nan

    # Step 3: Rule 2 — balance-spike outliers explained by a single column (causal MAD)
    for _ in range(max_iterations):
        for col in flow_cols:
            if work[col].isna().any():
                work[col] = _fill_series_explicit(work[col])

        gap = work[supply_cols].sum(axis=1) - work[demand_cols].sum(axis=1)
        gap_dev, gap_std = causal_robust_deviation(
            gap, gap_window, min_periods=min_periods, min_scale=min_scale
        )
        spike_mask = (
            (gap_dev.abs() > sigma_threshold * gap_std) & (gap_dev.abs() > min_gap_gwh)
        ).fillna(False)
        spike_days = work.index[spike_mask]

        found = 0
        if len(spike_days) > 0:
            col_stats = {
                col: causal_robust_deviation(
                    work[col], col_window, min_periods=min_periods, min_scale=min_scale
                )
                for col in flow_cols
            }
            for day in spike_days:
                g_dev = float(gap_dev.loc[day])
                for col in flow_cols:
                    dev_s, std_s = col_stats[col]
                    c_dev = dev_s.loc[day]
                    c_std = std_s.loc[day]
                    if pd.isna(c_dev) or pd.isna(c_std):
                        continue
                    c_dev_f = float(c_dev)
                    c_std_f = float(c_std)
                    effect = c_dev_f if col in supply_cols else -c_dev_f
                    if (
                        abs(c_dev_f) > sigma_threshold * c_std_f
                        and abs(c_dev_f) > min_col_gwh
                        and np.sign(effect) == np.sign(g_dev)
                        and abs(effect) >= 0.5 * abs(g_dev)
                    ):
                        raw_val = float(work.loc[day, col])
                        _record(day, col, "outlier (balance spike)", raw_val)
                        work.loc[day, col] = np.nan
                        found += 1
        if found == 0:
            break

    # Final fill after outlier removal + non-negativity guard
    for col in flow_cols:
        if work[col].isna().any():
            work[col] = _fill_series_explicit(work[col])
        # Guard against edge-case all-NaN or residual negative from interpolation
        work[col] = work[col].fillna(0.0).clip(lower=0.0)

    # Populate Clean_Value and build per-day Cleaning_Flag summary
    if not events:
        cleaning_log_df = empty_cleaning_log()
        cleaning_flag = pd.Series(np.nan, index=work.index, dtype="object", name="Cleaning_Flag")
        return work, cleaning_log_df, cleaning_flag

    per_day_flags: dict[pd.Timestamp, list[str]] = {}
    for ev in events:
        day = ev["Date"]
        col = ev["Column_Name"]
        clean_val = round(float(work.loc[day, col]), 2)
        ev["Clean_Value"] = clean_val
        if pd.notna(ev["Raw_Value"]):
            ev["Raw_Value"] = round(float(ev["Raw_Value"]), 2)
            label = f"{ev['Reason']}: {col} = {ev['Raw_Value']:.2f}"
        else:
            label = f"{ev['Reason']}: {col}"
        per_day_flags.setdefault(day, []).append(label)

    cleaning_log_df = pd.DataFrame(events, columns=CLEANING_LOG_COLUMNS)
    cleaning_log_df["Date"] = pd.to_datetime(cleaning_log_df["Date"])
    cleaning_log_df = cleaning_log_df.sort_values(["Date", "Column_Name"]).reset_index(drop=True)

    cleaning_flag = (
        pd.Series({d: "; ".join(items) for d, items in per_day_flags.items()}, dtype="object")
        .reindex(work.index)
        .rename("Cleaning_Flag")
    )
    return work, cleaning_log_df, cleaning_flag
