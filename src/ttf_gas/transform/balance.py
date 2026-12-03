"""TTF physical gas balance builder and ENTSO-G physical point classifier.

Fixes implemented here:
- Fix #3: Exposes NL GTS storage flows (``Storage_Inj_NL_GTS``, ``Storage_With_NL_GTS``)
  separately from DE-connected GTS storage flows (``Storage_Inj_DE_Connected``,
  ``Storage_With_DE_Connected``), while maintaining exact totals ``Storage_Inj``,
  ``Storage_With``, and ``Storage_Net`` so grid UIG remains tight (~25 GWh/d std) AND
  NL-only cumulative flows reconcile 1:1 with Dutch AGSI inventory.
- Fix #5: Drops dead ``Shrinkage`` and ``Linepack_Change`` columns, applies explicit boundary
  NaN handling and causal MAD cleaning, and enforces exact mass-balance identity.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from ttf_gas.config import load_entsog_points_config
from ttf_gas.transform.cleaning import clean_balance_flows

SUPPLY_COLS = [
    "Prod_Offshore",
    "Prod_Onshore",
    "LNG_Sendout",
    "Import_NO",
    "Import_DE",
    "Import_BE",
    "Import_UK",
]

DEMAND_COLS = [
    "LDZ_Demand",
    "Industrial",
    "GasToPower",
    "Export_DE",
    "Export_BE",
    "Export_UK",
]

STORAGE_FLOW_COLS = [
    "Storage_Inj_NL_GTS",
    "Storage_With_NL_GTS",
    "Storage_Inj_DE_Connected",
    "Storage_With_DE_Connected",
]

BALANCE_OUTPUT_COLUMNS = [
    "Date",
    *SUPPLY_COLS,
    "Supply_Total",
    *DEMAND_COLS,
    "Demand_Total",
    "Storage_Inj_NL_GTS",
    "Storage_With_NL_GTS",
    "Storage_Inj_DE_Connected",
    "Storage_With_DE_Connected",
    "Storage_Inj",
    "Storage_With",
    "Storage_Net",
    "Storage_Fullness_Pct",
    "Storage_Gas_In_Storage_TWh",
    "Storage_Working_Gas_Volume_TWh",
    "UIG",
    "GasToPower_source",
    "Industrial_source",
    "Storage_source",
    "Cleaning_Flag",
]


def classify_entsog_point(name: str, config: dict[str, Any] | None = None) -> str | None:
    """Classify an ENTSO-G physical point name into its balance group.

    Virtual points (``VIP*``, ``Zone *``) and excluded points (``Julianadorp``) return
    ``None`` to prevent double-counting. Point groups are evaluated in config order
    (first match wins; ``Storage_DE`` precedes ``DE`` so ``Vlieghuis (NL) / Kalle (DE)``
    classifies as ``Storage_DE``).
    """
    cfg = config if config is not None else load_entsog_points_config()
    text = str(name)

    excluded_prefixes = cfg.get("excluded_prefixes", ("VIP", "Zone "))
    excluded_substrings = cfg.get("excluded_substrings", ("Julianadorp",))

    if any(text.startswith(prefix) for prefix in excluded_prefixes):
        return None
    if any(sub in text for sub in excluded_substrings):
        return None

    point_groups: dict[str, list[str]] = cfg.get("point_groups", {})
    for group, patterns in point_groups.items():
        if any(text.startswith(p) or p in text for p in patterns):
            return group
    return None


def _normalize_date_index(df: pd.DataFrame) -> pd.DataFrame:
    """Return a copy indexed by normalized tz-naive DatetimeIndex named 'Date'."""
    out = df.copy()
    if "Date" in out.columns:
        out["Date"] = pd.to_datetime(out["Date"])
        out = out.set_index("Date")
    else:
        out.index = pd.to_datetime(out.index)
        out.index.name = "Date"
    if out.index.tz is not None:
        out.index = out.index.tz_localize(None)
    out.index = out.index.normalize()
    out = out[~out.index.duplicated(keep="last")].sort_index()
    return out


def build_balance(
    supply_df: pd.DataFrame,
    demand_df: pd.DataFrame,
    storage_df: pd.DataFrame,
    *,
    start_date: str = "2016-01-01",
    config: dict[str, Any] | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Assemble and clean the Silver daily TTF gas balance and structured cleaning log.

    Parameters
    ----------
    supply_df:
        Daily supply flows (``Prod_Offshore``, ``Prod_Onshore``, ``LNG_Sendout``,
        ``Import_NO``, ``Import_DE``, ``Import_BE``, ``Import_UK``).
    demand_df:
        Daily demand flows (``LDZ_Demand``, ``Industrial``, ``GasToPower``, ``Export_DE``,
        ``Export_BE``, ``Export_UK``, plus optional ``Industrial_incl_Power`` and
        ``GasToPower_source``).
    storage_df:
        Daily storage flows & inventory (``Storage_Inj``, ``Storage_With``,
        ``Storage_Fullness_Pct``, plus ``Storage_Inj_NL_GTS``, ``Storage_With_NL_GTS``,
        ``Storage_Inj_DE_Connected``, ``Storage_With_DE_Connected``,
        ``Storage_Gas_In_Storage``, ``Storage_Working_Gas_Volume``).
    start_date:
        Lower bound gas day (default ``"2016-01-01"``).
    config:
        Optional configuration dictionary (reserved for future/custom cleaning thresholds).

    Returns
    -------
    tuple[pd.DataFrame, pd.DataFrame]
        ``(balance_df, cleaning_log_df)`` where ``balance_df`` has ``Date`` as a contiguous
        daily ``datetime64[ns]`` column and zero dead columns.
    """
    _ = config  # reserved for optional overrides
    sup = _normalize_date_index(supply_df)
    dem = _normalize_date_index(demand_df)
    sto = _normalize_date_index(storage_df)

    # Combine inputs on the union of dates
    raw = pd.concat([sup, dem, sto], axis=1).sort_index()

    # Construct core flow columns
    bal = pd.DataFrame(index=raw.index)
    for col in SUPPLY_COLS:
        bal[col] = pd.to_numeric(raw[col], errors="coerce")

    bal["LDZ_Demand"] = pd.to_numeric(raw["LDZ_Demand"], errors="coerce")
    bal["GasToPower"] = pd.to_numeric(raw["GasToPower"], errors="coerce")
    bal["Export_DE"] = pd.to_numeric(raw["Export_DE"], errors="coerce")
    bal["Export_BE"] = pd.to_numeric(raw["Export_BE"], errors="coerce")
    bal["Export_UK"] = pd.to_numeric(raw["Export_UK"], errors="coerce")

    raw_ind = pd.to_numeric(raw["Industrial"], errors="coerce")
    if "Industrial_incl_Power" in raw.columns:
        ind_incl = pd.to_numeric(raw["Industrial_incl_Power"], errors="coerce")
        bal["Industrial"] = raw_ind.combine_first(ind_incl - bal["GasToPower"])
    else:
        bal["Industrial"] = raw_ind
    bal["Industrial_source"] = np.where(raw_ind.notna(), "metered", "derived")

    if "GasToPower_source" in raw.columns:
        bal["GasToPower_source"] = raw["GasToPower_source"].astype("object")
    else:
        bal["GasToPower_source"] = "metered"

    # Fix #3: Keep NL-GTS and DE-Connected storage flows separate
    has_nl_gts = (
        "Storage_Inj_NL_GTS" in raw.columns and "Storage_With_NL_GTS" in raw.columns
    )
    if has_nl_gts:
        nl_inj_gts = pd.to_numeric(raw["Storage_Inj_NL_GTS"], errors="coerce")
        nl_with_gts = pd.to_numeric(raw["Storage_With_NL_GTS"], errors="coerce")
        gts_ok = nl_inj_gts.notna() & nl_with_gts.notna()
        agsi_inj = pd.to_numeric(raw["Storage_Inj"], errors="coerce")
        agsi_with = pd.to_numeric(raw["Storage_With"], errors="coerce")
        bal["Storage_Inj_NL_GTS"] = nl_inj_gts.where(gts_ok, agsi_inj)
        bal["Storage_With_NL_GTS"] = nl_with_gts.where(gts_ok, agsi_with)
        bal["Storage_source"] = np.where(gts_ok, "GTS", "AGSI")
    else:
        bal["Storage_Inj_NL_GTS"] = pd.to_numeric(raw["Storage_Inj"], errors="coerce")
        bal["Storage_With_NL_GTS"] = pd.to_numeric(raw["Storage_With"], errors="coerce")
        bal["Storage_source"] = (
            raw["Storage_source"].astype("object")
            if "Storage_source" in raw.columns
            else "AGSI"
        )

    if "Storage_Inj_DE_Connected" in raw.columns and "Storage_With_DE_Connected" in raw.columns:
        bal["Storage_Inj_DE_Connected"] = pd.to_numeric(
            raw["Storage_Inj_DE_Connected"], errors="coerce"
        )
        bal["Storage_With_DE_Connected"] = pd.to_numeric(
            raw["Storage_With_DE_Connected"], errors="coerce"
        )
    else:
        bal["Storage_Inj_DE_Connected"] = 0.0
        bal["Storage_With_DE_Connected"] = 0.0

    # Inventory / fullness metrics
    bal["Storage_Fullness_Pct"] = pd.to_numeric(raw["Storage_Fullness_Pct"], errors="coerce")
    if "Storage_Gas_In_Storage_TWh" in raw.columns:
        bal["Storage_Gas_In_Storage_TWh"] = pd.to_numeric(
            raw["Storage_Gas_In_Storage_TWh"], errors="coerce"
        )
    elif "Storage_Gas_In_Storage" in raw.columns:
        # Legacy storage CSV stores AGSI gasInStorage in GWh (TWh * 1000)
        bal["Storage_Gas_In_Storage_TWh"] = (
            pd.to_numeric(raw["Storage_Gas_In_Storage"], errors="coerce") / 1000.0
        )
    else:
        bal["Storage_Gas_In_Storage_TWh"] = np.nan

    if "Storage_Working_Gas_Volume_TWh" in raw.columns:
        bal["Storage_Working_Gas_Volume_TWh"] = pd.to_numeric(
            raw["Storage_Working_Gas_Volume_TWh"], errors="coerce"
        )
    elif "Storage_Working_Gas_Volume" in raw.columns:
        bal["Storage_Working_Gas_Volume_TWh"] = (
            pd.to_numeric(raw["Storage_Working_Gas_Volume"], errors="coerce") / 1000.0
        )
    else:
        bal["Storage_Working_Gas_Volume_TWh"] = np.nan

    # Determine contiguous daily date span across all required series
    required_cols = SUPPLY_COLS + DEMAND_COLS + STORAGE_FLOW_COLS + ["Storage_Fullness_Pct"]
    first_valid_dates = [bal[c].first_valid_index() for c in required_cols]
    last_valid_dates = [bal[c].last_valid_index() for c in required_cols]
    if any(d is None for d in first_valid_dates) or any(d is None for d in last_valid_dates):
        raise ValueError("One or more required balance columns have no valid observations.")

    effective_start = max(pd.Timestamp(start_date).normalize(), max(first_valid_dates))
    effective_end = min(last_valid_dates)
    if effective_start > effective_end:
        raise ValueError(
            f"No overlapping date range across inputs ({effective_start.date()} > "
            f"{effective_end.date()})."
        )

    full_dates = pd.date_range(effective_start, effective_end, freq="D", name="Date")
    bal = bal.reindex(full_dates)

    # Clean physical flow columns (causal MAD + explicit boundary NaN handling)
    supply_side = SUPPLY_COLS + ["Storage_With_NL_GTS", "Storage_With_DE_Connected"]
    demand_side = DEMAND_COLS + ["Storage_Inj_NL_GTS", "Storage_Inj_DE_Connected"]
    cleaned, cleaning_log_df, cleaning_flag = clean_balance_flows(
        bal, supply_cols=supply_side, demand_cols=demand_side
    )

    # Interpolate & explicitly boundary-fill storage fullness & inventory stocks
    for inv_col in [
        "Storage_Fullness_Pct",
        "Storage_Gas_In_Storage_TWh",
        "Storage_Working_Gas_Volume_TWh",
    ]:
        if cleaned[inv_col].notna().any():
            cleaned[inv_col] = (
                cleaned[inv_col].interpolate(method="time", limit_area="inside").bfill().ffill()
            )

    # Fill any provenance gaps on reindexed missing dates
    for src_col, default_val in [
        ("GasToPower_source", "estimated"),
        ("Industrial_source", "derived"),
        ("Storage_source", "AGSI"),
    ]:
        cleaned[src_col] = cleaned[src_col].ffill().bfill().fillna(default_val)

    # Round atomic flows first, then derive exact aggregates so mass-balance holds to <= 0.01
    atomic_cols = SUPPLY_COLS + DEMAND_COLS + STORAGE_FLOW_COLS
    for col in atomic_cols:
        cleaned[col] = cleaned[col].round(2)

    cleaned["Supply_Total"] = cleaned[SUPPLY_COLS].sum(axis=1).round(2)
    cleaned["Demand_Total"] = cleaned[DEMAND_COLS].sum(axis=1).round(2)
    cleaned["Storage_Inj"] = (
        cleaned["Storage_Inj_NL_GTS"] + cleaned["Storage_Inj_DE_Connected"]
    ).round(2)
    cleaned["Storage_With"] = (
        cleaned["Storage_With_NL_GTS"] + cleaned["Storage_With_DE_Connected"]
    ).round(2)
    cleaned["Storage_Net"] = (cleaned["Storage_With"] - cleaned["Storage_Inj"]).round(2)
    cleaned["UIG"] = (
        cleaned["Supply_Total"] + cleaned["Storage_Net"] - cleaned["Demand_Total"]
    ).round(2)

    cleaned["Storage_Fullness_Pct"] = cleaned["Storage_Fullness_Pct"].round(2)
    cleaned["Storage_Gas_In_Storage_TWh"] = cleaned["Storage_Gas_In_Storage_TWh"].round(3)
    cleaned["Storage_Working_Gas_Volume_TWh"] = cleaned["Storage_Working_Gas_Volume_TWh"].round(3)
    cleaned["Cleaning_Flag"] = cleaning_flag

    out = cleaned.reset_index()[BALANCE_OUTPUT_COLUMNS]
    out["Date"] = pd.to_datetime(out["Date"])
    return out, cleaning_log_df
