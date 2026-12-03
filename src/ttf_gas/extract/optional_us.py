"""Optional key-gated U.S. EIA API v2 and FRED global benchmark extractors.

Both feeds are 100% optional: if ``EIA_API_KEY`` or ``FRED_API_KEY`` is unset, each
sub-feed logs a clean notice and returns an empty DataFrame without crashing. When
configured, fetched series are merged into ``data/silver/cross_commodity_daily.parquet``.
"""

from __future__ import annotations

import logging
from typing import Any

import pandas as pd

from ttf_gas.config import Settings, load_sources_config
from ttf_gas.extract.runner import normalize_date_series, upsert_columns_by_date
from ttf_gas.http import AuthenticationError, compute_incremental_window, get_json
from ttf_gas.storage.medallion import MedallionStore

logger = logging.getLogger(__name__)

# EIA API v2 routes & series identifiers
EIA_SERIES_SPECS: list[tuple[str, str, str, str]] = [
    # (output_col, route, series_id, scale_mode)
    ("eia_henry_hub_usd_mmbtu", "/natural-gas/pri/fut/data/", "RNGWHHD", "raw"),
    ("us_storage_bcf", "/natural-gas/stor/wkly/data/", "NW2_EPG0_SWO_R48_BCF", "weekly_ffill"),
    ("us_lng_exports_bcfd", "/natural-gas/move/expc/data/", "N9133US2", "monthly_mmcf_to_bcfd"),
]

# FRED series identifiers
FRED_SERIES_SPECS: list[tuple[str, str, str]] = [
    # (output_col, series_id, freq_mode)
    ("fred_brent_usd_bbl", "DCOILBRENTEU", "daily"),
    ("fred_henry_hub_usd_mmbtu", "DHHNGSP", "daily"),
    ("jkm_usd_mmbtu", "PNGASJPUSDM", "monthly_ffill"),
]


def parse_eia_response(
    payload: Any,
    *,
    col_name: str,
    scale_mode: str = "raw",
) -> pd.DataFrame:
    """Parse an EIA API v2 JSON response into ``(Date, <col_name>)``."""
    if not isinstance(payload, dict):
        return pd.DataFrame(columns=["Date", col_name])
    data = payload.get("response", {}).get("data")
    if not isinstance(data, list) or not data:
        return pd.DataFrame(columns=["Date", col_name])

    raw = pd.DataFrame(data)
    if "period" not in raw.columns or "value" not in raw.columns:
        return pd.DataFrame(columns=["Date", col_name])

    period_s = raw["period"].astype(str).str.strip()
    # Monthly periods like '2026-08' -> '2026-08-01'
    period_s = period_s.where(period_s.str.len() != 7, period_s + "-01")
    dates = normalize_date_series(period_s)
    vals = pd.to_numeric(raw["value"], errors="coerce")

    df = pd.DataFrame({"Date": dates, col_name: vals}).dropna(subset=["Date", col_name])
    if df.empty:
        return pd.DataFrame(columns=["Date", col_name])

    if scale_mode == "monthly_mmcf_to_bcfd":
        days_in_month = df["Date"].dt.days_in_month.astype(float)
        # MMcf/month -> Bcf/d = MMcf / (1000 * days_in_month)
        df[col_name] = (df[col_name] / (1000.0 * days_in_month)).round(3)
    else:
        df[col_name] = df[col_name].round(4)

    df = df.drop_duplicates(subset=["Date"], keep="last").sort_values("Date")
    if scale_mode in ("weekly_ffill", "monthly_ffill", "monthly_mmcf_to_bcfd"):
        df = df.set_index("Date")
        end_dt = pd.Timestamp.now(tz="Europe/Amsterdam").normalize().tz_localize(None)
        full_idx = pd.date_range(df.index.min(), max(df.index.max(), end_dt), freq="D", name="Date")
        df = df.reindex(full_idx).ffill().reset_index()

    return df[["Date", col_name]].reset_index(drop=True)


def parse_fred_response(
    payload: Any,
    *,
    col_name: str,
    freq_mode: str = "daily",
) -> pd.DataFrame:
    """Parse a FRED ``series/observations`` JSON response into ``(Date, <col_name>)``."""
    if not isinstance(payload, dict):
        return pd.DataFrame(columns=["Date", col_name])
    obs = payload.get("observations")
    if not isinstance(obs, list) or not obs:
        return pd.DataFrame(columns=["Date", col_name])

    raw = pd.DataFrame(obs)
    if "date" not in raw.columns or "value" not in raw.columns:
        return pd.DataFrame(columns=["Date", col_name])

    df = pd.DataFrame(
        {
            "Date": normalize_date_series(raw["date"]),
            col_name: pd.to_numeric(raw["value"], errors="coerce"),
        }
    ).dropna(subset=["Date", col_name])
    if df.empty:
        return pd.DataFrame(columns=["Date", col_name])

    df[col_name] = df[col_name].round(4)
    df = df.drop_duplicates(subset=["Date"], keep="last").sort_values("Date")
    if freq_mode == "monthly_ffill":
        df = df.set_index("Date")
        end_dt = pd.Timestamp.now(tz="Europe/Amsterdam").normalize().tz_localize(None)
        full_idx = pd.date_range(df.index.min(), max(df.index.max(), end_dt), freq="D", name="Date")
        df = df.reindex(full_idx).ffill().reset_index()

    return df[["Date", col_name]].reset_index(drop=True)


def fetch_eia_dataframe(
    api_key: str,
    base_url: str,
    start_date: str,
    end_date: str,
    *,
    timeout: float = 45.0,
) -> pd.DataFrame:
    """Fetch configured EIA v2 natural gas spot, storage, and LNG export series."""
    frames: list[pd.DataFrame] = []
    for col_name, route, series_id, scale_mode in EIA_SERIES_SPECS:
        url = f"{base_url.rstrip('/')}{route}"
        params: dict[str, Any] = {
            "api_key": api_key,
            "data[0]": "value",
            "facets[series][]": series_id,
            "start": start_date[:7] if scale_mode == "monthly_mmcf_to_bcfd" else start_date,
            "end": end_date[:7] if scale_mode == "monthly_mmcf_to_bcfd" else end_date,
            "sort[0][column]": "period",
            "sort[0][direction]": "asc",
            "length": 5000,
        }
        payload = get_json(url, params=params, timeout=timeout)
        parsed = parse_eia_response(payload, col_name=col_name, scale_mode=scale_mode)
        if not parsed.empty:
            frames.append(parsed.set_index("Date"))

    if not frames:
        return pd.DataFrame()
    return pd.concat(frames, axis=1).sort_index().reset_index()


def fetch_fred_dataframe(
    api_key: str,
    base_url: str,
    start_date: str,
    end_date: str,
    *,
    timeout: float = 45.0,
) -> pd.DataFrame:
    """Fetch configured FRED energy benchmark series (Brent, Henry Hub, Japan/JKM LNG)."""
    frames: list[pd.DataFrame] = []
    url = f"{base_url.rstrip('/')}/series/observations"
    for col_name, series_id, freq_mode in FRED_SERIES_SPECS:
        params: dict[str, Any] = {
            "series_id": series_id,
            "api_key": api_key,
            "file_type": "json",
            "observation_start": start_date,
            "observation_end": end_date,
        }
        payload = get_json(url, params=params, timeout=timeout)
        parsed = parse_fred_response(payload, col_name=col_name, freq_mode=freq_mode)
        if not parsed.empty:
            frames.append(parsed.set_index("Date"))

    if not frames:
        return pd.DataFrame()
    return pd.concat(frames, axis=1).sort_index().reset_index()


def extract_optional_us(
    settings: Settings,
    store: MedallionStore,
    *,
    incremental: bool = True,
    lookback_days: int = 7,
) -> dict[str, Any]:
    """Run optional EIA API v2 and FRED feeds, merging into ``cross_commodity_daily.parquet``."""
    sources_cfg = load_sources_config(settings.config_dir)
    eia_cfg = sources_cfg.get("sources", {}).get("eia", {})
    fred_cfg = sources_cfg.get("sources", {}).get("fred", {})
    default_start = str(sources_cfg.get("incremental", {}).get("default_start", "2016-01-01"))
    tz = str(sources_cfg.get("timezone", "Europe/Amsterdam"))

    eia_key = (
        settings.eia_api_key.get_secret_value().strip()
        if settings.eia_api_key is not None
        else ""
    )
    fred_key = (
        settings.fred_api_key.get_secret_value().strip()
        if settings.fred_api_key is not None
        else ""
    )

    if not eia_key and not fred_key:
        logger.info(
            "EIA_API_KEY and FRED_API_KEY are unset — skipping optional US/FRED feeds cleanly."
        )
        return {
            "status": "skipped_no_key",
            "rows_fetched": 0,
            "tables_written": [],
            "message": "EIA_API_KEY and FRED_API_KEY unset; skipped cleanly.",
        }

    existing = (
        store.read("silver", "cross_commodity_daily")
        if store.exists("silver", "cross_commodity_daily")
        else None
    )
    start_date, end_date = compute_incremental_window(
        existing if incremental else None,
        date_col="Date",
        lookback_days=max(lookback_days, 35),  # cover weekly storage / monthly LNG revisions
        default_start=default_start,
        tz=tz,
    )

    frames: list[pd.DataFrame] = []
    warnings_list: list[str] = []

    if eia_key:
        try:
            eia_df = fetch_eia_dataframe(
                eia_key,
                eia_cfg.get("base_url", "https://api.eia.gov/v2"),
                start_date,
                end_date,
                timeout=float(eia_cfg.get("timeout_seconds", 45.0)),
            )
            if not eia_df.empty:
                frames.append(eia_df.set_index("Date"))
        except AuthenticationError:
            raise
        except Exception as exc:
            warnings_list.append(f"EIA API v2 error: {exc}")
    else:
        logger.info("EIA_API_KEY is unset — skipping EIA v2 feed.")

    if fred_key:
        try:
            fred_df = fetch_fred_dataframe(
                fred_key,
                fred_cfg.get("base_url", "https://api.stlouisfed.org/fred"),
                start_date,
                end_date,
                timeout=float(fred_cfg.get("timeout_seconds", 45.0)),
            )
            if not fred_df.empty:
                frames.append(fred_df.set_index("Date"))
        except AuthenticationError:
            raise
        except Exception as exc:
            warnings_list.append(f"FRED API error: {exc}")
    else:
        logger.info("FRED_API_KEY is unset — skipping FRED feed.")

    tables_written: list[str] = []
    rows_fetched = 0

    if frames:
        merged = pd.concat(frames, axis=1).sort_index()
        out = pd.DataFrame(index=merged.index)
        out.index.name = "Date"

        if "us_storage_bcf" in merged.columns:
            out["us_storage_bcf"] = merged["us_storage_bcf"]
        if "us_lng_exports_bcfd" in merged.columns:
            out["us_lng_exports_bcfd"] = merged["us_lng_exports_bcfd"]
        if "jkm_usd_mmbtu" in merged.columns:
            out["jkm_usd_mmbtu"] = merged["jkm_usd_mmbtu"]

        # Coalesce official EIA/FRED Henry Hub & Brent where available
        hh_eia = merged.get("eia_henry_hub_usd_mmbtu")
        hh_fred = merged.get("fred_henry_hub_usd_mmbtu")
        if hh_eia is not None or hh_fred is not None:
            hh = (
                hh_eia.combine_first(hh_fred)
                if hh_eia is not None and hh_fred is not None
                else (hh_eia if hh_eia is not None else hh_fred)
            )
            out["henry_hub_usd_mmbtu"] = hh

        if "fred_brent_usd_bbl" in merged.columns:
            out["brent_usd_bbl"] = merged["fred_brent_usd_bbl"]

        out = out.dropna(how="all").reset_index()
        rows_fetched = len(out)
        if not out.empty:
            upsert_columns_by_date(
                store,
                "silver",
                "cross_commodity_daily",
                out,
                date_col="Date",
                overwrite_existing=True,
            )
            tables_written.append("silver/cross_commodity_daily")

    return {
        "status": "ok" if not warnings_list else "partial",
        "window": [start_date, end_date],
        "rows_fetched": rows_fetched,
        "tables_written": tables_written,
        "warnings": warnings_list,
    }
