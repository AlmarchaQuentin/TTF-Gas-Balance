"""GIE AGSI+ (EU gas storage) and ALSI+ (EU LNG terminals) incremental extractors.

Key API conventions:
- Auth header: ``x-key`` from ``GIE_API_KEY`` (never logged).
- EU-wide aggregate uses ``type=eu``; individual countries use ``country=<ISO2>``.
- AGSI ``gasInStorage`` and ``workingGasVolume`` are in TWh; ``injection``/``withdrawal`` and
  capacities are in GWh/d. Bronze ``ttf_storage_raw`` stores NL stock & WGV in GWh (TWh * 1000)
  for legacy compatibility with ``build_balance``.
- ALSI ``sendOut`` and ``dtrs`` are in GWh/d; ``lngInventory`` and ``dtmi`` are reported in
  ``10^3 m3 LNG`` and converted to GWh using the standard GIE energy factor (``6.8 GWh / 10^3 m3``).
"""

from __future__ import annotations

import logging
import time
from typing import Any

import numpy as np
import pandas as pd

from ttf_gas.config import Settings, load_sources_config
from ttf_gas.extract.runner import normalize_date_series, upsert_columns_by_date, upsert_parquet
from ttf_gas.http import AuthenticationError, compute_incremental_window, get_json
from ttf_gas.storage.medallion import MedallionStore

logger = logging.getLogger(__name__)

DEFAULT_AGSI_COUNTRIES: tuple[str, ...] = ("EU", "NL", "DE", "FR", "BE", "IT", "AT", "UA")
DEFAULT_ALSI_COUNTRIES: tuple[str, ...] = ("NL", "BE", "FR", "DE", "ES", "IT", "PL", "EU")

# Standard GIE LNG volume-to-energy conversion: 1,000 m3 liquid LNG ~= 6.8 GWh
LNG_K_M3_TO_GWH = 6.8

AGSI_SILVER_COLUMNS = [
    "Date",
    "country",
    "gas_in_storage_twh",
    "working_gas_volume_twh",
    "full_pct",
    "injection_gwh",
    "withdrawal_gwh",
    "injection_capacity_gwh",
    "withdrawal_capacity_gwh",
]

ALSI_SILVER_COLUMNS = [
    "Date",
    "country",
    "sendout_gwh",
    "lng_inventory_gwh",
    "dtmi_gwh",
    "dtrs_gwh",
    "inventory_full_pct",
]


def _gie_query_params(
    country: str,
    start_date: str,
    end_date: str,
    *,
    page: int = 1,
    page_size: int = 300,
) -> dict[str, Any]:
    """Build GIE AGSI/ALSI query params (``type=eu`` for EU aggregate, ``country=XX`` otherwise)."""
    code = country.strip().upper()
    params: dict[str, Any] = {
        "from": start_date,
        "to": end_date,
        "size": page_size,
        "page": page,
    }
    if code == "EU":
        params["type"] = "eu"
    else:
        params["country"] = code
    return params


def fetch_gie_paginated(
    base_url: str,
    api_key: str,
    country: str,
    start_date: str,
    end_date: str,
    *,
    page_size: int = 300,
    timeout: float = 60.0,
    empty_page_retries: int = 2,
) -> list[dict[str, Any]]:
    """Fetch all paginated rows from GIE AGSI+ or ALSI+ for a single country or EU aggregate."""
    headers = {"x-key": api_key}
    first = get_json(
        base_url,
        params=_gie_query_params(country, start_date, end_date, page=1, page_size=page_size),
        headers=headers,
        timeout=timeout,
    )
    if not isinstance(first, dict):
        return []

    rows: list[dict[str, Any]] = list(first.get("data") or [])
    last_page = int(first.get("last_page") or 1)

    for page in range(2, last_page + 1):
        page_rows: list[dict[str, Any]] = []
        for attempt in range(empty_page_retries):
            payload = get_json(
                base_url,
                params=_gie_query_params(
                    country, start_date, end_date, page=page, page_size=page_size
                ),
                headers=headers,
                timeout=timeout,
            )
            if isinstance(payload, dict) and payload.get("data"):
                page_rows = list(payload["data"])
                break
            time.sleep(min(1.5 * (attempt + 1), 4.0))
        if not page_rows:
            logger.warning(
                "GIE %s (%s): page %d remained empty; continuing.",
                base_url,
                country,
                page,
            )
        else:
            rows.extend(page_rows)
    return rows


def _to_float_col(df: pd.DataFrame, col: str) -> pd.Series:
    if col not in df.columns:
        return pd.Series(np.nan, index=df.index, dtype="float64")
    return pd.to_numeric(df[col], errors="coerce").astype("float64")


def parse_agsi_rows(rows: list[dict[str, Any]], country: str) -> pd.DataFrame:
    """Normalize raw GIE AGSI+ API records into the canonical ``eu_storage_daily`` schema."""
    if not rows:
        return pd.DataFrame(columns=AGSI_SILVER_COLUMNS)

    raw = pd.json_normalize(rows)
    if "gasDayStart" not in raw.columns:
        return pd.DataFrame(columns=AGSI_SILVER_COLUMNS)

    out = pd.DataFrame(
        {
            "Date": normalize_date_series(raw["gasDayStart"]),
            "country": country.strip().upper(),
            "gas_in_storage_twh": _to_float_col(raw, "gasInStorage"),
            "working_gas_volume_twh": _to_float_col(raw, "workingGasVolume"),
            "full_pct": _to_float_col(raw, "full"),
            "injection_gwh": _to_float_col(raw, "injection"),
            "withdrawal_gwh": _to_float_col(raw, "withdrawal"),
            "injection_capacity_gwh": _to_float_col(raw, "injectionCapacity"),
            "withdrawal_capacity_gwh": _to_float_col(raw, "withdrawalCapacity"),
        }
    )
    out = out.dropna(subset=["Date"]).drop_duplicates(subset=["Date", "country"], keep="last")
    return out.sort_values(["Date", "country"]).reset_index(drop=True)[AGSI_SILVER_COLUMNS]


def parse_alsi_rows(rows: list[dict[str, Any]], country: str) -> pd.DataFrame:
    """Normalize raw GIE ALSI+ API records into the canonical ``eu_lng_daily`` schema."""
    if not rows:
        return pd.DataFrame(columns=ALSI_SILVER_COLUMNS)

    raw = pd.json_normalize(rows)
    if "gasDayStart" not in raw.columns:
        return pd.DataFrame(columns=ALSI_SILVER_COLUMNS)

    lng_inv_raw = _to_float_col(raw, "lngInventory")
    dtmi_raw = _to_float_col(raw, "dtmi")
    sendout = _to_float_col(raw, "sendOut")
    dtrs = _to_float_col(raw, "dtrs")

    # Compute fullness % directly from raw ratio (invariant to m3 vs GWh unit scaling)
    inv_pct = np.where(
        (dtmi_raw > 0) & lng_inv_raw.notna(),
        (lng_inv_raw / dtmi_raw) * 100.0,
        np.nan,
    )

    out = pd.DataFrame(
        {
            "Date": normalize_date_series(raw["gasDayStart"]),
            "country": country.strip().upper(),
            "sendout_gwh": sendout,
            "lng_inventory_gwh": (lng_inv_raw * LNG_K_M3_TO_GWH).round(3),
            "dtmi_gwh": (dtmi_raw * LNG_K_M3_TO_GWH).round(3),
            "dtrs_gwh": dtrs,
            "inventory_full_pct": pd.Series(inv_pct, index=raw.index, dtype="float64").round(2),
        }
    )
    out = out.dropna(subset=["Date"]).drop_duplicates(subset=["Date", "country"], keep="last")
    return out.sort_values(["Date", "country"]).reset_index(drop=True)[ALSI_SILVER_COLUMNS]


def _country_window(
    existing_df: pd.DataFrame | None,
    country: str,
    *,
    incremental: bool,
    lookback_days: int,
    default_start: str,
) -> tuple[str, str]:
    """Compute incremental window per country so newly added countries backfill cleanly."""
    if not incremental or existing_df is None or existing_df.empty:
        return compute_incremental_window(
            None,
            date_col="Date",
            lookback_days=lookback_days,
            default_start=default_start,
        )
    sub = (
        existing_df[existing_df["country"] == country]
        if "country" in existing_df.columns
        else None
    )
    return compute_incremental_window(
        sub,
        date_col="Date",
        lookback_days=lookback_days,
        default_start=default_start,
    )


def extract_gie(
    settings: Settings,
    store: MedallionStore,
    *,
    incremental: bool = True,
    lookback_days: int = 7,
) -> dict[str, Any]:
    """Run incremental GIE AGSI+ (EU storage) and ALSI+ (EU LNG) extraction.

    Skips cleanly with a structured warning when ``GIE_API_KEY`` is not configured.
    Fails fast on HTTP 401/403 (:class:`AuthenticationError`).
    """
    if settings.gie_api_key is None or not settings.gie_api_key.get_secret_value().strip():
        logger.warning(
            "GIE_API_KEY is not configured — skipping GIE AGSI+/ALSI+ live fetch cleanly."
        )
        return {
            "status": "skipped_no_key",
            "rows_fetched": 0,
            "tables_written": [],
            "message": "GIE_API_KEY unset; skipped AGSI+ and ALSI+.",
        }

    api_key = settings.gie_api_key.get_secret_value().strip()
    sources_cfg = load_sources_config(settings.config_dir)
    agsi_cfg = sources_cfg.get("sources", {}).get("gie_agsi", {})
    alsi_cfg = sources_cfg.get("sources", {}).get("gie_alsi", {})
    default_start = str(sources_cfg.get("incremental", {}).get("default_start", "2016-01-01"))

    agsi_url = agsi_cfg.get("base_url", "https://agsi.gie.eu/api")
    alsi_url = alsi_cfg.get("base_url", "https://alsi.gie.eu/api")
    agsi_timeout = float(agsi_cfg.get("timeout_seconds", 60.0))
    alsi_timeout = float(alsi_cfg.get("timeout_seconds", 60.0))
    agsi_page_size = int(agsi_cfg.get("page_size", 300))
    alsi_page_size = int(alsi_cfg.get("page_size", 300))

    agsi_countries = list(
        sources_cfg.get("countries", {}).get("storage_eu", list(DEFAULT_AGSI_COUNTRIES))
    )
    alsi_countries = list(DEFAULT_ALSI_COUNTRIES)

    tables_written: list[str] = []
    warnings_list: list[str] = []
    rows_fetched = 0

    # --- 1. GIE AGSI+ ---
    existing_agsi = (
        store.read("bronze", "eu_storage_agsi")
        if store.exists("bronze", "eu_storage_agsi")
        else None
    )
    agsi_frames: list[pd.DataFrame] = []
    for country in agsi_countries:
        start_d, end_d = _country_window(
            existing_agsi,
            country,
            incremental=incremental,
            lookback_days=lookback_days,
            default_start=default_start,
        )
        try:
            raw_rows = fetch_gie_paginated(
                agsi_url,
                api_key,
                country,
                start_d,
                end_d,
                page_size=agsi_page_size,
                timeout=agsi_timeout,
            )
            parsed = parse_agsi_rows(raw_rows, country)
            if not parsed.empty:
                agsi_frames.append(parsed)
                rows_fetched += len(parsed)
        except AuthenticationError:
            raise
        except Exception as exc:
            warnings_list.append(f"AGSI {country} error: {exc}")

    if agsi_frames:
        new_agsi = pd.concat(agsi_frames, ignore_index=True)
        upsert_parquet(
            store,
            "bronze",
            "eu_storage_agsi",
            new_agsi,
            key_cols=["Date", "country"],
            date_cols=["Date"],
            sort_cols=["Date", "country"],
        )
        upsert_parquet(
            store,
            "silver",
            "eu_storage_daily",
            new_agsi[AGSI_SILVER_COLUMNS],
            key_cols=["Date", "country"],
            date_cols=["Date"],
            sort_cols=["Date", "country"],
        )
        tables_written.extend(["bronze/eu_storage_agsi", "silver/eu_storage_daily"])

        # Update NL AGSI columns in Bronze ttf_storage_raw
        nl_agsi = new_agsi[new_agsi["country"] == "NL"]
        if not nl_agsi.empty:
            nl_sto_upd = pd.DataFrame(
                {
                    "Date": nl_agsi["Date"],
                    "Storage_Inj": nl_agsi["injection_gwh"].round(2),
                    "Storage_With": nl_agsi["withdrawal_gwh"].round(2),
                    "Storage_Fullness_Pct": nl_agsi["full_pct"].round(2),
                    "Storage_Gas_In_Storage": (nl_agsi["gas_in_storage_twh"] * 1000.0).round(2),
                    "Storage_Working_Gas_Volume": (
                        nl_agsi["working_gas_volume_twh"] * 1000.0
                    ).round(2),
                }
            )
            upsert_columns_by_date(
                store, "bronze", "ttf_storage_raw", nl_sto_upd, date_col="Date"
            )
            tables_written.append("bronze/ttf_storage_raw")

    # --- 2. GIE ALSI+ ---
    existing_alsi = (
        store.read("bronze", "lng_alsi_eu") if store.exists("bronze", "lng_alsi_eu") else None
    )
    alsi_default_start = "2023-01-01" if incremental else default_start
    alsi_frames: list[pd.DataFrame] = []
    for country in alsi_countries:
        start_d, end_d = _country_window(
            existing_alsi,
            country,
            incremental=incremental,
            lookback_days=lookback_days,
            default_start=alsi_default_start,
        )
        try:
            raw_rows = fetch_gie_paginated(
                alsi_url,
                api_key,
                country,
                start_d,
                end_d,
                page_size=alsi_page_size,
                timeout=alsi_timeout,
            )
            parsed = parse_alsi_rows(raw_rows, country)
            if not parsed.empty:
                alsi_frames.append(parsed)
                rows_fetched += len(parsed)
        except AuthenticationError:
            raise
        except Exception as exc:
            warnings_list.append(f"ALSI {country} error: {exc}")

    if alsi_frames:
        new_alsi = pd.concat(alsi_frames, ignore_index=True)
        upsert_parquet(
            store,
            "bronze",
            "lng_alsi_eu",
            new_alsi,
            key_cols=["Date", "country"],
            date_cols=["Date"],
            sort_cols=["Date", "country"],
        )
        upsert_parquet(
            store,
            "silver",
            "eu_lng_daily",
            new_alsi[ALSI_SILVER_COLUMNS],
            key_cols=["Date", "country"],
            date_cols=["Date"],
            sort_cols=["Date", "country"],
        )
        tables_written.extend(["bronze/lng_alsi_eu", "silver/eu_lng_daily"])

        # Update NL LNG_Sendout in Bronze ttf_supply_raw
        nl_alsi = new_alsi[new_alsi["country"] == "NL"]
        if not nl_alsi.empty:
            nl_lng_upd = pd.DataFrame(
                {
                    "Date": nl_alsi["Date"],
                    "LNG_Sendout": nl_alsi["sendout_gwh"].round(2),
                }
            )
            upsert_columns_by_date(
                store, "bronze", "ttf_supply_raw", nl_lng_upd, date_col="Date"
            )
            tables_written.append("bronze/ttf_supply_raw")

    return {
        "status": "ok" if not warnings_list else "partial",
        "rows_fetched": rows_fetched,
        "tables_written": tables_written,
        "warnings": warnings_list,
    }
