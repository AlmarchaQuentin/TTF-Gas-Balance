"""Open-Meteo keyless ERA5 historical weather & 16-day ECMWF ensemble forecast extractor.

Fetches:
- Historical ERA5 daily temperatures & 10m wind (`archive-api.open-meteo.com/v1/archive`)
  for all population-weighted NW Europe hubs configured in `configs/sources.yaml`.
- 16-day ensemble forecasts (`ensemble-api.open-meteo.com/v1/ensemble`) for `ecmwf_ifs025`
  and `ecmwf_aifs025`, computing P10/P50/P90 daily temperature distributions.
- Population-weighted `NWE_POP_WEIGHTED` and `NL_POP_WEIGHTED` aggregates, HDD16, HDD18,
  CDD22, and `run_delta_hdd_12z_vs_00z` against the prior persisted forecast snapshot.
"""

from __future__ import annotations

import logging
from datetime import UTC, datetime
from typing import Any

import numpy as np
import pandas as pd

from ttf_gas.config import Settings, load_sources_config
from ttf_gas.extract.runner import normalize_date_series, upsert_parquet
from ttf_gas.http import compute_incremental_window, get_json
from ttf_gas.storage.medallion import MedallionStore

logger = logging.getLogger(__name__)

ENSEMBLE_MODELS: tuple[str, ...] = ("ecmwf_ifs025", "ecmwf_aifs025")

WEATHER_COLUMNS = [
    "Date",
    "hub",
    "country",
    "temp_c",
    "temp_min_c",
    "temp_max_c",
    "wind_mps",
    "hdd_16",
    "hdd_18",
    "cdd_22",
    "ensemble_p10_temp_c",
    "ensemble_p50_temp_c",
    "ensemble_p90_temp_c",
    "run_delta_hdd_12z_vs_00z",
    "is_forecast",
    "forecast_model",
    "fetched_at_utc",
]


def compute_degree_days(temp_c: pd.Series) -> tuple[pd.Series, pd.Series, pd.Series]:
    """Compute HDD16, HDD18, and CDD22 from daily mean temperature (°C)."""
    t = pd.to_numeric(temp_c, errors="coerce")
    hdd_16 = (16.0 - t).clip(lower=0.0).round(3)
    hdd_18 = (18.0 - t).clip(lower=0.0).round(3)
    cdd_22 = (t - 22.0).clip(lower=0.0).round(3)
    return hdd_16, hdd_18, cdd_22


def _iter_year_chunks(
    start_date: str,
    end_date: str,
    years_per_chunk: int = 3,
) -> list[tuple[str, str]]:
    start_ts = pd.Timestamp(start_date).normalize()
    end_ts = pd.Timestamp(end_date).normalize()
    if start_ts > end_ts:
        return []
    chunks: list[tuple[str, str]] = []
    cur = start_ts
    while cur <= end_ts:
        nxt = min(pd.Timestamp(year=cur.year + years_per_chunk - 1, month=12, day=31), end_ts)
        chunks.append((cur.strftime("%Y-%m-%d"), nxt.strftime("%Y-%m-%d")))
        cur = nxt + pd.Timedelta(days=1)
    return chunks


def parse_open_meteo_archive_payload(
    payload: dict[str, Any],
    *,
    hub_name: str,
    country: str,
    fetched_at_utc: str,
) -> pd.DataFrame:
    """Parse an Open-Meteo ERA5 archive JSON response into standardized daily weather rows."""
    daily = payload.get("daily") if isinstance(payload, dict) else None
    if not isinstance(daily, dict) or not daily.get("time"):
        return pd.DataFrame(columns=WEATHER_COLUMNS)

    n = len(daily["time"])
    temp = pd.to_numeric(pd.Series(daily.get("temperature_2m_mean", [np.nan] * n)), errors="coerce")
    tmin = pd.to_numeric(pd.Series(daily.get("temperature_2m_min", [np.nan] * n)), errors="coerce")
    tmax = pd.to_numeric(pd.Series(daily.get("temperature_2m_max", [np.nan] * n)), errors="coerce")
    wind = pd.to_numeric(pd.Series(daily.get("wind_speed_10m_mean", [np.nan] * n)), errors="coerce")
    hdd16, hdd18, cdd22 = compute_degree_days(temp)

    df = pd.DataFrame(
        {
            "Date": normalize_date_series(pd.Series(daily["time"])),
            "hub": hub_name,
            "country": country,
            "temp_c": temp.round(3),
            "temp_min_c": tmin.round(3),
            "temp_max_c": tmax.round(3),
            "wind_mps": wind.round(3),
            "hdd_16": hdd16,
            "hdd_18": hdd18,
            "cdd_22": cdd22,
            "ensemble_p10_temp_c": np.nan,
            "ensemble_p50_temp_c": np.nan,
            "ensemble_p90_temp_c": np.nan,
            "run_delta_hdd_12z_vs_00z": np.nan,
            "is_forecast": False,
            "forecast_model": "era5_archive",
            "fetched_at_utc": fetched_at_utc,
        }
    )
    return df.dropna(subset=["Date", "temp_c"]).reset_index(drop=True)[WEATHER_COLUMNS]


def parse_open_meteo_ensemble_payload(
    payload: dict[str, Any],
    *,
    hub_name: str,
    country: str,
    model_name: str,
    fetched_at_utc: str,
) -> pd.DataFrame:
    """Parse Open-Meteo ensemble hourly/daily JSON payload into daily P10/P50/P90 forecasts."""
    if not isinstance(payload, dict):
        return pd.DataFrame(columns=WEATHER_COLUMNS)

    # Ensemble API returns either `daily` or `hourly` with member columns (`*_member01`, etc.)
    section = payload.get("daily") or payload.get("hourly")
    if not isinstance(section, dict) or not section.get("time"):
        return pd.DataFrame(columns=WEATHER_COLUMNS)

    times = pd.to_datetime(section["time"], errors="coerce")
    dates = times.normalize()

    temp_keys = [k for k in section if k.startswith("temperature_2m")]
    wind_keys = [k for k in section if k.startswith("wind_speed_10m")]
    if not temp_keys:
        return pd.DataFrame(columns=WEATHER_COLUMNS)

    temp_df = pd.DataFrame({k: pd.to_numeric(section[k], errors="coerce") for k in temp_keys})
    temp_df["_Date"] = dates
    daily_members = temp_df.groupby("_Date", sort=True).mean()

    arr = daily_members.to_numpy(dtype=float)
    with np.errstate(all="ignore"):
        p10 = np.nanpercentile(arr, 10, axis=1)
        p50 = np.nanpercentile(arr, 50, axis=1)
        p90 = np.nanpercentile(arr, 90, axis=1)
        tmin = np.nanmin(arr, axis=1)
        tmax = np.nanmax(arr, axis=1)

    if wind_keys:
        wind_df = pd.DataFrame({k: pd.to_numeric(section[k], errors="coerce") for k in wind_keys})
        wind_df["_Date"] = dates
        wind_daily = (
            wind_df.groupby("_Date", sort=True).mean().mean(axis=1).reindex(daily_members.index)
        )
    else:
        wind_daily = pd.Series(np.nan, index=daily_members.index)

    temp_s = pd.Series(p50, index=daily_members.index)
    hdd16, hdd18, cdd22 = compute_degree_days(temp_s)

    out = pd.DataFrame(
        {
            "Date": daily_members.index,
            "hub": hub_name,
            "country": country,
            "temp_c": pd.Series(p50, index=daily_members.index).round(3).values,
            "temp_min_c": pd.Series(tmin, index=daily_members.index).round(3).values,
            "temp_max_c": pd.Series(tmax, index=daily_members.index).round(3).values,
            "wind_mps": wind_daily.round(3).values,
            "hdd_16": hdd16.values,
            "hdd_18": hdd18.values,
            "cdd_22": cdd22.values,
            "ensemble_p10_temp_c": pd.Series(p10, index=daily_members.index).round(3).values,
            "ensemble_p50_temp_c": pd.Series(p50, index=daily_members.index).round(3).values,
            "ensemble_p90_temp_c": pd.Series(p90, index=daily_members.index).round(3).values,
            "run_delta_hdd_12z_vs_00z": np.nan,
            "is_forecast": True,
            "forecast_model": model_name,
            "fetched_at_utc": fetched_at_utc,
        }
    )
    out["Date"] = normalize_date_series(out["Date"])
    return out.dropna(subset=["Date", "temp_c"]).reset_index(drop=True)[WEATHER_COLUMNS]


def build_population_weighted_aggregates(
    hub_df: pd.DataFrame,
    hubs_cfg: list[dict[str, Any]],
) -> pd.DataFrame:
    """Compute population-weighted ``NWE_POP_WEIGHTED`` and ``NL_POP_WEIGHTED`` rows."""
    if hub_df.empty or not hubs_cfg:
        return pd.DataFrame(columns=WEATHER_COLUMNS)

    nwe_weights = {str(h["name"]): float(h.get("weight", 0.0)) for h in hubs_cfg}
    nl_weights = {
        str(h["name"]): float(h.get("nl_weight", 0.0))
        for h in hubs_cfg
        if float(h.get("nl_weight", 0.0)) > 0.0
    }

    agg_frames: list[pd.DataFrame] = []
    for agg_hub, country_code, weight_map in (
        ("NWE_POP_WEIGHTED", "NWE", nwe_weights),
        ("NL_POP_WEIGHTED", "NL", nl_weights),
    ):
        if not weight_map:
            continue
        sub = hub_df[hub_df["hub"].isin(weight_map)].copy()
        if sub.empty:
            continue
        sub["_w"] = sub["hub"].map(weight_map).astype(float)

        grouped_rows: list[dict[str, Any]] = []
        for (dt, is_fc, fc_model), grp in sub.groupby(
            ["Date", "is_forecast", "forecast_model"], sort=True
        ):
            w = grp["_w"].to_numpy(dtype=float)

            def _wmean(col: str, _grp: pd.DataFrame = grp, _w: np.ndarray = w) -> float:
                vals = pd.to_numeric(_grp[col], errors="coerce").to_numpy(dtype=float)
                ok = np.isfinite(vals) & (_w > 0)
                if not ok.any():
                    return float("nan")
                return float(np.sum(vals[ok] * _w[ok]) / np.sum(_w[ok]))

            temp_c = _wmean("temp_c")
            if not np.isfinite(temp_c):
                continue
            hdd16 = max(0.0, 16.0 - temp_c)
            hdd18 = max(0.0, 18.0 - temp_c)
            cdd22 = max(0.0, temp_c - 22.0)

            tmin_v = _wmean("temp_min_c")
            tmax_v = _wmean("temp_max_c")
            wind_v = _wmean("wind_mps")
            p10 = _wmean("ensemble_p10_temp_c")
            p50 = _wmean("ensemble_p50_temp_c")
            p90 = _wmean("ensemble_p90_temp_c")

            grouped_rows.append(
                {
                    "Date": dt,
                    "hub": agg_hub,
                    "country": country_code,
                    "temp_c": round(temp_c, 3),
                    "temp_min_c": round(tmin_v, 3) if np.isfinite(tmin_v) else np.nan,
                    "temp_max_c": round(tmax_v, 3) if np.isfinite(tmax_v) else np.nan,
                    "wind_mps": round(wind_v, 3) if np.isfinite(wind_v) else np.nan,
                    "hdd_16": round(hdd16, 3),
                    "hdd_18": round(hdd18, 3),
                    "cdd_22": round(cdd22, 3),
                    "ensemble_p10_temp_c": round(p10, 3) if np.isfinite(p10) else np.nan,
                    "ensemble_p50_temp_c": round(p50, 3) if np.isfinite(p50) else np.nan,
                    "ensemble_p90_temp_c": round(p90, 3) if np.isfinite(p90) else np.nan,
                    "run_delta_hdd_12z_vs_00z": np.nan,
                    "is_forecast": bool(is_fc),
                    "forecast_model": str(fc_model),
                    "fetched_at_utc": str(grp["fetched_at_utc"].iloc[-1]),
                }
            )
        if grouped_rows:
            agg_frames.append(pd.DataFrame(grouped_rows)[WEATHER_COLUMNS])

    if not agg_frames:
        return pd.DataFrame(columns=WEATHER_COLUMNS)
    return pd.concat(agg_frames, ignore_index=True)


def attach_forecast_run_delta(
    new_forecast_df: pd.DataFrame,
    prior_weather_df: pd.DataFrame | None,
) -> pd.DataFrame:
    """Compute ``run_delta_hdd_12z_vs_00z = new_hdd_18 - prev_hdd_18`` vs prior forecast run."""
    out = new_forecast_df.copy()
    if out.empty or prior_weather_df is None or prior_weather_df.empty:
        return out

    if not {"Date", "hub", "hdd_18", "is_forecast"}.issubset(prior_weather_df.columns):
        return out

    prev_fc = prior_weather_df[prior_weather_df["is_forecast"].astype(bool)].copy()
    if prev_fc.empty:
        return out

    prev_fc["Date"] = normalize_date_series(prev_fc["Date"])
    prev_fc = prev_fc.drop_duplicates(subset=["Date", "hub"], keep="last")
    prev_map = prev_fc.set_index(["Date", "hub"])["hdd_18"]

    out["Date"] = normalize_date_series(out["Date"])
    fc_mask = out["is_forecast"].astype(bool)
    if not fc_mask.any():
        return out

    keys = list(zip(out.loc[fc_mask, "Date"], out.loc[fc_mask, "hub"], strict=False))
    prev_vals = pd.Series(
        [prev_map.get(k, np.nan) for k in keys],
        index=out.index[fc_mask],
        dtype="float64",
    )
    delta = pd.to_numeric(out.loc[fc_mask, "hdd_18"], errors="coerce") - prev_vals
    out.loc[fc_mask, "run_delta_hdd_12z_vs_00z"] = delta.round(3)
    return out


def _blend_ensemble_models(ensemble_df: pd.DataFrame) -> pd.DataFrame:
    """Blend multiple ensemble models (IFS + AIFS) into one canonical forecast per (Date, hub)."""
    if ensemble_df.empty:
        return ensemble_df
    num_cols = [
        "temp_c",
        "temp_min_c",
        "temp_max_c",
        "wind_mps",
        "ensemble_p10_temp_c",
        "ensemble_p50_temp_c",
        "ensemble_p90_temp_c",
    ]
    rows: list[dict[str, Any]] = []
    for (dt, hub, country), grp in ensemble_df.groupby(["Date", "hub", "country"], sort=True):
        rec: dict[str, Any] = {
            "Date": dt,
            "hub": hub,
            "country": country,
            "is_forecast": True,
            "forecast_model": "+".join(sorted(grp["forecast_model"].astype(str).unique())),
            "fetched_at_utc": str(grp["fetched_at_utc"].iloc[-1]),
            "run_delta_hdd_12z_vs_00z": np.nan,
        }
        for c in num_cols:
            val = pd.to_numeric(grp[c], errors="coerce").mean()
            rec[c] = round(float(val), 3) if pd.notna(val) else np.nan
        t = rec["temp_c"]
        rec["hdd_16"] = round(max(0.0, 16.0 - t), 3) if pd.notna(t) else np.nan
        rec["hdd_18"] = round(max(0.0, 18.0 - t), 3) if pd.notna(t) else np.nan
        rec["cdd_22"] = round(max(0.0, t - 22.0), 3) if pd.notna(t) else np.nan
        rows.append(rec)
    return pd.DataFrame(rows)[WEATHER_COLUMNS]


def extract_weather(
    settings: Settings,
    store: MedallionStore,
    *,
    incremental: bool = True,
    lookback_days: int = 7,
    historical_start: str | None = None,
) -> dict[str, Any]:
    """Extract Open-Meteo ERA5 history + 16-day ECMWF ensembles for NW Europe hubs."""
    sources_cfg = load_sources_config(settings.config_dir)
    om_cfg = sources_cfg.get("sources", {}).get("open_meteo", {})
    hubs_cfg: list[dict[str, Any]] = list(sources_cfg.get("nwe_weather_hubs", []))
    tz = str(sources_cfg.get("timezone", "Europe/Amsterdam"))

    archive_url = om_cfg.get("archive_url", "https://archive-api.open-meteo.com/v1/archive")
    ensemble_url = om_cfg.get("ensemble_url", "https://ensemble-api.open-meteo.com/v1/ensemble")
    timeout = float(om_cfg.get("timeout_seconds", 45.0))
    default_start = historical_start or str(
        sources_cfg.get("incremental", {}).get("default_start", "2016-01-01")
    )

    existing = (
        store.read("bronze", "weather_nwe_daily")
        if store.exists("bronze", "weather_nwe_daily")
        else None
    )
    existing_obs = (
        existing[~existing["is_forecast"].astype(bool)]
        if existing is not None and not existing.empty and "is_forecast" in existing.columns
        else existing
    )
    start_date, end_date = compute_incremental_window(
        existing_obs if incremental else None,
        date_col="Date",
        lookback_days=lookback_days,
        default_start=default_start,
        tz=tz,
    )

    fetched_at_utc = datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
    archive_frames: list[pd.DataFrame] = []
    ensemble_frames: list[pd.DataFrame] = []
    warnings_list: list[str] = []

    # 1. Historical ERA5 Archive
    for hub in hubs_cfg:
        name = str(hub["name"])
        country = str(hub["country"])
        lat, lon = float(hub["lat"]), float(hub["lon"])
        for c_start, c_end in _iter_year_chunks(start_date, end_date, years_per_chunk=3):
            try:
                payload = get_json(
                    archive_url,
                    params={
                        "latitude": lat,
                        "longitude": lon,
                        "start_date": c_start,
                        "end_date": c_end,
                        "daily": (
                            "temperature_2m_mean,temperature_2m_min,"
                            "temperature_2m_max,wind_speed_10m_mean"
                        ),
                        "wind_speed_unit": "ms",
                        "timezone": tz,
                    },
                    timeout=timeout,
                )
                if isinstance(payload, dict):
                    parsed = parse_open_meteo_archive_payload(
                        payload, hub_name=name, country=country, fetched_at_utc=fetched_at_utc
                    )
                    if not parsed.empty:
                        archive_frames.append(parsed)
            except Exception as exc:
                warnings_list.append(f"Open-Meteo archive {name} ({c_start}..{c_end}): {exc}")

    # 2. 16-Day ECMWF IFS & AIFS Ensembles
    today_local = pd.Timestamp.now(tz=tz).normalize().tz_localize(None)
    for hub in hubs_cfg:
        name = str(hub["name"])
        country = str(hub["country"])
        lat, lon = float(hub["lat"]), float(hub["lon"])
        for model in ENSEMBLE_MODELS:
            try:
                payload = get_json(
                    ensemble_url,
                    params={
                        "latitude": lat,
                        "longitude": lon,
                        "models": model,
                        "hourly": "temperature_2m,wind_speed_10m",
                        "wind_speed_unit": "ms",
                        "forecast_days": 16,
                        "timezone": tz,
                    },
                    timeout=timeout,
                )
                if isinstance(payload, dict):
                    parsed = parse_open_meteo_ensemble_payload(
                        payload,
                        hub_name=name,
                        country=country,
                        model_name=model,
                        fetched_at_utc=fetched_at_utc,
                    )
                    if not parsed.empty:
                        parsed = parsed[parsed["Date"] >= today_local]
                        ensemble_frames.append(parsed)
            except Exception as exc:
                warnings_list.append(f"Open-Meteo ensemble {name}/{model}: {exc}")

    combined_parts: list[pd.DataFrame] = []
    if archive_frames:
        obs_hubs = pd.concat(archive_frames, ignore_index=True)
        obs_aggs = build_population_weighted_aggregates(obs_hubs, hubs_cfg)
        combined_parts.extend([obs_hubs, obs_aggs])

    if ensemble_frames:
        raw_fc = pd.concat(ensemble_frames, ignore_index=True)
        fc_hubs = _blend_ensemble_models(raw_fc)
        fc_aggs = build_population_weighted_aggregates(fc_hubs, hubs_cfg)
        fc_all = pd.concat([fc_hubs, fc_aggs], ignore_index=True)
        fc_all = attach_forecast_run_delta(fc_all, existing)
        combined_parts.append(fc_all)

    tables_written: list[str] = []
    rows_fetched = 0

    if combined_parts:
        new_weather = pd.concat([df for df in combined_parts if not df.empty], ignore_index=True)
        # Ensure observed rows supersede older forecasts on the same (Date, hub)
        new_weather = new_weather.sort_values(
            ["Date", "hub", "is_forecast"], ascending=[True, True, False]
        )
        new_weather = new_weather.drop_duplicates(subset=["Date", "hub"], keep="last")
        rows_fetched = len(new_weather)

        upsert_parquet(
            store,
            "bronze",
            "weather_nwe_daily",
            new_weather[WEATHER_COLUMNS],
            key_cols=["Date", "hub"],
            date_cols=["Date"],
            sort_cols=["Date", "hub"],
        )
        upsert_parquet(
            store,
            "silver",
            "weather_nwe_daily",
            new_weather[WEATHER_COLUMNS],
            key_cols=["Date", "hub"],
            date_cols=["Date"],
            sort_cols=["Date", "hub"],
        )
        tables_written.extend(["bronze/weather_nwe_daily", "silver/weather_nwe_daily"])

    return {
        "status": "ok" if not warnings_list else "partial",
        "window": [start_date, end_date],
        "rows_fetched": rows_fetched,
        "tables_written": tables_written,
        "warnings": warnings_list,
    }
