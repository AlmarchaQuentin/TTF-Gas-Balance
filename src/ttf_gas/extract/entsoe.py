"""ENTSO-E Transparency Platform power fundamentals extractor (DST-safe gas-day aggregation).

Fetches:
- A44 Day-Ahead power prices (NL, DE_LU, FR, BE)
- A65 Actual total load (NL, DE_LU, FR, BE)
- A69 Wind & Solar day-ahead forecasts (NL, DE_LU, FR, BE)
- A75 Actual generation per production type (Gas, Wind, Solar, Nuclear, Coal)
- A80 French nuclear generation unavailability / outages
- A72 Aggregate water reservoirs & hydro storage filling rate

All sub-daily series are aggregated strictly to European gas days (06:00 -> 06:00
``Europe/Amsterdam`` local wall-clock time) using :func:`ttf_gas.transform.gas_day.to_gas_day`
and :func:`ttf_gas.transform.gas_day.aggregate_hourly_to_gas_day`.
"""

from __future__ import annotations

import logging
from typing import Any

import numpy as np
import pandas as pd

from ttf_gas.config import Settings, load_entsog_points_config, load_sources_config
from ttf_gas.extract.runner import normalize_date_series, upsert_columns_by_date, upsert_parquet
from ttf_gas.http import AuthenticationError, compute_incremental_window
from ttf_gas.storage.medallion import MedallionStore
from ttf_gas.transform.gas_day import aggregate_hourly_to_gas_day, to_gas_day

logger = logging.getLogger(__name__)

ENTSOE_COUNTRIES: tuple[str, ...] = ("NL", "DE_LU", "FR", "BE")

POWER_SILVER_COLUMNS = [
    "Date",
    "country",
    "da_price_eur_mwh",
    "load_gwh_e",
    "wind_gwh_e",
    "solar_gwh_e",
    "nuclear_gwh_e",
    "coal_gwh_e",
    "gas_gwh_e",
    "wind_forecast_gwh_e",
    "solar_forecast_gwh_e",
    "residual_load_gwh_e",
    "fr_nuclear_outage_mw",
    "hydro_fill_gwh",
]

NL_GEN_BRONZE_COLUMNS = [
    "Date",
    "gas_gwh_e",
    "wind_gwh_e",
    "solar_gwh_e",
    "coal_gwh_e",
    "nuclear_gwh_e",
    "load_gwh_e",
]

PSR_BUCKETS: dict[str, tuple[str, ...]] = {
    "gas_gwh_e": ("Fossil Gas",),
    "wind_gwh_e": ("Wind Onshore", "Wind Offshore"),
    "solar_gwh_e": ("Solar",),
    "nuclear_gwh_e": ("Nuclear",),
    "coal_gwh_e": ("Fossil Hard coal", "Fossil Brown coal/Lignite", "Fossil Coal-derived gas"),
}


def _check_auth_error(exc: Exception) -> None:
    """Re-raise HTTP 401/403 or Unauthorized errors as AuthenticationError (fail fast)."""
    resp = getattr(exc, "response", None)
    status = getattr(resp, "status_code", None)
    if status in (401, 403):
        raise AuthenticationError(
            f"ENTSO-E HTTP {status} authentication failure",
            status_code=int(status),
        ) from exc
    msg = str(exc).lower()
    if "unauthorized" in msg or "401" in msg or "403" in msg or "invalid security token" in msg:
        raise AuthenticationError(
            f"ENTSO-E authentication failure: {exc}",
            status_code=401,
        ) from exc


def _to_hourly_series(obj: pd.Series | pd.DataFrame) -> pd.Series:
    """Convert an ENTSO-E Series or single-column DataFrame to an hourly-mean Series."""
    if isinstance(obj, pd.DataFrame):
        if obj.empty:
            return pd.Series(dtype="float64")
        s = pd.to_numeric(obj.iloc[:, 0], errors="coerce")
    else:
        s = pd.to_numeric(obj, errors="coerce")
    if s.empty:
        return pd.Series(dtype="float64")
    if not isinstance(s.index, pd.DatetimeIndex):
        s.index = pd.to_datetime(s.index, utc=True)
    return s.resample("h").mean()


def aggregate_entsoe_mw_to_gas_day_gwh(
    series_mw: pd.Series | pd.DataFrame,
    *,
    tz: str = "Europe/Amsterdam",
    min_hours: int = 23,
) -> pd.Series:
    """Aggregate 15-min/hourly MW series to daily GWh_e on DST-safe European gas days."""
    hourly_mwh = _to_hourly_series(series_mw)
    if hourly_mwh.empty:
        return pd.Series(dtype="float64", index=pd.DatetimeIndex([], name="Date"))
    daily_mwh = aggregate_hourly_to_gas_day(hourly_mwh, tz=tz, agg="sum", min_hours=min_hours)
    return (daily_mwh / 1000.0).rename(hourly_mwh.name)


def aggregate_entsoe_price_to_gas_day(
    prices: pd.Series | pd.DataFrame,
    *,
    tz: str = "Europe/Amsterdam",
    min_hours: int = 23,
) -> pd.Series:
    """Aggregate hourly DA power prices (EUR/MWh) to DST-safe European gas-day means."""
    hourly = _to_hourly_series(prices)
    if hourly.empty:
        return pd.Series(dtype="float64", index=pd.DatetimeIndex([], name="Date"))
    return aggregate_hourly_to_gas_day(hourly, tz=tz, agg="mean", min_hours=min_hours)


def _extract_generation_column(gen_df: pd.DataFrame, psr_names: tuple[str, ...]) -> pd.Series:
    """Extract and sum Actual Aggregated generation MW for a set of PSR type labels."""
    if gen_df is None or gen_df.empty:
        return pd.Series(dtype="float64")

    matched: list[pd.Series] = []
    if isinstance(gen_df.columns, pd.MultiIndex):
        for col in gen_df.columns:
            psr = str(col[0])
            sub = str(col[1]) if len(col) > 1 else ""
            if any(psr.lower() == p.lower() for p in psr_names) and (
                "consumption" not in sub.lower()
            ):
                matched.append(pd.to_numeric(gen_df[col], errors="coerce"))
    else:
        for col in gen_df.columns:
            col_s = str(col)
            if any(col_s.lower() == p.lower() for p in psr_names):
                matched.append(pd.to_numeric(gen_df[col], errors="coerce"))

    if not matched:
        return pd.Series(dtype="float64")
    combined = pd.concat(matched, axis=1).sum(axis=1, min_count=1)
    return combined


def parse_generation_frame_to_gas_day(
    gen_df: pd.DataFrame,
    *,
    tz: str = "Europe/Amsterdam",
) -> pd.DataFrame:
    """Convert an ENTSO-E A75 generation DataFrame into gas-day GWh_e buckets."""
    out: dict[str, pd.Series] = {}
    for bucket, psr_names in PSR_BUCKETS.items():
        mw = _extract_generation_column(gen_df, psr_names)
        if not mw.empty:
            out[bucket] = aggregate_entsoe_mw_to_gas_day_gwh(mw, tz=tz)
    if not out:
        return pd.DataFrame(index=pd.DatetimeIndex([], name="Date"))
    df = pd.DataFrame(out)
    df.index.name = "Date"
    return df


def parse_wind_solar_forecast_to_gas_day(
    fc_df: pd.DataFrame,
    *,
    tz: str = "Europe/Amsterdam",
) -> pd.DataFrame:
    """Convert an ENTSO-E A69 wind & solar DA forecast DataFrame into gas-day GWh_e."""
    if fc_df is None or fc_df.empty:
        return pd.DataFrame(index=pd.DatetimeIndex([], name="Date"))

    wind_mw = _extract_generation_column(fc_df, ("Wind Onshore", "Wind Offshore", "Wind"))
    solar_mw = _extract_generation_column(fc_df, ("Solar",))
    cols: dict[str, pd.Series] = {}
    if not wind_mw.empty:
        cols["wind_forecast_gwh_e"] = aggregate_entsoe_mw_to_gas_day_gwh(wind_mw, tz=tz)
    if not solar_mw.empty:
        cols["solar_forecast_gwh_e"] = aggregate_entsoe_mw_to_gas_day_gwh(solar_mw, tz=tz)
    if not cols:
        return pd.DataFrame(index=pd.DatetimeIndex([], name="Date"))
    df = pd.DataFrame(cols)
    df.index.name = "Date"
    return df


def parse_nuclear_unavailability_daily(
    unavail_df: pd.DataFrame,
    *,
    start_date: str,
    end_date: str,
    tz: str = "Europe/Amsterdam",
) -> pd.Series:
    """Convert ENTSO-E A80 French nuclear unavailability table into daily unavailable MW."""
    idx = pd.date_range(start_date, end_date, freq="D", name="Date")
    if unavail_df is None or unavail_df.empty:
        return pd.Series(dtype="float64", index=pd.DatetimeIndex([], name="Date"))

    df = unavail_df.copy()
    if "plant_type" in df.columns:
        df = df[df["plant_type"].astype(str).str.contains("nuclear", case=False, na=False)]
    if df.empty:
        return pd.Series(0.0, index=idx, name="fr_nuclear_outage_mw")

    # Keep latest revision per mRID / unit if present
    if "mRID" in df.columns:
        df = df.drop_duplicates(subset=["mRID"], keep="last")

    daily = pd.Series(0.0, index=idx, dtype="float64", name="fr_nuclear_outage_mw")
    start_col = "start" if "start" in df.columns else None
    end_col = "end" if "end" in df.columns else None
    if not start_col or not end_col:
        return daily

    for row in df.itertuples(index=False):
        s_ts = pd.to_datetime(getattr(row, start_col), errors="coerce", utc=True)
        e_ts = pd.to_datetime(getattr(row, end_col), errors="coerce", utc=True)
        if pd.isna(s_ts) or pd.isna(e_ts):
            continue
        nom = pd.to_numeric(getattr(row, "nominal_power", np.nan), errors="coerce")
        avail = pd.to_numeric(getattr(row, "avail_qty", 0.0), errors="coerce")
        if pd.isna(nom):
            continue
        unavail_mw = max(0.0, float(nom) - (0.0 if pd.isna(avail) else float(avail)))
        if unavail_mw <= 0:
            continue

        s_day = pd.Timestamp(to_gas_day(pd.DatetimeIndex([s_ts]), tz=tz)[0])
        e_day = pd.Timestamp(to_gas_day(pd.DatetimeIndex([e_ts]), tz=tz)[0])
        mask = (daily.index >= s_day) & (daily.index <= e_day)
        daily.loc[mask] += unavail_mw

    return daily.round(1)


def _iter_entsoe_chunks(
    start_date: str,
    end_date: str,
    chunk_days: int = 180,
) -> list[tuple[str, str]]:
    start_ts = pd.Timestamp(start_date).normalize()
    end_ts = pd.Timestamp(end_date).normalize()
    if start_ts > end_ts:
        return []
    out: list[tuple[str, str]] = []
    cur = start_ts
    step = pd.Timedelta(days=chunk_days - 1)
    while cur <= end_ts:
        nxt = min(cur + step, end_ts)
        out.append((cur.strftime("%Y-%m-%d"), nxt.strftime("%Y-%m-%d")))
        cur = nxt + pd.Timedelta(days=1)
    return out


def _safe_entsoe_call(fn: Any, *args: Any, **kwargs: Any) -> Any:
    """Call an EntsoePandasClient method; fail fast on 401/403 and return None on no data."""
    try:
        return fn(*args, **kwargs)
    except AuthenticationError:
        raise
    except Exception as exc:
        _check_auth_error(exc)
        logger.debug("ENTSO-E query returned no data or non-auth error: %s", exc)
        return None


def extract_entsoe(
    settings: Settings,
    store: MedallionStore,
    *,
    incremental: bool = True,
    lookback_days: int = 7,
) -> dict[str, Any]:
    """Run incremental ENTSO-E extraction across NL, DE_LU, FR, BE using DST-safe gas days.

    Skips cleanly with a warning when ``ENTSOE_API_KEY`` is unset. Fails fast on 401/403.
    """
    if settings.entsoe_api_key is None or not settings.entsoe_api_key.get_secret_value().strip():
        logger.warning(
            "ENTSOE_API_KEY is not configured — skipping ENTSO-E power fundamentals live fetch."
        )
        return {
            "status": "skipped_no_key",
            "rows_fetched": 0,
            "tables_written": [],
            "message": "ENTSOE_API_KEY unset; skipped ENTSO-E extraction.",
        }

    from entsoe import EntsoePandasClient

    api_key = settings.entsoe_api_key.get_secret_value().strip()
    sources_cfg = load_sources_config(settings.config_dir)
    points_cfg = load_entsog_points_config(settings.config_dir)
    tz = str(sources_cfg.get("timezone", "Europe/Amsterdam"))
    default_start = str(
        points_cfg.get("structural_breaks", {}).get("entsog_api_start", "2021-01-01")
    )

    existing_power = (
        store.read("silver", "power_fundamentals_daily")
        if store.exists("silver", "power_fundamentals_daily")
        else None
    )
    if incremental and (existing_power is None or existing_power.empty):
        # Fast cold-start bootstrap in incremental mode (last 45d); use --full for 2021+ backfill
        bootstrap_start = (
            pd.Timestamp.now(tz=tz).normalize() - pd.Timedelta(days=45)
        ).strftime("%Y-%m-%d")
        effective_default = bootstrap_start
    else:
        effective_default = default_start

    start_date, end_date = compute_incremental_window(
        existing_power if incremental else None,
        date_col="Date",
        lookback_days=lookback_days,
        default_start=effective_default,
        tz=tz,
    )

    client = EntsoePandasClient(api_key=api_key, retry_count=1, retry_delay=2, timeout=25)
    country_frames: list[pd.DataFrame] = []
    warnings_list: list[str] = []

    for country in ENTSOE_COUNTRIES:
        parts: dict[str, list[pd.Series | pd.DataFrame]] = {
            "price": [],
            "load": [],
            "fc": [],
            "gen": [],
            "hydro": [],
            "nuc_out": [],
        }

        for c_start, c_end in _iter_entsoe_chunks(start_date, end_date, chunk_days=180):
            ts_start = pd.Timestamp(c_start, tz=tz)
            # Extend by +2 days so gas day c_end (06:00 -> 06:00 next day) has full 24h
            ts_end = pd.Timestamp(c_end, tz=tz) + pd.Timedelta(days=2)

            da_px = _safe_entsoe_call(
                client.query_day_ahead_prices, country, start=ts_start, end=ts_end
            )
            if da_px is not None and not da_px.empty:
                parts["price"].append(aggregate_entsoe_price_to_gas_day(da_px, tz=tz))

            load = _safe_entsoe_call(client.query_load, country, start=ts_start, end=ts_end)
            if load is not None and not load.empty:
                parts["load"].append(aggregate_entsoe_mw_to_gas_day_gwh(load, tz=tz))

            fc = _safe_entsoe_call(
                client.query_wind_and_solar_forecast, country, start=ts_start, end=ts_end
            )
            if fc is not None and not fc.empty:
                parts["fc"].append(parse_wind_solar_forecast_to_gas_day(fc, tz=tz))

            gen = _safe_entsoe_call(client.query_generation, country, start=ts_start, end=ts_end)
            if gen is not None and not gen.empty:
                parts["gen"].append(parse_generation_frame_to_gas_day(gen, tz=tz))

            hydro = _safe_entsoe_call(
                client.query_aggregate_water_reservoirs_and_hydro_storage,
                country,
                start=ts_start,
                end=ts_end,
            )
            if hydro is not None and not hydro.empty:
                h_ser = (
                    _to_hourly_series(hydro)
                    if isinstance(hydro, pd.DataFrame)
                    else pd.to_numeric(hydro, errors="coerce")
                )
                if not h_ser.empty:
                    h_idx = normalize_date_series(pd.Series(h_ser.index))
                    h_daily = pd.Series(
                        h_ser.values / 1000.0,
                        index=pd.DatetimeIndex(h_idx, name="Date"),
                    )
                    h_daily = h_daily[~h_daily.index.duplicated(keep="last")].sort_index()
                    parts["hydro"].append(h_daily)

            if country == "FR":
                # A80 XML ZIP payloads are very large; cap each query to <=14 days for speed
                unavail_start = max(ts_start, ts_end - pd.Timedelta(days=14))
                unavail = _safe_entsoe_call(
                    client.query_unavailability_of_generation_units,
                    "FR",
                    start=unavail_start,
                    end=ts_end,
                    docstatus=None,
                )
                if unavail is not None and not unavail.empty:
                    parts["nuc_out"].append(
                        parse_nuclear_unavailability_daily(
                            unavail,
                            start_date=unavail_start.strftime("%Y-%m-%d"),
                            end_date=c_end,
                            tz=tz,
                        )
                    )

        idx = pd.date_range(start_date, end_date, freq="D", name="Date")
        df_c = pd.DataFrame(index=idx)

        def _concat_series(items: list[Any], target_idx: pd.DatetimeIndex = idx) -> pd.Series:
            if not items:
                return pd.Series(np.nan, index=target_idx, dtype="float64")
            s = pd.concat(items)
            s = s[~s.index.duplicated(keep="last")].sort_index()
            return s.reindex(target_idx)

        df_c["da_price_eur_mwh"] = _concat_series(parts["price"]).round(2)
        df_c["load_gwh_e"] = _concat_series(parts["load"]).round(3)

        if parts["gen"]:
            gen_all = pd.concat(parts["gen"])
            gen_all = gen_all[~gen_all.index.duplicated(keep="last")].sort_index().reindex(idx)
        else:
            gen_all = pd.DataFrame(index=idx)

        for col in ("wind_gwh_e", "solar_gwh_e", "nuclear_gwh_e", "coal_gwh_e", "gas_gwh_e"):
            df_c[col] = (
                pd.to_numeric(gen_all[col], errors="coerce").round(3)
                if col in gen_all.columns
                else np.nan
            )

        if parts["fc"]:
            fc_all = pd.concat(parts["fc"])
            fc_all = fc_all[~fc_all.index.duplicated(keep="last")].sort_index().reindex(idx)
        else:
            fc_all = pd.DataFrame(index=idx)

        for col in ("wind_forecast_gwh_e", "solar_forecast_gwh_e"):
            df_c[col] = (
                pd.to_numeric(fc_all[col], errors="coerce").round(3)
                if col in fc_all.columns
                else np.nan
            )

        df_c["residual_load_gwh_e"] = (
            df_c["load_gwh_e"]
            - df_c["wind_gwh_e"].fillna(0.0)
            - df_c["solar_gwh_e"].fillna(0.0)
        ).where(df_c["load_gwh_e"].notna()).round(3)

        df_c["fr_nuclear_outage_mw"] = (
            _concat_series(parts["nuc_out"]).round(1) if country == "FR" else np.nan
        )

        if parts["hydro"]:
            h_all = pd.concat(parts["hydro"])
            h_all = h_all[~h_all.index.duplicated(keep="last")].sort_index()
            h_daily = h_all.reindex(h_all.index.union(idx)).ffill().reindex(idx)
            df_c["hydro_fill_gwh"] = h_daily.round(2)
        else:
            df_c["hydro_fill_gwh"] = np.nan

        # Keep only rows that have at least one non-null fundamental value
        value_cols = [c for c in POWER_SILVER_COLUMNS if c not in ("Date", "country")]
        df_c = df_c.dropna(subset=value_cols, how="all")
        if not df_c.empty:
            df_c = df_c.reset_index()
            df_c["country"] = country
            country_frames.append(df_c[POWER_SILVER_COLUMNS])

    tables_written: list[str] = []
    rows_fetched = 0

    if country_frames:
        new_power = pd.concat(country_frames, ignore_index=True)
        rows_fetched = len(new_power)
        upsert_parquet(
            store,
            "silver",
            "power_fundamentals_daily",
            new_power,
            key_cols=["Date", "country"],
            date_cols=["Date"],
            sort_cols=["Date", "country"],
        )
        tables_written.append("silver/power_fundamentals_daily")

        # Write Bronze entsoe_generation_nl & fill missing GasToPower in ttf_demand_raw
        nl_df = new_power[new_power["country"] == "NL"][NL_GEN_BRONZE_COLUMNS].copy()
        if not nl_df.empty:
            upsert_parquet(
                store,
                "bronze",
                "entsoe_generation_nl",
                nl_df,
                key_cols=["Date"],
                date_cols=["Date"],
                sort_cols=["Date"],
            )
            tables_written.append("bronze/entsoe_generation_nl")

            # Backfill missing GasToPower only (overwrite_existing=False protects metered ENTSO-G)
            chp_raw = points_cfg.get("chp_g2p_monthly_efficiency", {})
            chp_factors = {int(k): float(v) for k, v in chp_raw.items()}
            nl_valid = nl_df.dropna(subset=["gas_gwh_e"]).copy()
            if not nl_valid.empty and chp_factors:
                eff = pd.to_datetime(nl_valid["Date"]).dt.month.map(
                    lambda m: chp_factors.get(int(m), 0.509)
                )
                g2p_est = (
                    nl_valid["gas_gwh_e"].to_numpy(dtype=float) / eff.to_numpy(dtype=float)
                ).round(2)
                dem_fallback = pd.DataFrame(
                    {
                        "Date": nl_valid["Date"],
                        "GasToPower": g2p_est,
                        "GasToPower_source": "estimated",
                    }
                )
                upsert_columns_by_date(
                    store,
                    "bronze",
                    "ttf_demand_raw",
                    dem_fallback,
                    date_col="Date",
                    overwrite_existing=False,
                )
                tables_written.append("bronze/ttf_demand_raw")

    return {
        "status": "ok" if not warnings_list else "partial",
        "window": [start_date, end_date],
        "rows_fetched": rows_fetched,
        "tables_written": tables_written,
        "warnings": warnings_list,
    }
