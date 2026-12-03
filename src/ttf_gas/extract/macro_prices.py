"""Macro FX, Carbon (EEX EUA), ACER LNG, Coal proxy, and yfinance live continuity extractors.

Strict $0 / 2026 rules:
- ECB Data Portal CSV for daily EUR/USD.
- EEX Primary Market EUA Auction `.xlsx` for daily `eua_eur_t` (graceful fallback to `CFI=F`).
- ACER EU LNG Benchmark free CSV for `acer_lng_des_eur_mwh` (graceful fallback if URL shifts).
- World Bank Pink Sheet coal proxy for `coal_api2_usd_t` (graceful fallback if unreachable).
- `yfinance` live continuity (`TTF=F`, `NG=F`, `BZ=F`, `CFI=F`) extending `ttf_curve_raw.parquet`
  strictly beyond the last Bloomberg historical date with `price_source="yfinance"` (never
  overwriting Bloomberg history). No deprecated `KEUA` or `AISStream.io`.
"""

from __future__ import annotations

import io
import logging
from typing import Any

import numpy as np
import pandas as pd

from ttf_gas.config import Settings, load_sources_config
from ttf_gas.extract.runner import normalize_date_series, upsert_columns_by_date, upsert_parquet
from ttf_gas.http import compute_incremental_window, get_with_retry
from ttf_gas.storage.medallion import MedallionStore

logger = logging.getLogger(__name__)

ECB_EURUSD_URL = "https://data-api.ecb.europa.eu/service/data/EXR/D.USD.EUR.SP0.A"
EEX_ARCHIVE_URL_TEMPLATE = (
    "https://www.eex.com/fileadmin/EEX/Downloads/EUA_Primary_Auction_Spot/"
    "Archive_Reports/emission-spot-primary-market-auction-report-{year}-data.xlsx"
)
EEX_CURRENT_URL_TEMPLATE = (
    "https://www.eex.com/fileadmin/EEX/Downloads/EUA_Primary_Auction_Spot/"
    "emission-spot-primary-market-auction-report-{year}-data.xlsx"
)
ACER_LNG_URLS: tuple[str, ...] = (
    "https://www.acer.europa.eu/sites/default/files/documents/en/Gas/LNG_Price_Assessment/ACER_LNG_price_assessment.csv",
    "https://data.europa.eu/api/hub/repo/distributions/acer-lng-price-assessment.csv",
)
WORLDBANK_PINK_SHEET_URL = (
    "https://thedocs.worldbank.org/en/doc/"
    "5d903e848db1d1b83e0ec8f744e55570-0350012021/related/CMO-Historical-Data-Monthly.xlsx"
)

YFINANCE_TICKERS: dict[str, str] = {
    "ttf_front_eur_mwh": "TTF=F",
    "henry_hub_usd_mmbtu": "NG=F",
    "brent_usd_bbl": "BZ=F",
    "eua_cfi_eur_t": "CFI=F",
    "eurusd_yf": "EURUSD=X",
}

CROSS_COMMODITY_COLUMNS = [
    "Date",
    "ttf_front_eur_mwh",
    "henry_hub_usd_mmbtu",
    "brent_usd_bbl",
    "eua_eur_t",
    "eurusd",
    "acer_lng_des_eur_mwh",
    "coal_api2_usd_t",
]


def parse_ecb_eurusd_csv(csv_text: str) -> pd.DataFrame:
    """Parse ECB SDMX CSV response into ``(Date, eurusd)``."""
    if not csv_text or not csv_text.strip():
        return pd.DataFrame(columns=["Date", "eurusd"])
    df = pd.read_csv(io.StringIO(csv_text))
    if "TIME_PERIOD" not in df.columns or "OBS_VALUE" not in df.columns:
        return pd.DataFrame(columns=["Date", "eurusd"])
    out = pd.DataFrame(
        {
            "Date": normalize_date_series(df["TIME_PERIOD"]),
            "eurusd": pd.to_numeric(df["OBS_VALUE"], errors="coerce"),
        }
    )
    out = out.dropna(subset=["Date", "eurusd"]).drop_duplicates(subset=["Date"], keep="last")
    out["eurusd"] = out["eurusd"].round(5)
    return out.sort_values("Date").reset_index(drop=True)


def fetch_ecb_eurusd(
    start_date: str,
    end_date: str,
    *,
    timeout: float = 45.0,
) -> pd.DataFrame:
    """Fetch daily ECB EUR/USD reference exchange rates."""
    resp = get_with_retry(
        ECB_EURUSD_URL,
        params={
            "format": "csvdata",
            "startPeriod": start_date,
            "endPeriod": end_date,
        },
        timeout=timeout,
    )
    if resp.status_code != 200:
        return pd.DataFrame(columns=["Date", "eurusd"])
    return parse_ecb_eurusd_csv(resp.text)


def parse_eex_eua_excel(content: bytes) -> pd.DataFrame:
    """Parse an EEX EUA primary market auction report ``.xlsx`` into ``(Date, eua_eur_t)``."""
    if not content:
        return pd.DataFrame(columns=["Date", "eua_eur_t"])

    xl = pd.ExcelFile(io.BytesIO(content), engine="openpyxl")
    frames: list[pd.DataFrame] = []
    for sheet in xl.sheet_names:
        raw = xl.parse(sheet, header=None)
        if raw.empty:
            continue
        # Locate header row containing 'Date' and 'Auction Price'
        header_idx: int | None = None
        for i in range(min(25, len(raw))):
            row_vals = [str(v).strip().lower() for v in raw.iloc[i].tolist()]
            if any("date" in v for v in row_vals) and any(
                "auction price" in v or "eur/tco2" in v or "price" in v for v in row_vals
            ):
                header_idx = i
                break
        if header_idx is None:
            continue

        df = xl.parse(sheet, header=header_idx)
        df.columns = [str(c).strip() for c in df.columns]
        date_col = next((c for c in df.columns if "date" in c.lower()), None)
        price_col = next(
            (
                c
                for c in df.columns
                if ("auction price" in c.lower() and "eur" in c.lower())
                or "auction price" in c.lower()
                or "eur/t" in c.lower()
            ),
            None,
        )
        if not date_col or not price_col:
            continue

        sub = pd.DataFrame(
            {
                "Date": normalize_date_series(df[date_col]),
                "eua_eur_t": pd.to_numeric(df[price_col], errors="coerce"),
            }
        ).dropna(subset=["Date", "eua_eur_t"])
        sub = sub[sub["eua_eur_t"] > 0]
        if not sub.empty:
            frames.append(sub)

    if not frames:
        return pd.DataFrame(columns=["Date", "eua_eur_t"])
    combined = pd.concat(frames, ignore_index=True)
    # Multiple auctions on the same day -> daily mean clearing price
    daily = combined.groupby("Date", as_index=False)["eua_eur_t"].mean()
    daily["eua_eur_t"] = daily["eua_eur_t"].round(3)
    return daily.sort_values("Date").reset_index(drop=True)


def fetch_eex_eua_auction(
    years: list[int],
    *,
    timeout: float = 60.0,
) -> pd.DataFrame:
    """Fetch EEX Primary Market EUA Auction prices across given calendar years."""
    frames: list[pd.DataFrame] = []
    for yr in sorted(set(years)):
        parsed = pd.DataFrame()
        for tmpl in (EEX_CURRENT_URL_TEMPLATE, EEX_ARCHIVE_URL_TEMPLATE):
            url = tmpl.format(year=yr)
            try:
                resp = get_with_retry(url, timeout=timeout, max_attempts=3)
                if resp.status_code == 200 and getattr(resp, "content", b""):
                    parsed = parse_eex_eua_excel(resp.content)
                    if not parsed.empty:
                        break
            except Exception as exc:
                logger.debug("EEX EUA auction download skipped (%s): %s", url, exc)
        if not parsed.empty:
            frames.append(parsed)
    if not frames:
        return pd.DataFrame(columns=["Date", "eua_eur_t"])
    out = pd.concat(frames, ignore_index=True).drop_duplicates(subset=["Date"], keep="last")
    return out.sort_values("Date").reset_index(drop=True)


def parse_acer_lng_csv(csv_text: str) -> pd.DataFrame:
    """Parse an ACER EU LNG price assessment CSV into ``(Date, acer_lng_des_eur_mwh)``."""
    if not csv_text or not csv_text.strip():
        return pd.DataFrame(columns=["Date", "acer_lng_des_eur_mwh"])

    sep = ";" if csv_text.splitlines()[0].count(";") > csv_text.splitlines()[0].count(",") else ","
    df = pd.read_csv(io.StringIO(csv_text), sep=sep)
    if df.empty:
        return pd.DataFrame(columns=["Date", "acer_lng_des_eur_mwh"])

    cols_lower = {c: str(c).strip().lower() for c in df.columns}
    date_col = next(
        (c for c, lc in cols_lower.items() if "date" in lc or "day" in lc or "period" in lc),
        None,
    )
    price_col = next(
        (
            c
            for c, lc in cols_lower.items()
            if ("eur/mwh" in lc or "benchmark" in lc or "assessment" in lc or "price" in lc)
            and "usd" not in lc
        ),
        None,
    )
    if not date_col or not price_col:
        return pd.DataFrame(columns=["Date", "acer_lng_des_eur_mwh"])

    out = pd.DataFrame(
        {
            "Date": normalize_date_series(df[date_col]),
            "acer_lng_des_eur_mwh": pd.to_numeric(df[price_col], errors="coerce"),
        }
    ).dropna(subset=["Date", "acer_lng_des_eur_mwh"])
    out = out[out["acer_lng_des_eur_mwh"] > 0]
    out = out.drop_duplicates(subset=["Date"], keep="last").sort_values("Date")
    out["acer_lng_des_eur_mwh"] = out["acer_lng_des_eur_mwh"].round(3)
    return out.reset_index(drop=True)


def fetch_acer_lng_benchmark(*, timeout: float = 45.0) -> pd.DataFrame:
    """Fetch ACER EU LNG DES benchmark CSV with graceful fallback if URL shifts."""
    for url in ACER_LNG_URLS:
        try:
            resp = get_with_retry(url, timeout=timeout, max_attempts=3)
            if resp.status_code == 200 and getattr(resp, "text", ""):
                parsed = parse_acer_lng_csv(resp.text)
                if not parsed.empty:
                    return parsed
        except Exception as exc:
            logger.debug("ACER LNG URL unavailable (%s): %s", url, exc)
    return pd.DataFrame(columns=["Date", "acer_lng_des_eur_mwh"])


def parse_worldbank_coal_excel(content: bytes) -> pd.DataFrame:
    """Parse World Bank CMO Pink Sheet monthly Excel for thermal coal USD/t proxy."""
    if not content:
        return pd.DataFrame(columns=["Date", "coal_api2_usd_t"])

    xl = pd.ExcelFile(io.BytesIO(content), engine="openpyxl")
    sheet = next((s for s in xl.sheet_names if "monthly" in s.lower()), xl.sheet_names[0])
    raw = xl.parse(sheet, header=None)
    header_idx: int | None = None
    for i in range(min(15, len(raw))):
        vals = [str(v).lower() for v in raw.iloc[i].tolist()]
        if any("coal" in v for v in vals):
            header_idx = i
            break
    if header_idx is None:
        return pd.DataFrame(columns=["Date", "coal_api2_usd_t"])

    df = xl.parse(sheet, header=header_idx)
    first_col = df.columns[0]
    coal_col = next(
        (
            c
            for c in df.columns
            if "coal" in str(c).lower()
            and ("south african" in str(c).lower() or "australian" in str(c).lower())
        ),
        next((c for c in df.columns if "coal" in str(c).lower()), None),
    )
    if coal_col is None:
        return pd.DataFrame(columns=["Date", "coal_api2_usd_t"])

    # World Bank months formatted like '2025M01'
    dates = pd.to_datetime(
        df[first_col].astype(str).str.strip().str.replace("M", "-", regex=False) + "-01",
        errors="coerce",
    )
    out = pd.DataFrame(
        {
            "Date": dates,
            "coal_api2_usd_t": pd.to_numeric(df[coal_col], errors="coerce"),
        }
    ).dropna(subset=["Date", "coal_api2_usd_t"])
    out = out[out["coal_api2_usd_t"] > 0].drop_duplicates(subset=["Date"], keep="last")
    if out.empty:
        return pd.DataFrame(columns=["Date", "coal_api2_usd_t"])

    out = out.set_index("Date").sort_index()
    end_dt = pd.Timestamp.now(tz="Europe/Amsterdam").normalize().tz_localize(None)
    daily_idx = pd.date_range(out.index.min(), max(out.index.max(), end_dt), freq="D", name="Date")
    daily = out.reindex(daily_idx).ffill().reset_index()
    daily["coal_api2_usd_t"] = daily["coal_api2_usd_t"].round(2)
    return daily


def fetch_worldbank_coal(*, timeout: float = 60.0) -> pd.DataFrame:
    """Fetch World Bank Pink Sheet coal USD/t proxy with graceful fallback."""
    try:
        resp = get_with_retry(WORLDBANK_PINK_SHEET_URL, timeout=timeout, max_attempts=3)
        if resp.status_code == 200 and getattr(resp, "content", b""):
            return parse_worldbank_coal_excel(resp.content)
    except Exception as exc:
        logger.debug("World Bank Pink Sheet coal unavailable: %s", exc)
    return pd.DataFrame(columns=["Date", "coal_api2_usd_t"])


def fetch_yfinance_commodities(
    start_date: str,
    end_date: str,
    *,
    tickers: dict[str, str] | None = None,
) -> pd.DataFrame:
    """Fetch daily closes for TTF=F, NG=F, BZ=F, CFI=F, EURUSD=X via yfinance."""
    import yfinance as yf

    ticker_map = tickers or YFINANCE_TICKERS
    end_exclusive = (pd.Timestamp(end_date) + pd.Timedelta(days=1)).strftime("%Y-%m-%d")

    series_map: dict[str, pd.Series] = {}
    for col_name, symbol in ticker_map.items():
        try:
            hist = yf.Ticker(symbol).history(
                start=start_date,
                end=end_exclusive,
                interval="1d",
                auto_adjust=False,
            )
            if hist is None or hist.empty or "Close" not in hist.columns:
                continue
            close = pd.to_numeric(hist["Close"], errors="coerce").dropna()
            close = close[close > 0]
            if close.empty:
                continue
            idx = normalize_date_series(pd.Series(close.index))
            s = pd.Series(close.to_numpy(dtype=float), index=pd.DatetimeIndex(idx, name="Date"))
            s = s[~s.index.duplicated(keep="last")].sort_index()
            series_map[col_name] = s
        except Exception as exc:
            logger.debug("yfinance ticker %s unavailable: %s", symbol, exc)

    if not series_map:
        return pd.DataFrame(columns=["Date", *ticker_map.keys()])
    df = pd.DataFrame(series_map).sort_index().reset_index()
    return df


def extend_ttf_curve_with_yfinance(
    store: MedallionStore,
    ttf_front_df: pd.DataFrame,
) -> int:
    """Append live ``TTF=F`` M1 closes strictly after the last Bloomberg trade_date.

    NEVER overwrites Bloomberg historical rows (all rows where ``price_source != 'yfinance'``).
    """
    if ttf_front_df is None or ttf_front_df.empty:
        return 0
    if not {"Date", "ttf_front_eur_mwh"}.issubset(ttf_front_df.columns):
        return 0

    live = ttf_front_df[["Date", "ttf_front_eur_mwh"]].dropna().copy()
    live["trade_date"] = normalize_date_series(live["Date"])
    live["M1"] = pd.to_numeric(live["ttf_front_eur_mwh"], errors="coerce")
    live = live[live["M1"] > 0].drop_duplicates(subset=["trade_date"], keep="last")
    if live.empty:
        return 0

    if store.exists("bronze", "ttf_curve_raw"):
        curve = store.read("bronze", "ttf_curve_raw").copy()
        curve["trade_date"] = normalize_date_series(curve["trade_date"])
        if "price_source" not in curve.columns:
            curve["price_source"] = "bloomberg"

        bbg_rows = curve[curve["price_source"].astype(str).str.lower() != "yfinance"]
        max_bbg_date = bbg_rows["trade_date"].max() if not bbg_rows.empty else pd.Timestamp.min
        append_live = live[live["trade_date"] > max_bbg_date].copy()
        if append_live.empty:
            return 0

        new_rows = pd.DataFrame(
            {
                "trade_date": append_live["trade_date"],
                "M1": append_live["M1"].round(3),
                "price_source": "yfinance",
            }
        )
        # Preserve all existing columns; drop prior yfinance rows on dates being refreshed
        keep_existing = curve[
            (curve["price_source"].astype(str).str.lower() != "yfinance")
            | (~curve["trade_date"].isin(new_rows["trade_date"]))
        ]
        combined = pd.concat([keep_existing, new_rows], ignore_index=True)
        combined = combined.sort_values("trade_date", kind="mergesort").reset_index(drop=True)
        store.write(combined, "bronze", "ttf_curve_raw")
        return len(new_rows)

    # No existing curve table yet: create minimal yfinance-only table
    minimal = pd.DataFrame(
        {
            "trade_date": live["trade_date"],
            "M1": live["M1"].round(3),
            "price_source": "yfinance",
        }
    ).sort_values("trade_date")
    store.write(minimal.reset_index(drop=True), "bronze", "ttf_curve_raw")
    return len(minimal)


def extract_macro_prices(
    settings: Settings,
    store: MedallionStore,
    *,
    incremental: bool = True,
    lookback_days: int = 7,
) -> dict[str, Any]:
    """Run Tier 1/2 macro FX, carbon, LNG, coal, and yfinance live continuity extractors."""
    sources_cfg = load_sources_config(settings.config_dir)
    default_start = str(sources_cfg.get("incremental", {}).get("default_start", "2016-01-01"))
    tz = str(sources_cfg.get("timezone", "Europe/Amsterdam"))

    existing_silver = (
        store.read("silver", "cross_commodity_daily")
        if store.exists("silver", "cross_commodity_daily")
        else None
    )
    start_date, end_date = compute_incremental_window(
        existing_silver if incremental else None,
        date_col="Date",
        lookback_days=lookback_days,
        default_start=default_start,
        tz=tz,
    )

    warnings_list: list[str] = []
    tables_written: list[str] = []

    # 1. ECB EUR/USD
    ecb_df = pd.DataFrame(columns=["Date", "eurusd"])
    try:
        ecb_df = fetch_ecb_eurusd(start_date, end_date)
    except Exception as exc:
        warnings_list.append(f"ECB EUR/USD error: {exc}")

    # 2. EEX EUA Primary Auction .xlsx
    cur_year = pd.Timestamp(end_date).year
    eex_years = (
        [cur_year - 1, cur_year]
        if incremental
        else list(range(max(2016, pd.Timestamp(start_date).year), cur_year + 1))
    )
    eex_df = pd.DataFrame(columns=["Date", "eua_eur_t"])
    try:
        eex_df = fetch_eex_eua_auction(eex_years)
    except Exception as exc:
        warnings_list.append(f"EEX EUA auction error: {exc}")

    # 3. ACER EU LNG Benchmark CSV
    acer_df = pd.DataFrame(columns=["Date", "acer_lng_des_eur_mwh"])
    try:
        acer_df = fetch_acer_lng_benchmark()
    except Exception as exc:
        warnings_list.append(f"ACER LNG benchmark unavailable: {exc}")

    # 4. World Bank Pink Sheet coal proxy
    coal_df = pd.DataFrame(columns=["Date", "coal_api2_usd_t"])
    try:
        coal_df = fetch_worldbank_coal()
    except Exception as exc:
        warnings_list.append(f"World Bank coal proxy unavailable: {exc}")

    # 5. yfinance Live Continuity (TTF=F, NG=F, BZ=F, CFI=F, EURUSD=X)
    yf_df = pd.DataFrame()
    try:
        # Ensure yfinance window covers since at least last Bloomberg curve date for continuity
        yf_start = start_date
        if store.exists("bronze", "ttf_curve_raw"):
            curve = store.read("bronze", "ttf_curve_raw")
            if "trade_date" in curve.columns and not curve.empty:
                max_curve = pd.Timestamp(pd.to_datetime(curve["trade_date"]).max())
                curve_start = (max_curve - pd.Timedelta(days=lookback_days)).strftime("%Y-%m-%d")
                yf_start = min(yf_start, curve_start)
        yf_df = fetch_yfinance_commodities(yf_start, end_date)
    except Exception as exc:
        warnings_list.append(f"yfinance error: {exc}")

    # Combine all available series on union of Dates
    frames_by_date: list[pd.DataFrame] = []
    for df_part in (ecb_df, eex_df, acer_df, coal_df, yf_df):
        if df_part is not None and not df_part.empty and "Date" in df_part.columns:
            part = df_part.copy()
            part["Date"] = normalize_date_series(part["Date"])
            part = part.dropna(subset=["Date"]).drop_duplicates(subset=["Date"], keep="last")
            frames_by_date.append(part.set_index("Date"))

    rows_fetched = 0
    curve_extended = 0

    if frames_by_date:
        merged = pd.concat(frames_by_date, axis=1).sort_index()
        # Coalesce EEX EUA with yfinance CFI=F fallback; ECB FX with yfinance EURUSD=X fallback
        eua_eex = (
            pd.to_numeric(merged["eua_eur_t"], errors="coerce")
            if "eua_eur_t" in merged.columns
            else pd.Series(np.nan, index=merged.index)
        )
        eua_cfi = (
            pd.to_numeric(merged["eua_cfi_eur_t"], errors="coerce")
            if "eua_cfi_eur_t" in merged.columns
            else pd.Series(np.nan, index=merged.index)
        )
        eurusd_ecb = (
            pd.to_numeric(merged["eurusd"], errors="coerce")
            if "eurusd" in merged.columns
            else pd.Series(np.nan, index=merged.index)
        )
        eurusd_yf = (
            pd.to_numeric(merged["eurusd_yf"], errors="coerce")
            if "eurusd_yf" in merged.columns
            else pd.Series(np.nan, index=merged.index)
        )

        silver_upd = pd.DataFrame(index=merged.index)
        silver_upd.index.name = "Date"
        silver_upd["ttf_front_eur_mwh"] = (
            pd.to_numeric(merged["ttf_front_eur_mwh"], errors="coerce").round(3)
            if "ttf_front_eur_mwh" in merged.columns
            else np.nan
        )
        silver_upd["henry_hub_usd_mmbtu"] = (
            pd.to_numeric(merged["henry_hub_usd_mmbtu"], errors="coerce").round(4)
            if "henry_hub_usd_mmbtu" in merged.columns
            else np.nan
        )
        silver_upd["brent_usd_bbl"] = (
            pd.to_numeric(merged["brent_usd_bbl"], errors="coerce").round(3)
            if "brent_usd_bbl" in merged.columns
            else np.nan
        )
        silver_upd["eua_eur_t"] = eua_eex.combine_first(eua_cfi).round(3)
        silver_upd["eurusd"] = eurusd_ecb.combine_first(eurusd_yf).round(5)
        silver_upd["acer_lng_des_eur_mwh"] = (
            pd.to_numeric(merged["acer_lng_des_eur_mwh"], errors="coerce").round(3)
            if "acer_lng_des_eur_mwh" in merged.columns
            else np.nan
        )
        silver_upd["coal_api2_usd_t"] = (
            pd.to_numeric(merged["coal_api2_usd_t"], errors="coerce").round(2)
            if "coal_api2_usd_t" in merged.columns
            else np.nan
        )

        silver_upd = silver_upd.dropna(how="all").reset_index()[CROSS_COMMODITY_COLUMNS]
        rows_fetched = len(silver_upd)

        if not silver_upd.empty:
            upsert_columns_by_date(
                store, "silver", "cross_commodity_daily", silver_upd, date_col="Date"
            )
            tables_written.append("silver/cross_commodity_daily")

            # Also persist Bronze prices_external_daily per schema_contract.md
            bronze_ext = silver_upd.rename(
                columns={
                    "Date": "trade_date",
                    "henry_hub_usd_mmbtu": "hh_usd_mmbtu",
                }
            )
            upsert_parquet(
                store,
                "bronze",
                "prices_external_daily",
                bronze_ext,
                key_cols=["trade_date"],
                date_cols=["trade_date"],
                sort_cols=["trade_date"],
            )
            tables_written.append("bronze/prices_external_daily")

            # Extend ttf_curve_raw.parquet beyond Bloomberg history without overwriting it
            curve_extended = extend_ttf_curve_with_yfinance(store, silver_upd)
            if curve_extended > 0:
                tables_written.append("bronze/ttf_curve_raw")

    return {
        "status": "ok" if not warnings_list else "partial",
        "window": [start_date, end_date],
        "rows_fetched": rows_fetched,
        "curve_rows_extended": curve_extended,
        "tables_written": tables_written,
        "warnings": warnings_list,
    }
