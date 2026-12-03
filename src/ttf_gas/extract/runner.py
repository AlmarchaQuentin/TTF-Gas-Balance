"""Orchestration runner and shared Bronze seeding / Parquet upsert helpers for Wave 2 feeds."""

from __future__ import annotations

import logging
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pandas as pd

from ttf_gas.config import Settings, load_sources_config
from ttf_gas.http import AuthenticationError
from ttf_gas.storage.medallion import MedallionStore

logger = logging.getLogger(__name__)

# Canonical source aliases accepted by `--sources`
SOURCE_ALIASES: dict[str, str] = {
    "gie": "gie",
    "agsi": "gie",
    "alsi": "gie",
    "entsoe": "entsoe",
    "power": "entsoe",
    "entsog": "entsog",
    "flows": "entsog",
    "weather": "weather",
    "open_meteo": "weather",
    "meteo": "weather",
    "macro_prices": "macro_prices",
    "prices": "macro_prices",
    "macro": "macro_prices",
    "outages": "outages",
    "remit": "outages",
    "gassco": "outages",
    "optional_us": "optional_us",
    "us": "optional_us",
    "eia": "optional_us",
    "fred": "optional_us",
}

DEFAULT_SOURCE_ORDER: tuple[str, ...] = (
    "gie",
    "entsoe",
    "entsog",
    "weather",
    "macro_prices",
    "outages",
    "optional_us",
)


def normalize_date_series(series: pd.Series) -> pd.Series:
    """Parse a date/timestamp Series into tz-naive normalized midnight ``datetime64[ns]``."""
    parsed = pd.to_datetime(series, errors="coerce")
    if getattr(parsed.dt, "tz", None) is not None:
        parsed = parsed.dt.tz_localize(None)
    return parsed.dt.normalize()


def upsert_parquet(
    store: MedallionStore,
    layer: str,
    table_name: str,
    new_df: pd.DataFrame,
    *,
    key_cols: list[str],
    date_cols: list[str] | None = None,
    sort_cols: list[str] | None = None,
) -> pd.DataFrame:
    """Append ``new_df`` to an existing Parquet table, deduplicating on ``key_cols`` (keep last).

    If ``new_df`` is empty and an existing table is present, returns the existing table untouched.
    """
    existing = store.read(layer, table_name) if store.exists(layer, table_name) else pd.DataFrame()
    if new_df is None or new_df.empty:
        return existing

    frames = [df for df in (existing, new_df) if not df.empty]
    combined = pd.concat(frames, ignore_index=True)

    for col in date_cols or []:
        if col in combined.columns:
            combined[col] = normalize_date_series(combined[col])

    valid_keys = [c for c in key_cols if c in combined.columns]
    if valid_keys:
        combined = combined.dropna(subset=valid_keys, how="all")
        combined = combined.drop_duplicates(subset=valid_keys, keep="last")

    order_cols = [c for c in (sort_cols or key_cols) if c in combined.columns]
    if order_cols:
        combined = combined.sort_values(order_cols, kind="mergesort")

    combined = combined.reset_index(drop=True)
    store.write(combined, layer, table_name)
    return combined


def upsert_columns_by_date(
    store: MedallionStore,
    layer: str,
    table_name: str,
    update_df: pd.DataFrame,
    *,
    date_col: str = "Date",
    overwrite_existing: bool = True,
) -> pd.DataFrame:
    """Merge selected columns from ``update_df`` into a date-keyed Bronze/Silver Parquet table.

    Unlike row-replacement, this preserves all other columns on overlapping dates and never
    drops historical rows outside the update window.
    """
    existing = store.read(layer, table_name) if store.exists(layer, table_name) else pd.DataFrame()
    if update_df is None or update_df.empty:
        return existing

    upd = update_df.copy()
    if date_col not in upd.columns:
        upd = upd.reset_index()
        if date_col not in upd.columns:
            upd = upd.rename(columns={upd.columns[0]: date_col})
    upd[date_col] = normalize_date_series(upd[date_col])
    upd = upd.dropna(subset=[date_col]).drop_duplicates(subset=[date_col], keep="last")
    upd = upd.set_index(date_col).sort_index()

    if existing.empty:
        merged = upd.reset_index()
        store.write(merged, layer, table_name)
        return merged

    base = existing.copy()
    if date_col not in base.columns:
        base = base.reset_index()
        if date_col not in base.columns:
            base = base.rename(columns={base.columns[0]: date_col})
    base[date_col] = normalize_date_series(base[date_col])
    base = base.dropna(subset=[date_col]).drop_duplicates(subset=[date_col], keep="last")
    base = base.set_index(date_col).sort_index()

    union_idx = base.index.union(upd.index).sort_values()
    base = base.reindex(union_idx)

    for col in upd.columns:
        if col not in base.columns:
            base[col] = pd.NA
        col_upd = upd[col].reindex(union_idx)
        if overwrite_existing:
            # Update where new data has non-null values (preserves historical nulls/values outside)
            mask = col_upd.notna()
            if mask.any():
                # Ensure compatible dtype before assignment
                is_str_col = (
                    base[col].dtype == object
                    or col_upd.dtype == object
                    or pd.api.types.is_string_dtype(col_upd.dtype)
                )
                if is_str_col:
                    base[col] = base[col].astype("object")
                    base.loc[mask, col] = col_upd.loc[mask].astype("object")
                else:
                    base[col] = pd.to_numeric(base[col], errors="coerce")
                    base.loc[mask, col] = pd.to_numeric(col_upd.loc[mask], errors="coerce")
        else:
            base[col] = base[col].combine_first(col_upd)

    merged = base.reset_index().sort_values(date_col).reset_index(drop=True)
    store.write(merged, layer, table_name)
    return merged


def seed_bronze_from_legacy_csvs(
    settings: Settings,
    store: MedallionStore | None = None,
) -> dict[str, Any]:
    """Seed missing Bronze Parquet tables from existing repository legacy CSVs.

    Prevents a slow 5-year re-download on first run and preserves the full 2011/2016-2026
    baseline before incremental live API updates are appended.
    """
    medallion = store if store is not None else MedallionStore(settings.data_dir)  # type: ignore[arg-type]
    root: Path = settings.project_root

    legacy_specs: list[tuple[str, Path, str, list[str]]] = [
        (
            "ttf_supply_raw",
            root / "pipeline" / "extraction" / "supply" / "ttf_supply_daily.csv",
            "Date",
            ["Date"],
        ),
        (
            "ttf_demand_raw",
            root / "pipeline" / "extraction" / "demand" / "ttf_demand_daily.csv",
            "Date",
            ["Date"],
        ),
        (
            "ttf_storage_raw",
            root / "pipeline" / "extraction" / "storage" / "ttf_storage_daily.csv",
            "Date",
            ["Date"],
        ),
        (
            "ttf_curve_raw",
            root / "Gas Prices" / "db" / "ttf_curve_daily.csv",
            "trade_date",
            ["trade_date"],
        ),
        (
            "entsog_physical_flows",
            root / "pipeline" / "extraction" / "raw" / "entsog_physical_flows.csv",
            "gas_day",
            ["gas_day", "operator", "point", "direction"],
        ),
    ]

    seeded: dict[str, dict[str, Any]] = {}
    for table_name, csv_path, date_col, key_cols in legacy_specs:
        if medallion.exists("bronze", table_name):
            seeded[table_name] = {
                "status": "exists",
                "path": str(medallion.path_for("bronze", table_name)),
            }
            continue
        if not csv_path.is_file():
            seeded[table_name] = {"status": "missing_legacy_csv", "source": str(csv_path)}
            continue

        df = pd.read_csv(csv_path)
        if date_col in df.columns:
            df[date_col] = normalize_date_series(df[date_col])
        if table_name == "ttf_curve_raw" and "price_source" not in df.columns:
            df["price_source"] = "bloomberg"

        valid_keys = [c for c in key_cols if c in df.columns]
        if valid_keys:
            df = df.drop_duplicates(subset=valid_keys, keep="last")
        if date_col in df.columns:
            df = df.sort_values(date_col, kind="mergesort")
        df = df.reset_index(drop=True)

        out_path = medallion.write(df, "bronze", table_name)
        logger.info("Seeded Bronze %s from legacy CSV (%d rows)", table_name, len(df))
        seeded[table_name] = {
            "status": "seeded",
            "rows": len(df),
            "source": str(csv_path),
            "path": str(out_path),
        }

    return seeded


def resolve_sources(sources: list[str] | None) -> list[str]:
    """Normalize and deduplicate requested source names, preserving canonical order."""
    if not sources:
        return list(DEFAULT_SOURCE_ORDER)

    resolved: list[str] = []
    for raw in sources:
        key = raw.strip().lower().replace("-", "_")
        if not key:
            continue
        if key not in SOURCE_ALIASES:
            valid = sorted(set(SOURCE_ALIASES.values()))
            raise ValueError(f"Unknown extraction source {raw!r}. Valid sources: {valid}")
        canonical = SOURCE_ALIASES[key]
        if canonical not in resolved:
            resolved.append(canonical)
    return resolved


def run_extract(
    settings: Settings,
    incremental: bool = True,
    sources: list[str] | None = None,
) -> dict[str, dict[str, Any]]:
    """Run Bronze/Silver data extraction across configured feeds with per-feed fault isolation.

    Parameters
    ----------
    settings:
        Loaded :class:`ttf_gas.config.Settings` instance.
    incremental:
        When ``True`` (default), fetches ``[max_date - 7d, yesterday]`` windows;
        when ``False``, performs full historical backfill.
    sources:
        Optional list of source names (e.g. ``["entsog", "gie", "weather"]``).
        Defaults to all configured feeds.

    Returns
    -------
    dict[str, dict[str, Any]]
        Per-feed structured extraction summary (status, rows, tables written, warnings).
    """
    from ttf_gas.extract.entsoe import extract_entsoe
    from ttf_gas.extract.entsog import extract_entsog
    from ttf_gas.extract.gie import extract_gie
    from ttf_gas.extract.macro_prices import extract_macro_prices
    from ttf_gas.extract.optional_us import extract_optional_us
    from ttf_gas.extract.outages import extract_outages
    from ttf_gas.extract.weather import extract_weather

    store = MedallionStore(settings.data_dir)  # type: ignore[arg-type]
    sources_cfg = load_sources_config(settings.config_dir)
    lookback_days = int(sources_cfg.get("incremental", {}).get("lookback_days", 7))

    results: dict[str, dict[str, Any]] = {}
    results["seed_legacy"] = {
        "status": "ok",
        "tables": seed_bronze_from_legacy_csvs(settings, store=store),
    }

    dispatch: dict[str, Callable[..., dict[str, Any]]] = {
        "gie": extract_gie,
        "entsoe": extract_entsoe,
        "entsog": extract_entsog,
        "weather": extract_weather,
        "macro_prices": extract_macro_prices,
        "outages": extract_outages,
        "optional_us": extract_optional_us,
    }

    selected = resolve_sources(sources)
    for name in selected:
        fn = dispatch[name]
        try:
            res = fn(
                settings=settings,
                store=store,
                incremental=incremental,
                lookback_days=lookback_days,
            )
            results[name] = res
            logger.info(
                "Feed '%s' finished with status=%s (rows=%s)",
                name,
                res.get("status", "ok"),
                res.get("rows_fetched", 0),
            )
        except AuthenticationError as exc:
            logger.warning(
                "Feed '%s' failed authentication (HTTP %s): %s — skipping cleanly.",
                name,
                exc.status_code,
                exc,
            )
            results[name] = {
                "status": "auth_error",
                "status_code": exc.status_code,
                "rows_fetched": 0,
                "tables_written": [],
                "message": str(exc),
            }
        except Exception as exc:
            logger.warning("Feed '%s' encountered an error: %s — continuing.", name, exc)
            results[name] = {
                "status": "error",
                "rows_fetched": 0,
                "tables_written": [],
                "message": str(exc),
            }

    return results
