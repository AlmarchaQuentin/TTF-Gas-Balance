"""ENTSOG Transparency Platform & NLOG physical flow, nomination, and UMM extractors.

Preserves all verified TTF physical balance rules:
- Virtual points (`VIP*`, `Zone *`) and `Julianadorp` excluded via `classify_entsog_point`.
- 5 DE-connected storages classified as `Storage_DE` (before `DE`).
- 5 NL GTS storages require all 5 points reported (`nunique >= 5`) for `Storage_*_NL_GTS`.
- NLOG monthly onshore/offshore share splits NL production, with carry-forward fallback.
- Monthly CHP G2P efficiency calibration (`0.486..0.535`) used when ENTSO-G Power is absent.
"""

from __future__ import annotations

import io
import logging
from typing import Any

import numpy as np
import pandas as pd

from ttf_gas.config import Settings, load_entsog_points_config, load_sources_config
from ttf_gas.extract.runner import normalize_date_series, upsert_columns_by_date, upsert_parquet
from ttf_gas.http import compute_incremental_window, get_json, get_with_retry
from ttf_gas.storage.medallion import MedallionStore
from ttf_gas.transform.balance import classify_entsog_point

logger = logging.getLogger(__name__)

KWH_TO_GWH = 1e-6
NLOG_MONTHS = ["jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"]

# Receiving TSOs for full Norwegian Continental Shelf (NCS) exit monitoring
NORWEGIAN_EXIT_OPERATORS: dict[str, str] = {
    "DE-TSO-0001": "OGE",
    "DE-TSO-0002": "GUD",
    "DE-TSO-0005": "GASCADE",
    "BE-TSO-0001": "Fluxys_BE",
    "FR-TSO-0003": "GRTgaz",
    "UK-TSO-0001": "NationalGas_UK",
    "NL-TSO-0001": "GTS",
}

NORWEGIAN_CORRIDOR_PATTERNS: dict[str, tuple[str, ...]] = {
    "NO_Dornum": ("Dornum",),
    "NO_Emden": ("Emden (EPT1)", "Emden (NPT)", "Emden"),
    "NO_Zeebrugge": ("Zeebrugge", "ZPT", "Zeepipe"),
    "NO_Dunkerque": ("Dunkerque", "Dunkirk"),
    "NO_Easington": ("Easington", "Langeled"),
}

ENTSOG_FORWARD_COLUMNS = ["Date", "indicator", "corridor", "gwh"]


def _parse_archive_number(value: Any) -> float:
    """Parse 2016-2019 ENTSO-G archive dot-separated numbers (e.g. '93.698.000.500.000')."""
    text = str(value).strip()
    if not text or text.lower() == "nan":
        return float("nan")
    if text.count(".") > 1:
        return float(text.replace(".", "")) / 1e6
    return float(text)


def fetch_entsog_archive_flows(
    base_url: str,
    archive_operators: dict[str, str],
    *,
    timeout: float = 900.0,
) -> pd.DataFrame:
    """Download historical ENTSO-G archive physical flows (2016-2020) for GTS & BBL."""
    payload = get_json(
        f"{base_url}/archives",
        params={"archive_type": 16, "limit": -1},
        timeout=120.0,
    )
    if not isinstance(payload, dict) or not payload.get("archives"):
        return pd.DataFrame(columns=["gas_day", "operator", "point", "direction", "gwh"])

    archive = payload["archives"][0]
    frames: list[pd.DataFrame] = []
    for link in archive.get("links", []):
        if "PhysicalFlow" not in str(link).replace(" ", ""):
            continue
        resp = get_with_retry(
            f"{base_url}/download",
            params={"archive_type": 16, "link": link, "id": archive["id"]},
            timeout=timeout,
        )
        if resp.status_code != 200:
            continue
        try:
            text = resp.content.decode("utf-8-sig")
        except UnicodeDecodeError:
            text = resp.content.decode("cp1252")

        df = pd.read_csv(io.StringIO(text), sep=";", dtype=str)
        df.columns = [c.strip().lower().replace(" ", "_") for c in df.columns]
        if "operator_name" not in df.columns:
            continue
        df = df[df["operator_name"].isin(archive_operators)]
        if df.empty:
            continue

        gas_days = (
            pd.to_datetime(df["period_from"].str.slice(0, 19), utc=True, errors="coerce")
            .dt.tz_convert("Europe/Amsterdam")
            .dt.tz_localize(None)
            .dt.normalize()
        )
        frames.append(
            pd.DataFrame(
                {
                    "gas_day": gas_days,
                    "operator": df["operator_name"].map(archive_operators),
                    "point": df["point_name"].astype(str),
                    "direction": df["direction"].astype(str).str.lower(),
                    "gwh": df["value"].map(_parse_archive_number) * KWH_TO_GWH,
                }
            )
        )

    if not frames:
        return pd.DataFrame(columns=["gas_day", "operator", "point", "direction", "gwh"])
    return pd.concat(frames, ignore_index=True).dropna(subset=["gas_day", "gwh"])


def _iter_date_chunks(
    start_date: str,
    end_date: str,
    chunk_days: int = 15,
) -> list[tuple[str, str]]:
    """Split ``[start_date, end_date]`` into inclusive ``chunk_days`` windows."""
    start_ts = pd.Timestamp(start_date).normalize()
    end_ts = pd.Timestamp(end_date).normalize()
    if start_ts > end_ts:
        return []
    chunks: list[tuple[str, str]] = []
    cur = start_ts
    step = pd.Timedelta(days=max(1, chunk_days) - 1)
    while cur <= end_ts:
        nxt = min(cur + step, end_ts)
        chunks.append((cur.strftime("%Y-%m-%d"), nxt.strftime("%Y-%m-%d")))
        cur = nxt + pd.Timedelta(days=1)
    return chunks


def parse_entsog_operational_records(
    records: list[dict[str, Any]],
    operator_map: dict[str, str],
) -> pd.DataFrame:
    """Normalize raw ENTSO-G ``operationaldatas`` JSON records into standard flow rows."""
    if not records:
        return pd.DataFrame(columns=["gas_day", "operator", "point", "direction", "gwh"])

    df = pd.DataFrame(records)
    if df.empty:
        return pd.DataFrame(columns=["gas_day", "operator", "point", "direction", "gwh"])

    out = pd.DataFrame(
        {
            "gas_day": normalize_date_series(df["periodFrom"].astype(str).str.slice(0, 10)),
            "operator": df["operatorKey"].map(operator_map).fillna(df["operatorKey"].astype(str)),
            "point": df["pointLabel"].astype(str),
            "direction": df["directionKey"].astype(str).str.lower(),
            "gwh": pd.to_numeric(df["value"], errors="coerce") * KWH_TO_GWH,
        }
    )
    return out.dropna(subset=["gas_day", "gwh"]).reset_index(drop=True)


def fetch_entsog_api_flows(
    base_url: str,
    operators: dict[str, str],
    start_date: str,
    end_date: str,
    *,
    indicator: str = "Physical Flow",
    chunk_days: int = 15,
    timeout: float = 120.0,
) -> pd.DataFrame:
    """Fetch daily ENTSO-G operational data for one or more operators in safe date chunks."""
    rows: list[dict[str, Any]] = []
    for chunk_start, chunk_end in _iter_date_chunks(start_date, end_date, chunk_days=chunk_days):
        for op_key in operators:
            payload = get_json(
                f"{base_url}/operationaldatas",
                params={
                    "operatorKey": op_key,
                    "indicator": indicator,
                    "periodType": "day",
                    "timezone": "CET",
                    "from": chunk_start,
                    "to": chunk_end,
                    "limit": -1,
                },
                timeout=timeout,
            )
            if isinstance(payload, dict) and payload.get("operationaldatas"):
                rows.extend(payload["operationaldatas"])
    return parse_entsog_operational_records(rows, operators)


def daily_group_sum(
    flows: pd.DataFrame,
    group: str,
    direction: str,
    operator: str = "GTS",
) -> pd.Series:
    """Sum one point group/direction as a daily Series (GWh/d) indexed by normalized Date.

    Matches legacy ``common.daily_sum`` semantics: between first and last published day for
    the group, days where the operator published data but nothing for this group/direction
    are 0.0; days where the operator published nothing stay missing (NaN).
    """
    if flows.empty:
        return pd.Series(dtype="float64", index=pd.DatetimeIndex([], name="Date"))

    op_mask = flows["operator"] == operator
    grp = flows[(flows["group"] == group) & op_mask]
    if grp.empty:
        return pd.Series(dtype="float64", index=pd.DatetimeIndex([], name="Date"))

    s = grp[grp["direction"] == direction].groupby("gas_day")["gwh"].sum()
    s.index = normalize_date_series(pd.Series(s.index)).values
    s.index.name = "Date"

    published = pd.Series(flows.loc[op_mask, "gas_day"].dropna().unique())
    published = normalize_date_series(published).dropna().sort_values()
    first = pd.Timestamp(grp["gas_day"].min()).normalize()
    last = pd.Timestamp(grp["gas_day"].max()).normalize()
    span = published[published.between(first, last)]
    s = s.reindex(pd.DatetimeIndex(span, name="Date"), fill_value=0.0)
    return s


def fetch_nlog_offshore_share(
    base_url: str,
    *,
    end_year: int,
    timeout: float = 120.0,
) -> pd.Series:
    """Fetch NLOG monthly Dutch gas field production and compute monthly offshore share."""
    import httpx

    with httpx.Client(timeout=timeout) as client:
        fields_resp = client.post(f"{base_url}/field/fields", json={})
        fields_resp.raise_for_status()
        fields = fields_resp.json()

        fig_resp = client.post(
            f"{base_url}/prodfigures/field",
            json={
                "yearStart": 2003,
                "yearEnd": int(end_year),
                "product": "Gas",
                "production": "Produced",
            },
        )
        fig_resp.raise_for_status()
        figures = fig_resp.json()

    if not fields or not figures:
        return pd.Series(dtype="float64")

    land_sea = {f.get("fieldName"): f.get("landSeaCode") for f in fields if isinstance(f, dict)}
    raw = pd.DataFrame(figures)
    avail_months = [m for m in NLOG_MONTHS if m in raw.columns]
    if not avail_months or "name" not in raw.columns or "year" not in raw.columns:
        return pd.Series(dtype="float64")

    melted = raw.melt(
        id_vars=["name", "year"],
        value_vars=avail_months,
        var_name="month",
        value_name="volume",
    )
    melted["volume"] = pd.to_numeric(melted["volume"], errors="coerce").fillna(0.0)
    melted["Month"] = pd.to_datetime(
        melted["year"].astype(str) + "-" + melted["month"].astype(str),
        format="%Y-%b",
        errors="coerce",
    )
    melted["location"] = melted["name"].map(land_sea)
    melted = melted.dropna(subset=["Month", "location"])
    if melted.empty:
        return pd.Series(dtype="float64")

    monthly = melted.pivot_table(index="Month", columns="location", values="volume", aggfunc="sum")
    totals = monthly.sum(axis=1)
    monthly = monthly[totals > 0]
    if "S" not in monthly.columns or monthly.empty:
        return pd.Series(dtype="float64")

    share = (monthly["S"] / monthly.sum(axis=1)).sort_index()
    return share.clip(0.0, 1.0)


def _derive_fallback_offshore_share(
    store: MedallionStore,
    target_dates: pd.DatetimeIndex,
    default_share: float = 0.73,
) -> pd.Series:
    """Derive daily NL offshore production share from existing ``ttf_supply_raw`` carry-forward."""
    if store.exists("bronze", "ttf_supply_raw"):
        sup = store.read("bronze", "ttf_supply_raw")
        if {"Date", "Prod_Offshore", "Prod_Onshore"}.issubset(sup.columns):
            sup = sup.copy()
            sup["Date"] = normalize_date_series(sup["Date"])
            off = pd.to_numeric(sup["Prod_Offshore"], errors="coerce")
            on = pd.to_numeric(sup["Prod_Onshore"], errors="coerce")
            tot = off + on
            valid = tot > 1.0
            if valid.any():
                hist_share = pd.Series(
                    (off[valid] / tot[valid]).values,
                    index=sup.loc[valid, "Date"],
                )
                hist_share = hist_share[~hist_share.index.duplicated(keep="last")].sort_index()
                aligned = hist_share.reindex(hist_share.index.union(target_dates)).ffill().bfill()
                return aligned.reindex(target_dates).fillna(default_share).clip(0.0, 1.0)
    return pd.Series(default_share, index=target_dates, dtype="float64")


def _load_nl_entsoe_gas_elec(store: MedallionStore) -> pd.Series:
    """Load daily NL gas-fired electricity generation (GWh_e) from Bronze/Silver if present."""
    if store.exists("bronze", "entsoe_generation_nl"):
        df = store.read("bronze", "entsoe_generation_nl")
        if {"Date", "gas_gwh_e"}.issubset(df.columns):
            s = pd.Series(
                pd.to_numeric(df["gas_gwh_e"], errors="coerce").values,
                index=normalize_date_series(df["Date"]),
                name="gas_gwh_e",
            )
            return s[~s.index.duplicated(keep="last")].sort_index()
    if store.exists("silver", "power_fundamentals_daily"):
        df = store.read("silver", "power_fundamentals_daily")
        if {"Date", "country", "gas_gwh_e"}.issubset(df.columns):
            nl = df[df["country"] == "NL"]
            s = pd.Series(
                pd.to_numeric(nl["gas_gwh_e"], errors="coerce").values,
                index=normalize_date_series(nl["Date"]),
                name="gas_gwh_e",
            )
            return s[~s.index.duplicated(keep="last")].sort_index()
    return pd.Series(dtype="float64", name="gas_gwh_e")


def rebuild_bronze_tables_from_flows(
    flows_df: pd.DataFrame,
    store: MedallionStore,
    points_cfg: dict[str, Any],
    *,
    offshore_share: pd.Series | None = None,
    update_start_date: str | None = None,
) -> dict[str, int]:
    """Rebuild/update ENTSO-G columns in Bronze supply, demand, and storage tables.

    When ``update_start_date`` is given, only dates ``>= update_start_date`` are upserted so
    earlier seeded history (e.g. 2016-2019) is preserved verbatim.
    """
    if flows_df.empty:
        return {"ttf_supply_raw": 0, "ttf_demand_raw": 0, "ttf_storage_raw": 0}

    work = flows_df.copy()
    work["gas_day"] = normalize_date_series(work["gas_day"])
    work["gwh"] = pd.to_numeric(work["gwh"], errors="coerce")
    work = work.dropna(subset=["gas_day", "gwh"])
    work["group"] = work["point"].map(lambda p: classify_entsog_point(str(p), config=points_cfg))

    # --- Supply ENTSO-G columns ---
    production_nl = daily_group_sum(work, "Production", "entry", operator="GTS")
    green_gas = daily_group_sum(work, "Production_Green", "entry", operator="GTS")

    if not production_nl.empty:
        if offshore_share is not None and not offshore_share.empty:
            full_idx = pd.date_range(
                min(offshore_share.index.min(), production_nl.index.min()),
                max(offshore_share.index.max(), production_nl.index.max()),
                freq="D",
            )
            daily_share = (
                offshore_share.reindex(full_idx).ffill().bfill().reindex(production_nl.index)
            )
        else:
            daily_share = _derive_fallback_offshore_share(store, production_nl.index)

        prod_offshore = production_nl * daily_share
        prod_onshore = production_nl * (1.0 - daily_share) + green_gas.reindex(
            production_nl.index
        ).fillna(0.0)
    else:
        prod_offshore = pd.Series(dtype="float64")
        prod_onshore = pd.Series(dtype="float64")

    supply_upd = pd.DataFrame(
        {
            "Prod_Offshore": prod_offshore,
            "Prod_Onshore": prod_onshore,
            "Import_NO": daily_group_sum(work, "NO", "entry", operator="GTS"),
            "Import_DE": daily_group_sum(work, "DE", "entry", operator="GTS"),
            "Import_BE": daily_group_sum(work, "BE", "entry", operator="GTS"),
            "Import_UK": daily_group_sum(work, "UK", "entry", operator="BBL"),
        }
    ).round(2)
    supply_upd.index.name = "Date"

    # --- Demand ENTSO-G columns + CHP G2P fallback ---
    industrial = daily_group_sum(work, "Industrial", "exit", operator="GTS")
    power_entsog = daily_group_sum(work, "Power", "exit", operator="GTS")
    ind_total_old = daily_group_sum(work, "Industrial_Total", "exit", operator="GTS")
    ind_incl_power = ind_total_old.combine_first(industrial.add(power_entsog, fill_value=np.nan))

    chp_factors_raw = points_cfg.get("chp_g2p_monthly_efficiency", {})
    chp_factors = {int(k): float(v) for k, v in chp_factors_raw.items()}
    nl_elec = _load_nl_entsoe_gas_elec(store)
    if not nl_elec.empty and chp_factors:
        eff = nl_elec.index.month.map(lambda m: chp_factors.get(int(m), 0.509))
        estimated_g2p = pd.Series(nl_elec.values / eff.to_numpy(dtype=float), index=nl_elec.index)
    else:
        estimated_g2p = pd.Series(dtype="float64")

    gas_to_power = power_entsog.combine_first(estimated_g2p)
    g2p_source = (
        power_entsog.reindex(gas_to_power.index)
        .notna()
        .map({True: "metered", False: "estimated"})
        .where(gas_to_power.notna())
    )

    demand_upd = pd.DataFrame(
        {
            "LDZ_Demand": daily_group_sum(work, "LDC", "exit", operator="GTS"),
            "Industrial": industrial,
            "GasToPower": gas_to_power,
            "GasToPower_source": g2p_source,
            "Export_DE": daily_group_sum(work, "DE", "exit", operator="GTS"),
            "Export_BE": daily_group_sum(work, "BE", "exit", operator="GTS"),
            "Export_UK": daily_group_sum(work, "UK", "exit", operator="BBL"),
            "Industrial_incl_Power": ind_incl_power,
        }
    )
    for col in [c for c in demand_upd.columns if c != "GasToPower_source"]:
        demand_upd[col] = pd.to_numeric(demand_upd[col], errors="coerce").round(2)
    demand_upd.index.name = "Date"

    # --- Storage ENTSO-G columns (5 DE-connected + 5 complete NL GTS) ---
    nl_storage_rows = work[work["group"] == "Storage_NL"]
    if not nl_storage_rows.empty:
        nl_counts = nl_storage_rows.groupby("gas_day")["point"].nunique()
        complete_nl_days = pd.DatetimeIndex(nl_counts.index[nl_counts >= 5])
    else:
        complete_nl_days = pd.DatetimeIndex([])

    storage_nl_inj = daily_group_sum(work, "Storage_NL", "exit", operator="GTS")
    storage_nl_with = daily_group_sum(work, "Storage_NL", "entry", operator="GTS")
    storage_nl_inj = storage_nl_inj[storage_nl_inj.index.isin(complete_nl_days)]
    storage_nl_with = storage_nl_with[storage_nl_with.index.isin(complete_nl_days)]

    storage_upd = pd.DataFrame(
        {
            "Storage_Inj_DE_Connected": daily_group_sum(work, "Storage_DE", "exit", operator="GTS"),
            "Storage_With_DE_Connected": daily_group_sum(
                work, "Storage_DE", "entry", operator="GTS"
            ),
            "Storage_Inj_NL_GTS": storage_nl_inj,
            "Storage_With_NL_GTS": storage_nl_with,
        }
    ).round(2)
    storage_upd.index.name = "Date"

    if update_start_date is not None:
        cutoff = pd.Timestamp(update_start_date).normalize()
        supply_upd = supply_upd[supply_upd.index >= cutoff]
        demand_upd = demand_upd[demand_upd.index >= cutoff]
        storage_upd = storage_upd[storage_upd.index >= cutoff]

    sup_out = upsert_columns_by_date(
        store, "bronze", "ttf_supply_raw", supply_upd.reset_index(), date_col="Date"
    )
    dem_out = upsert_columns_by_date(
        store, "bronze", "ttf_demand_raw", demand_upd.reset_index(), date_col="Date"
    )
    sto_out = upsert_columns_by_date(
        store, "bronze", "ttf_storage_raw", storage_upd.reset_index(), date_col="Date"
    )
    return {
        "ttf_supply_raw": len(sup_out),
        "ttf_demand_raw": len(dem_out),
        "ttf_storage_raw": len(sto_out),
    }


def _classify_forward_corridor(
    point_label: str,
    direction: str,
    points_cfg: dict[str, Any],
) -> str | None:
    """Classify an ENTSO-G nomination/renomination point into a corridor label."""
    text = str(point_label)
    if text.startswith("VIP") or text.startswith("Zone ") or "Julianadorp" in text:
        return None

    for corridor, patterns in NORWEGIAN_CORRIDOR_PATTERNS.items():
        if direction == "entry" and any(p.lower() in text.lower() for p in patterns):
            return corridor

    grp = classify_entsog_point(text, config=points_cfg)
    if grp is not None:
        return f"NL_{grp}_{direction}"
    return None


def parse_entsog_forward_records(
    records: list[dict[str, Any]],
    indicator: str,
    points_cfg: dict[str, Any],
) -> pd.DataFrame:
    """Aggregate raw ENTSO-G Nomination/Renomination records into ``entsog_forward_daily``."""
    if not records:
        return pd.DataFrame(columns=ENTSOG_FORWARD_COLUMNS)

    rows: list[dict[str, Any]] = []
    for rec in records:
        period = str(rec.get("periodFrom", ""))[:10]
        if not period:
            continue
        point = str(rec.get("pointLabel", ""))
        direction = str(rec.get("directionKey", "")).lower()
        val = pd.to_numeric(rec.get("value"), errors="coerce")
        if pd.isna(val):
            continue
        corridor = _classify_forward_corridor(point, direction, points_cfg)
        if corridor is None:
            continue
        rows.append(
            {
                "Date": period,
                "indicator": indicator,
                "corridor": corridor,
                "gwh": float(val) * KWH_TO_GWH,
            }
        )

    if not rows:
        return pd.DataFrame(columns=ENTSOG_FORWARD_COLUMNS)

    df = pd.DataFrame(rows)
    df["Date"] = normalize_date_series(df["Date"])
    agg = (
        df.groupby(["Date", "indicator", "corridor"], as_index=False)["gwh"]
        .sum()
        .sort_values(["Date", "indicator", "corridor"])
        .reset_index(drop=True)
    )
    agg["gwh"] = agg["gwh"].round(3)
    return agg[ENTSOG_FORWARD_COLUMNS]


def extract_entsog_forward_daily(
    settings: Settings,
    store: MedallionStore,
    *,
    incremental: bool = True,
    lookback_days: int = 7,
) -> pd.DataFrame:
    """Fetch ENTSO-G Day-Ahead Nomination & Renomination + full Norwegian exit corridors."""
    sources_cfg = load_sources_config(settings.config_dir)
    points_cfg = load_entsog_points_config(settings.config_dir)
    entsog_cfg = sources_cfg.get("sources", {}).get("entsog", {})
    base_url = entsog_cfg.get("base_url", "https://transparency.entsog.eu/api/v1")
    timeout = float(entsog_cfg.get("timeout_seconds", 120.0))

    existing = (
        store.read("silver", "entsog_forward_daily")
        if store.exists("silver", "entsog_forward_daily")
        else None
    )
    tomorrow = (pd.Timestamp.now(tz="Europe/Amsterdam") + pd.Timedelta(days=1)).strftime("%Y-%m-%d")
    default_start = (pd.Timestamp.now(tz="Europe/Amsterdam") - pd.Timedelta(days=30)).strftime(
        "%Y-%m-%d"
    )
    start_date, end_date = compute_incremental_window(
        existing if incremental else None,
        date_col="Date",
        lookback_days=lookback_days,
        default_start=default_start,
        end_date=tomorrow,
    )

    operators = dict(points_cfg.get("operators", {"NL-TSO-0001": "GTS", "UK-TSO-0004": "BBL"}))
    all_ops = {**operators, **NORWEGIAN_EXIT_OPERATORS}

    frames: list[pd.DataFrame] = []
    for indicator in ("Nomination", "Renomination"):
        raw_records: list[dict[str, Any]] = []
        for c_start, c_end in _iter_date_chunks(start_date, end_date, chunk_days=15):
            for op_key in all_ops:
                try:
                    payload = get_json(
                        f"{base_url}/operationaldatas",
                        params={
                            "operatorKey": op_key,
                            "indicator": indicator,
                            "periodType": "day",
                            "timezone": "CET",
                            "from": c_start,
                            "to": c_end,
                            "limit": -1,
                        },
                        timeout=timeout,
                    )
                    if isinstance(payload, dict) and payload.get("operationaldatas"):
                        raw_records.extend(payload["operationaldatas"])
                except Exception as exc:
                    logger.debug(
                        "ENTSOG forward query failed (%s, %s, %s..%s): %s",
                        op_key,
                        indicator,
                        c_start,
                        c_end,
                        exc,
                    )
        parsed = parse_entsog_forward_records(raw_records, indicator, points_cfg)
        if not parsed.empty:
            frames.append(parsed)

    if not frames:
        return existing if existing is not None else pd.DataFrame(columns=ENTSOG_FORWARD_COLUMNS)

    new_df = pd.concat(frames, ignore_index=True)
    return upsert_parquet(
        store,
        "silver",
        "entsog_forward_daily",
        new_df,
        key_cols=["Date", "indicator", "corridor"],
        date_cols=["Date"],
        sort_cols=["Date", "indicator", "corridor"],
    )


def parse_entsog_umm_records(records: list[dict[str, Any]]) -> pd.DataFrame:
    """Normalize ENTSO-G ``/urgentmarketmessages`` records into standard outage daily rows."""
    out_cols = [
        "Date",
        "source",
        "asset",
        "country",
        "event_type",
        "unavailable_gwh_d",
        "message_id",
    ]
    if not records:
        return pd.DataFrame(columns=out_cols)

    rows: list[dict[str, Any]] = []
    for rec in records:
        msg_id = str(
            rec.get("messageId")
            or rec.get("id")
            or rec.get("ummId")
            or rec.get("eventId")
            or ""
        )
        asset = str(
            rec.get("affectedAsset")
            or rec.get("pointLabel")
            or rec.get("operatorLabel")
            or "Unknown"
        )
        country = str(
            rec.get("country")
            or rec.get("balancingZone")
            or rec.get("operatorKey", "")[:2]
            or "EU"
        )
        event_type = str(
            rec.get("unavailabilityType") or rec.get("eventStatus") or "unavailability"
        )

        start_raw = rec.get("eventStart") or rec.get("periodFrom") or rec.get("publicationDateTime")
        end_raw = rec.get("eventStop") or rec.get("periodTo") or start_raw
        start_ts = pd.to_datetime(start_raw, errors="coerce", utc=True)
        end_ts = pd.to_datetime(end_raw, errors="coerce", utc=True)
        if pd.isna(start_ts):
            continue
        if pd.isna(end_ts) or end_ts < start_ts:
            end_ts = start_ts

        unavail_raw = rec.get("unavailableCapacity")
        if unavail_raw is None:
            tech = pd.to_numeric(rec.get("technicalCapacity"), errors="coerce")
            avail = pd.to_numeric(rec.get("availableCapacity"), errors="coerce")
            unavail_val = (tech - avail) if pd.notna(tech) and pd.notna(avail) else np.nan
        else:
            unavail_val = pd.to_numeric(unavail_raw, errors="coerce")

        unit = str(rec.get("unit") or rec.get("capacityUnit") or "kWh/d").lower()
        if pd.isna(unavail_val):
            unavail_gwh = 0.0
        elif "kwh" in unit:
            unavail_gwh = float(unavail_val) * KWH_TO_GWH
        elif "mwh" in unit:
            unavail_gwh = float(unavail_val) / 1000.0
        elif "mcm" in unit:
            unavail_gwh = float(unavail_val) * 10.8
        else:
            unavail_gwh = float(unavail_val)

        d0 = start_ts.tz_convert("Europe/Amsterdam").tz_localize(None).normalize()
        d1 = min(
            end_ts.tz_convert("Europe/Amsterdam").tz_localize(None).normalize(),
            d0 + pd.Timedelta(days=180),
        )
        for day in pd.date_range(d0, d1, freq="D"):
            rows.append(
                {
                    "Date": day,
                    "source": "entsog_umm",
                    "asset": asset,
                    "country": country.upper()[:4],
                    "event_type": event_type,
                    "unavailable_gwh_d": round(max(0.0, unavail_gwh), 3),
                    "message_id": msg_id or f"entsog-{asset}-{d0:%Y%m%d}",
                }
            )

    if not rows:
        return pd.DataFrame(columns=out_cols)
    df = pd.DataFrame(rows)
    df["Date"] = normalize_date_series(df["Date"])
    return df[out_cols]


def fetch_entsog_umm(
    settings: Settings,
    *,
    lookback_days: int = 14,
) -> pd.DataFrame:
    """Fetch ENTSO-G Urgent Market Messages (REMIT) from ``/urgentmarketmessages``."""
    sources_cfg = load_sources_config(settings.config_dir)
    entsog_cfg = sources_cfg.get("sources", {}).get("entsog", {})
    base_url = entsog_cfg.get("base_url", "https://transparency.entsog.eu/api/v1")
    timeout = float(entsog_cfg.get("timeout_seconds", 120.0))

    end_ts = pd.Timestamp.now(tz="Europe/Amsterdam").normalize().tz_localize(None)
    start_ts = end_ts - pd.Timedelta(days=lookback_days)

    payload = get_json(
        f"{base_url}/urgentmarketmessages",
        params={
            "from": start_ts.strftime("%Y-%m-%d"),
            "to": (end_ts + pd.Timedelta(days=30)).strftime("%Y-%m-%d"),
            "limit": -1,
        },
        timeout=timeout,
    )
    if isinstance(payload, dict):
        records = (
            payload.get("urgentmarketmessages")
            or payload.get("urgentMarketMessages")
            or payload.get("data")
            or []
        )
    elif isinstance(payload, list):
        records = payload
    else:
        records = []

    return parse_entsog_umm_records(records)


def extract_entsog(
    settings: Settings,
    store: MedallionStore,
    *,
    incremental: bool = True,
    lookback_days: int = 7,
) -> dict[str, Any]:
    """Run incremental ENTSO-G physical flow, NLOG share, and forward nomination extraction."""
    sources_cfg = load_sources_config(settings.config_dir)
    points_cfg = load_entsog_points_config(settings.config_dir)
    entsog_cfg = sources_cfg.get("sources", {}).get("entsog", {})
    nlog_cfg = sources_cfg.get("sources", {}).get("nlog", {})

    base_url = entsog_cfg.get("base_url", "https://transparency.entsog.eu/api/v1")
    chunk_days = int(entsog_cfg.get("chunk_days", 15))
    timeout = float(entsog_cfg.get("timeout_seconds", 120.0))
    operators = dict(points_cfg.get("operators", {"NL-TSO-0001": "GTS", "UK-TSO-0004": "BBL"}))
    archive_ops = dict(
        points_cfg.get(
            "archive_operators",
            {"Gasunie Transport Services B.V.": "GTS", "BBL company": "BBL"},
        )
    )
    api_start = str(points_cfg.get("structural_breaks", {}).get("entsog_api_start", "2021-01-01"))

    existing_flows = (
        store.read("bronze", "entsog_physical_flows")
        if store.exists("bronze", "entsog_physical_flows")
        else None
    )
    start_date, end_date = compute_incremental_window(
        existing_flows if incremental else None,
        date_col="gas_day",
        lookback_days=lookback_days,
        default_start=api_start,
    )

    tables_written: list[str] = []
    warnings_list: list[str] = []
    fetched_frames: list[pd.DataFrame] = []

    if not incremental:
        try:
            archive_df = fetch_entsog_archive_flows(
                base_url,
                archive_ops,
                timeout=float(entsog_cfg.get("archive_timeout_seconds", 900.0)),
            )
            if not archive_df.empty:
                archive_df = archive_df[archive_df["gas_day"] < pd.Timestamp(api_start)]
                fetched_frames.append(archive_df)
        except Exception as exc:
            warnings_list.append(f"ENTSOG archive unavailable: {exc}")

    api_df = fetch_entsog_api_flows(
        base_url,
        operators,
        start_date,
        end_date,
        indicator="Physical Flow",
        chunk_days=chunk_days,
        timeout=timeout,
    )
    if not api_df.empty:
        fetched_frames.append(api_df)

    new_flows = (
        pd.concat(fetched_frames, ignore_index=True)
        if fetched_frames
        else pd.DataFrame(columns=["gas_day", "operator", "point", "direction", "gwh"])
    )

    rows_fetched = len(new_flows)
    if not new_flows.empty:
        combined_flows = upsert_parquet(
            store,
            "bronze",
            "entsog_physical_flows",
            new_flows,
            key_cols=["gas_day", "operator", "point", "direction"],
            date_cols=["gas_day"],
            sort_cols=["gas_day", "operator", "point", "direction"],
        )
        tables_written.append("bronze/entsog_physical_flows")

        # Try NLOG offshore share, fallback gracefully to carry-forward from existing supply
        offshore_share: pd.Series | None = None
        try:
            nlog_url = nlog_cfg.get("base_url", "https://www.nlog.nl/nlog-mapviewer-api/rest")
            offshore_share = fetch_nlog_offshore_share(
                nlog_url,
                end_year=pd.Timestamp(end_date).year,
                timeout=float(nlog_cfg.get("timeout_seconds", 120.0)),
            )
        except Exception as exc:
            warnings_list.append(f"NLOG unreachable, using offshore share carry-forward: {exc}")

        rebuilt = rebuild_bronze_tables_from_flows(
            combined_flows,
            store,
            points_cfg,
            offshore_share=offshore_share,
            update_start_date=start_date if incremental else None,
        )
        tables_written.extend([f"bronze/{k}" for k, n in rebuilt.items() if n > 0])

    # Forward nominations & Norwegian exits
    try:
        fwd_df = extract_entsog_forward_daily(
            settings, store, incremental=incremental, lookback_days=lookback_days
        )
        if not fwd_df.empty:
            tables_written.append("silver/entsog_forward_daily")
    except Exception as exc:
        warnings_list.append(f"ENTSOG forward nominations error: {exc}")

    return {
        "status": "ok" if not warnings_list else "partial",
        "window": [start_date, end_date],
        "rows_fetched": rows_fetched,
        "tables_written": tables_written,
        "warnings": warnings_list,
    }
