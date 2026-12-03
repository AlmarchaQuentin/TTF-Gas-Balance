"""Public REMIT / Urgent Market Message (UMM) outage feeds extractor.

Aggregates three 100% free 2026 REMIT transparency feeds into
``data/silver/outages_remit_daily.parquet``:
1. Gassco UMM (``umm.gassco.no`` — Norwegian Continental Shelf fields/processing/pipelines,
   converting Mcm/d * 10.8 -> GWh/d).
2. GIE IIP (``iip.gie.eu`` — European LNG terminal & storage unavailability).
3. ENTSO-G UMM (``transparency.entsog.eu/api/v1/urgentmarketmessages``).
"""

from __future__ import annotations

import logging
import re
import xml.etree.ElementTree as ET
from typing import Any

import pandas as pd

from ttf_gas.config import Settings
from ttf_gas.extract.entsog import fetch_entsog_umm
from ttf_gas.extract.runner import normalize_date_series, upsert_parquet
from ttf_gas.http import get_json, get_with_retry
from ttf_gas.storage.medallion import MedallionStore

logger = logging.getLogger(__name__)

MCM_TO_GWH = 10.8
KWH_TO_GWH = 1e-6

GASSCO_JSON_URL = "https://umm.gassco.no/api/v1/messages"
GASSCO_RSS_URL = "https://umm.gassco.no/rss"
GIE_IIP_JSON_URL = "https://iip.gie.eu/api/v1/messages"
GIE_IIP_RSS_URL = "https://iip.gie.eu/rss"

OUTAGE_COLUMNS = [
    "Date",
    "source",
    "asset",
    "country",
    "event_type",
    "unavailable_gwh_d",
    "message_id",
]

_VOLUME_RE = re.compile(
    r"(\d+(?:[.,]\d+)?)\s*(mcm/d|msm3/d|msm3|mcm|gwh/d|gwh|mwh/d|kwh/d)",
    re.IGNORECASE,
)


def _convert_to_gwh_d(value: float, unit: str) -> float:
    """Convert a gas unavailability rate into GWh/d."""
    u = unit.strip().lower()
    if "kwh" in u:
        return value * KWH_TO_GWH
    if "mwh" in u:
        return value / 1000.0
    if "mcm" in u or "msm3" in u or "10^6" in u or "m3" in u:
        return value * MCM_TO_GWH
    return value


def _expand_event_days(
    start_raw: Any,
    end_raw: Any,
    *,
    max_span_days: int = 180,
) -> pd.DatetimeIndex:
    start_ts = pd.to_datetime(start_raw, errors="coerce", utc=True)
    if pd.isna(start_ts):
        return pd.DatetimeIndex([])
    end_ts = pd.to_datetime(end_raw, errors="coerce", utc=True)
    if pd.isna(end_ts) or end_ts < start_ts:
        end_ts = start_ts
    d0 = start_ts.tz_convert("Europe/Amsterdam").tz_localize(None).normalize()
    d1 = min(
        end_ts.tz_convert("Europe/Amsterdam").tz_localize(None).normalize(),
        d0 + pd.Timedelta(days=max_span_days),
    )
    return pd.date_range(d0, d1, freq="D")


def parse_gassco_umm_json(payload: Any) -> pd.DataFrame:
    """Parse Gassco UMM JSON payload into daily ``outages_remit_daily`` rows."""
    if isinstance(payload, dict):
        records = payload.get("messages") or payload.get("data") or payload.get("items") or []
    elif isinstance(payload, list):
        records = payload
    else:
        return pd.DataFrame(columns=OUTAGE_COLUMNS)

    rows: list[dict[str, Any]] = []
    for rec in records:
        if not isinstance(rec, dict):
            continue
        msg_id = str(rec.get("messageId") or rec.get("id") or rec.get("eventId") or "")
        asset = str(
            rec.get("affectedAsset")
            or rec.get("assetName")
            or rec.get("facility")
            or rec.get("title")
            or "NCS"
        )
        event_type = str(
            rec.get("eventType")
            or rec.get("unavailabilityType")
            or rec.get("type")
            or "unplanned"
        )
        unit = str(rec.get("unit") or rec.get("volumeUnit") or "Mcm/d")

        # Gassco messages may contain `periods` or top-level start/end + unavailableVolume
        periods = rec.get("periods") or rec.get("timePeriods") or [rec]
        for per in periods:
            if not isinstance(per, dict):
                continue
            s_raw = (
                per.get("eventStart")
                or per.get("start")
                or per.get("from")
                or rec.get("eventStart")
                or rec.get("publicationDate")
            )
            e_raw = (
                per.get("eventStop")
                or per.get("end")
                or per.get("to")
                or rec.get("eventStop")
                or s_raw
            )
            vol = pd.to_numeric(
                per.get("unavailableVolume")
                or per.get("unavailableCapacity")
                or per.get("volumeReduction")
                or rec.get("unavailableVolume")
                or 0.0,
                errors="coerce",
            )
            gwh_d = _convert_to_gwh_d(0.0 if pd.isna(vol) else float(vol), unit)
            for day in _expand_event_days(s_raw, e_raw):
                rows.append(
                    {
                        "Date": day,
                        "source": "gassco_umm",
                        "asset": asset,
                        "country": "NO",
                        "event_type": event_type,
                        "unavailable_gwh_d": round(max(0.0, gwh_d), 3),
                        "message_id": msg_id or f"gassco-{asset}-{day:%Y%m%d}",
                    }
                )

    if not rows:
        return pd.DataFrame(columns=OUTAGE_COLUMNS)
    df = pd.DataFrame(rows)
    df["Date"] = normalize_date_series(df["Date"])
    return df[OUTAGE_COLUMNS]


def parse_umm_rss(xml_text: str, *, source: str, default_country: str) -> pd.DataFrame:
    """Parse a Gassco or GIE IIP RSS/Atom XML feed into standardized outage rows."""
    if not xml_text or not xml_text.strip():
        return pd.DataFrame(columns=OUTAGE_COLUMNS)

    try:
        root = ET.fromstring(xml_text)
    except ET.ParseError:
        return pd.DataFrame(columns=OUTAGE_COLUMNS)

    items = root.findall(".//item")
    rows: list[dict[str, Any]] = []
    for item in items:
        title = (item.findtext("title") or "").strip()
        desc = (item.findtext("description") or "").strip()
        guid = (item.findtext("guid") or item.findtext("link") or title).strip()
        pub_date = item.findtext("pubDate") or ""
        text = f"{title} {desc}"

        gwh_d = 0.0
        match = _VOLUME_RE.search(text)
        if match:
            val = float(match.group(1).replace(",", "."))
            gwh_d = _convert_to_gwh_d(val, match.group(2))

        lower_t = text.lower()
        event_type = "unplanned" if "unplanned" in lower_t else (
            "planned" if "planned" in lower_t else "remit_notice"
        )
        days = _expand_event_days(pub_date, pub_date)
        if days.empty:
            days = pd.DatetimeIndex(
                [pd.Timestamp.now(tz="Europe/Amsterdam").normalize().tz_localize(None)]
            )
        for day in days:
            rows.append(
                {
                    "Date": day,
                    "source": source,
                    "asset": title[:120] if title else "Unknown",
                    "country": default_country,
                    "event_type": event_type,
                    "unavailable_gwh_d": round(max(0.0, gwh_d), 3),
                    "message_id": guid[:120],
                }
            )

    if not rows:
        return pd.DataFrame(columns=OUTAGE_COLUMNS)
    df = pd.DataFrame(rows)
    df["Date"] = normalize_date_series(df["Date"])
    return df[OUTAGE_COLUMNS]


def parse_gie_iip_json(payload: Any) -> pd.DataFrame:
    """Parse GIE Inside Information Platform (IIP) JSON messages into outage rows."""
    if isinstance(payload, dict):
        records = payload.get("data") or payload.get("messages") or payload.get("items") or []
    elif isinstance(payload, list):
        records = payload
    else:
        return pd.DataFrame(columns=OUTAGE_COLUMNS)

    rows: list[dict[str, Any]] = []
    for rec in records:
        if not isinstance(rec, dict):
            continue
        msg_id = str(rec.get("messageId") or rec.get("id") or "")
        asset = str(
            rec.get("affectedAsset")
            or rec.get("facilityName")
            or rec.get("companyName")
            or "GIE_IIP"
        )
        country = str(rec.get("country") or rec.get("countryCode") or "EU").upper()[:4]
        event_type = str(rec.get("unavailabilityType") or rec.get("type") or "unavailability")
        unit = str(rec.get("unit") or rec.get("capacityUnit") or "GWh/d")
        vol = pd.to_numeric(
            rec.get("unavailableCapacity") or rec.get("unavailableVolume") or 0.0,
            errors="coerce",
        )
        gwh_d = _convert_to_gwh_d(0.0 if pd.isna(vol) else float(vol), unit)
        s_raw = rec.get("eventStart") or rec.get("startDate") or rec.get("publicationDate")
        e_raw = rec.get("eventStop") or rec.get("endDate") or s_raw

        for day in _expand_event_days(s_raw, e_raw):
            rows.append(
                {
                    "Date": day,
                    "source": "gie_iip",
                    "asset": asset,
                    "country": country,
                    "event_type": event_type,
                    "unavailable_gwh_d": round(max(0.0, gwh_d), 3),
                    "message_id": msg_id or f"gie-iip-{asset}-{day:%Y%m%d}",
                }
            )

    if not rows:
        return pd.DataFrame(columns=OUTAGE_COLUMNS)
    df = pd.DataFrame(rows)
    df["Date"] = normalize_date_series(df["Date"])
    return df[OUTAGE_COLUMNS]


def fetch_gassco_umm(*, timeout: float = 45.0) -> pd.DataFrame:
    """Fetch Gassco UMM via public JSON endpoint with RSS XML fallback."""
    try:
        payload = get_json(GASSCO_JSON_URL, timeout=timeout, max_attempts=3)
        parsed = parse_gassco_umm_json(payload)
        if not parsed.empty:
            return parsed
    except Exception as exc:
        logger.debug("Gassco JSON endpoint unavailable, trying RSS: %s", exc)

    resp = get_with_retry(GASSCO_RSS_URL, timeout=timeout, max_attempts=3)
    if resp.status_code == 200 and getattr(resp, "text", ""):
        return parse_umm_rss(resp.text, source="gassco_umm", default_country="NO")
    return pd.DataFrame(columns=OUTAGE_COLUMNS)


def fetch_gie_iip(*, timeout: float = 45.0) -> pd.DataFrame:
    """Fetch GIE IIP public REMIT messages via JSON with RSS fallback."""
    try:
        payload = get_json(GIE_IIP_JSON_URL, timeout=timeout, max_attempts=3)
        parsed = parse_gie_iip_json(payload)
        if not parsed.empty:
            return parsed
    except Exception as exc:
        logger.debug("GIE IIP JSON endpoint unavailable, trying RSS: %s", exc)

    resp = get_with_retry(GIE_IIP_RSS_URL, timeout=timeout, max_attempts=3)
    if resp.status_code == 200 and getattr(resp, "text", ""):
        return parse_umm_rss(resp.text, source="gie_iip", default_country="EU")
    return pd.DataFrame(columns=OUTAGE_COLUMNS)


def extract_outages(
    settings: Settings,
    store: MedallionStore,
    *,
    incremental: bool = True,
    lookback_days: int = 7,
) -> dict[str, Any]:
    """Fetch Gassco UMM + GIE IIP + ENTSO-G UMM and upsert ``outages_remit_daily.parquet``."""
    _ = incremental
    frames: list[pd.DataFrame] = []
    warnings_list: list[str] = []

    for label, fn in (
        ("gassco_umm", fetch_gassco_umm),
        ("gie_iip", fetch_gie_iip),
        ("entsog_umm", lambda: fetch_entsog_umm(settings, lookback_days=max(14, lookback_days))),
    ):
        try:
            df = fn()
            if df is not None and not df.empty:
                frames.append(df[OUTAGE_COLUMNS])
        except Exception as exc:
            warnings_list.append(f"{label} unavailable: {exc}")

    tables_written: list[str] = []
    rows_fetched = 0

    if frames:
        new_df = pd.concat(frames, ignore_index=True)
        rows_fetched = len(new_df)
        upsert_parquet(
            store,
            "silver",
            "outages_remit_daily",
            new_df,
            key_cols=["Date", "source", "message_id", "asset"],
            date_cols=["Date"],
            sort_cols=["Date", "source", "country", "asset"],
        )
        tables_written.append("silver/outages_remit_daily")

    return {
        "status": "ok" if not warnings_list else "partial",
        "rows_fetched": rows_fetched,
        "tables_written": tables_written,
        "warnings": warnings_list,
    }
