"""Export Silver TTF physical gas balance to decoupled ``balance.json`` and dashboard HTML.

Fix #1: Replaces the monolithic 550 KB inline HTML blob with a clean ``balance.json`` payload
(including the Fix #3 NL-GTS vs DE-Connected storage split and Pandera validation status)
plus a decoupled ``dashboard_template.html`` that fetches ``./balance.json`` at runtime.
"""

from __future__ import annotations

import json
import re
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pandas as pd

TEMPLATE_PATH = Path(__file__).resolve().parent / "dashboard_template.html"

DASHBOARD_VALUE_COLUMNS = [
    "Prod_Offshore",
    "Prod_Onshore",
    "LNG_Sendout",
    "Import_NO",
    "Import_DE",
    "Import_BE",
    "Import_UK",
    "LDZ_Demand",
    "Industrial",
    "GasToPower",
    "Export_DE",
    "Export_BE",
    "Export_UK",
    "Storage_Inj",
    "Storage_With",
    "Storage_Inj_NL_GTS",
    "Storage_With_NL_GTS",
    "Storage_Inj_DE_Connected",
    "Storage_With_DE_Connected",
    "Storage_Fullness_Pct",
    "Storage_Gas_In_Storage_TWh",
    "Storage_Working_Gas_Volume_TWh",
    "UIG",
]

_CLEANED_COL_RE = re.compile(r":\s*([A-Za-z_]+)")


def _cleaned_columns(flag: Any) -> list[str]:
    if not isinstance(flag, str):
        return []
    return _CLEANED_COL_RE.findall(flag)


def _round_series(series: pd.Series, decimals: int = 2) -> list[float | None]:
    return [None if pd.isna(v) else round(float(v), decimals) for v in series]


def build_balance_payload(
    balance_df: pd.DataFrame,
    *,
    pandera_verified: bool = False,
    validation_summary: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Serialize Silver ``ttf_balance_daily`` into the dashboard JSON contract."""
    df = balance_df.copy()
    if "Date" in df.columns:
        df["Date"] = pd.to_datetime(df["Date"])
        df = df.sort_values("Date").reset_index(drop=True)
        dates = df["Date"]
    else:
        dates = pd.to_datetime(df.index)
        df = df.reset_index(drop=True)

    now_utc = datetime.now(UTC)
    values: dict[str, list[float | None]] = {}
    for col in DASHBOARD_VALUE_COLUMNS:
        if col in df.columns:
            decimals = 3 if col.endswith("_TWh") else 2
            values[col] = _round_series(df[col], decimals=decimals)

    estimated = {
        "GasToPower": (df["GasToPower_source"] == "estimated").astype(int).tolist()
        if "GasToPower_source" in df.columns
        else [0] * len(df),
        "Industrial": (df["Industrial_source"] == "derived").astype(int).tolist()
        if "Industrial_source" in df.columns
        else [0] * len(df),
        "Storage": (df["Storage_source"] == "AGSI").astype(int).tolist()
        if "Storage_source" in df.columns
        else [0] * len(df),
    }

    if "Cleaning_Flag" in df.columns:
        cleaned = [
            {"cols": _cleaned_columns(f), "text": f} if isinstance(f, str) and f.strip() else None
            for f in df["Cleaning_Flag"]
        ]
    else:
        cleaned = [None] * len(df)

    payload: dict[str, Any] = {
        "built": now_utc.strftime("%Y-%m-%d"),
        "built_utc": now_utc.strftime("%Y-%m-%d %H:%M UTC"),
        "pandera_verified": bool(pandera_verified),
        "validation": validation_summary or {},
        "row_count": len(df),
        "dates": pd.DatetimeIndex(dates).strftime("%Y-%m-%d").tolist(),
        "values": values,
        "estimated": estimated,
        "cleaned": cleaned,
    }
    return payload


def export_balance_json(
    balance_df: pd.DataFrame,
    output_path: Path,
    *,
    pandera_verified: bool = False,
    validation_summary: dict[str, Any] | None = None,
) -> Path:
    """Write ``balance.json`` atomically to ``output_path``."""
    target = Path(output_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    payload = build_balance_payload(
        balance_df,
        pandera_verified=pandera_verified,
        validation_summary=validation_summary,
    )
    tmp_path = target.with_suffix(target.suffix + ".tmp")
    tmp_path.write_text(json.dumps(payload, separators=(",", ":")), encoding="utf-8")
    tmp_path.replace(target)
    return target


def build_dashboard_html(
    output_html: Path,
    *,
    balance_df: pd.DataFrame | None = None,
    embed_data: bool = False,
    pandera_verified: bool = False,
    validation_summary: dict[str, Any] | None = None,
    template_path: Path = TEMPLATE_PATH,
) -> Path:
    """Emit the dashboard HTML from ``dashboard_template.html``.

    By default (``embed_data=False``), the HTML loads ``./balance.json`` via ``fetch``.
    When ``embed_data=True`` and ``balance_df`` is provided, the JSON payload is injected
    into ``window.__TTF_BALANCE_DATA__`` for single-file offline viewing over ``file://``.
    """
    html = Path(template_path).read_text(encoding="utf-8")
    if embed_data:
        if balance_df is None:
            raise ValueError("balance_df is required when embed_data=True")
        payload = build_balance_payload(
            balance_df,
            pandera_verified=pandera_verified,
            validation_summary=validation_summary,
        )
        inline_script = (
            "window.__TTF_BALANCE_DATA__ = "
            + json.dumps(payload, separators=(",", ":"))
            + ";"
        )
        html = html.replace(
            "/* Optional inline override for offline single-file builds:\n"
            "   window.__TTF_BALANCE_DATA__ = __DATA__; */",
            inline_script,
            1,
        )

    target = Path(output_html)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(html, encoding="utf-8")
    return target
