"""Shared model orchestration, Silver/Gold I/O, and dark-mode Plotly export utilities."""

from __future__ import annotations

import json
import math
import time
from collections.abc import Callable
from datetime import date, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from rich.console import Console
from rich.table import Table

from ttf_gas.config import Settings
from ttf_gas.storage.medallion import MedallionStore

console = Console()

# Institutional dark-mode trading-desk palette (aligned with portal-publisher #0b1120)
PALETTE: dict[str, str] = {
    "bg_paper": "#0b1120",
    "bg_plot": "#111827",
    "grid": "#1e293b",
    "border": "#334155",
    "text": "#e2e8f0",
    "muted": "#94a3b8",
    "cyan": "#38bdf8",
    "amber": "#f59e0b",
    "emerald": "#10b981",
    "rose": "#f43f5e",
    "violet": "#a78bfa",
    "indigo": "#818cf8",
    "slate": "#64748b",
}


def apply_desk_theme(
    fig: go.Figure,
    *,
    title: str,
    subtitle: str | None = None,
    height: int = 580,
) -> go.Figure:
    """Apply consistent dark-mode trading-desk styling to a Plotly figure."""
    title_text = (
        f"<b>{title}</b><br><span style='font-size:12px;color:{PALETTE['muted']}'>{subtitle}</span>"
        if subtitle
        else f"<b>{title}</b>"
    )
    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor=PALETTE["bg_paper"],
        plot_bgcolor=PALETTE["bg_plot"],
        font={
            "family": "Inter, -apple-system, BlinkMacSystemFont, Segoe UI, sans-serif",
            "color": PALETTE["text"],
            "size": 12,
        },
        title={
            "text": title_text,
            "x": 0.02,
            "xanchor": "left",
            "y": 0.97,
            "yanchor": "top",
            "font": {"size": 16, "color": PALETTE["text"]},
        },
        height=height,
        margin={"l": 60, "r": 30, "t": 84, "b": 48},
        legend={
            "orientation": "h",
            "yanchor": "bottom",
            "y": -0.20,
            "xanchor": "left",
            "x": 0.0,
            "bgcolor": "rgba(11,17,32,0.0)",
            "font": {"size": 11, "color": PALETTE["text"]},
        },
        hovermode="x unified",
    )
    fig.update_xaxes(
        gridcolor=PALETTE["grid"],
        linecolor=PALETTE["border"],
        zerolinecolor=PALETTE["border"],
        tickfont={"color": PALETTE["muted"], "size": 10},
    )
    fig.update_yaxes(
        gridcolor=PALETTE["grid"],
        linecolor=PALETTE["border"],
        zerolinecolor=PALETTE["border"],
        tickfont={"color": PALETTE["muted"], "size": 10},
    )
    return fig


def _render_matplotlib_fallback_png(fig: go.Figure, png_path: Path) -> None:
    """Render a clean dark-mode PNG fallback via matplotlib if kaleido is unavailable."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    mfig, ax = plt.subplots(figsize=(10.5, 5.2), dpi=160)
    mfig.patch.set_facecolor(PALETTE["bg_paper"])
    ax.set_facecolor(PALETTE["bg_plot"])

    plotted = 0
    for trace in fig.data:
        t_dict = trace.to_plotly_json()
        x = t_dict.get("x")
        y = t_dict.get("y")
        if x is None or y is None or len(y) == 0:
            continue
        name = t_dict.get("name", f"Series {plotted + 1}")
        color = None
        if isinstance(t_dict.get("line"), dict):
            color = t_dict["line"].get("color")
        if color is None and isinstance(t_dict.get("marker"), dict):
            c = t_dict["marker"].get("color")
            if isinstance(c, str):
                color = c
        if t_dict.get("type") == "bar":
            ax.bar(range(len(y)), y, label=name, alpha=0.75, color=color)
        else:
            ax.plot(range(len(y)), y, label=name, linewidth=1.4, color=color)
        plotted += 1
        if plotted >= 8:
            break

    title_obj = fig.layout.title.text if fig.layout.title and fig.layout.title.text else ""
    clean_title = title_obj.split("<br>")[0].replace("<b>", "").replace("</b>", "")
    ax.set_title(clean_title, color=PALETTE["text"], fontsize=12, fontweight="bold", loc="left")
    ax.tick_params(colors=PALETTE["muted"], labelsize=9)
    ax.grid(True, color=PALETTE["grid"], linewidth=0.6, alpha=0.8)
    for spine in ax.spines.values():
        spine.set_color(PALETTE["border"])
    if plotted > 0:
        ax.legend(
            loc="upper left",
            frameon=False,
            fontsize=8,
            labelcolor=PALETTE["text"],
            ncol=min(4, plotted),
        )
    mfig.tight_layout()
    mfig.savefig(png_path, facecolor=PALETTE["bg_paper"], dpi=160)
    plt.close(mfig)


def save_figure(
    fig: go.Figure,
    figures_dir: Path,
    stem: str,
    *,
    width: int = 1100,
    height: int = 580,
) -> tuple[Path, Path]:
    """Write interactive Plotly JSON and static PNG (kaleido with matplotlib fallback)."""
    figures_dir.mkdir(parents=True, exist_ok=True)
    json_path = figures_dir / f"{stem}.json"
    png_path = figures_dir / f"{stem}.png"

    tmp_json = json_path.with_suffix(".json.tmp")
    tmp_json.write_text(fig.to_json(), encoding="utf-8")
    tmp_json.replace(json_path)

    try:
        img_bytes = fig.to_image(format="png", width=width, height=height, scale=2)
        tmp_png = png_path.with_suffix(".png.tmp")
        tmp_png.write_bytes(img_bytes)
        tmp_png.replace(png_path)
    except Exception:
        _render_matplotlib_fallback_png(fig, png_path)

    return json_path, png_path


def load_optional_silver(
    store: MedallionStore,
    table_name: str,
    *,
    sample: bool = False,
) -> pd.DataFrame | None:
    """Load an optional Silver table if present and non-empty, otherwise return None."""
    layers = ("sample", "silver") if sample else ("silver",)
    for layer in layers:
        if store.exists(layer, table_name):
            df = store.read(layer, table_name)
            if df is not None and not df.empty:
                return df
    return None


def load_core_inputs(
    store: MedallionStore,
    *,
    sample: bool = False,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Load required Silver (or Sample) balance, curve, and fixed spreads tables."""
    layer = "sample" if sample else "silver"
    balance_df = store.read(layer, "ttf_balance_daily")
    curve_df = store.read(layer, "ttf_curve_clean")
    spreads_df = store.read(layer, "ttf_spreads_fixed")

    balance_df["Date"] = pd.to_datetime(balance_df["Date"])
    curve_df["trade_date"] = pd.to_datetime(curve_df["trade_date"])
    spreads_df["trade_date"] = pd.to_datetime(spreads_df["trade_date"])

    balance_df = balance_df.sort_values("Date").reset_index(drop=True)
    curve_df = curve_df.sort_values("trade_date").reset_index(drop=True)
    spreads_df = spreads_df.sort_values("trade_date").reset_index(drop=True)
    return balance_df, curve_df, spreads_df


def to_json_safe(obj: Any) -> Any:
    """Recursively convert numpy/pandas values to strict RFC 8259 JSON-safe primitives."""
    if obj is None:
        return None
    if isinstance(obj, bool):
        return obj
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, (int, np.integer)):
        return int(obj)
    if isinstance(obj, (float, np.floating)):
        val = float(obj)
        if math.isnan(val) or math.isinf(val):
            return None
        return round(val, 6)
    if isinstance(obj, (pd.Timestamp, datetime)):
        return obj.isoformat()
    if isinstance(obj, date):
        return obj.isoformat()
    if isinstance(obj, Path):
        return obj.as_posix()
    if isinstance(obj, dict):
        return {str(k): to_json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [to_json_safe(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return [to_json_safe(v) for v in obj.tolist()]
    return obj


def write_json_atomic(payload: dict[str, Any], path: Path) -> Path:
    """Write a JSON dictionary atomically with NaN-free strict encoding."""
    path.parent.mkdir(parents=True, exist_ok=True)
    safe_payload = to_json_safe(payload)
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    tmp_path.write_text(
        json.dumps(safe_payload, indent=2, allow_nan=False),
        encoding="utf-8",
    )
    tmp_path.replace(path)
    return path


def resolve_model_selection(models: list[str] | None) -> list[str]:
    """Normalize user model filter strings to canonical ordered model names."""
    canonical = [
        "weather_demand",
        "storage_mc",
        "fuel_switching",
        "curve_storage_opt",
        "outage_lng_arb",
        "signal_backtest",
    ]
    if not models:
        return canonical

    aliases = {
        "model1": "weather_demand",
        "m1": "weather_demand",
        "weather": "weather_demand",
        "weather_demand": "weather_demand",
        "model2": "storage_mc",
        "m2": "storage_mc",
        "storage": "storage_mc",
        "storage_mc": "storage_mc",
        "model3": "fuel_switching",
        "m3": "fuel_switching",
        "switching": "fuel_switching",
        "fuel_switching": "fuel_switching",
        "model4": "curve_storage_opt",
        "m4": "curve_storage_opt",
        "curve": "curve_storage_opt",
        "curve_storage_opt": "curve_storage_opt",
        "model5": "outage_lng_arb",
        "m5": "outage_lng_arb",
        "outage": "outage_lng_arb",
        "outage_lng_arb": "outage_lng_arb",
        "model6": "signal_backtest",
        "m6": "signal_backtest",
        "backtest": "signal_backtest",
        "signal_backtest": "signal_backtest",
    }
    selected: list[str] = []
    for raw in models:
        key = raw.strip().lower()
        if key in aliases and aliases[key] not in selected:
            selected.append(aliases[key])
        elif key == "brief_summary":
            continue
        else:
            raise ValueError(f"Unknown model name {raw!r}. Valid choices: {', '.join(canonical)}")
    return selected


def execute_model_suite(
    settings: Settings,
    *,
    models: list[str] | None = None,
    sample: bool = False,
) -> dict[str, Any]:
    """Execute the selected quantitative models and build desk_brief_latest.json."""
    from ttf_gas.models.brief_summary import build_desk_brief_summary
    from ttf_gas.models.curve_storage_opt import run_curve_storage_opt
    from ttf_gas.models.fuel_switching import run_fuel_switching
    from ttf_gas.models.outage_lng_arb import run_outage_lng_arb
    from ttf_gas.models.signal_backtest import run_signal_backtest
    from ttf_gas.models.storage_mc import run_storage_mc
    from ttf_gas.models.weather_demand import run_weather_demand

    store = MedallionStore(settings.data_dir)  # type: ignore[arg-type]
    selected = resolve_model_selection(models)

    registry: dict[str, Callable[..., dict[str, Any]]] = {
        "weather_demand": run_weather_demand,
        "storage_mc": run_storage_mc,
        "fuel_switching": run_fuel_switching,
        "curve_storage_opt": run_curve_storage_opt,
        "outage_lng_arb": run_outage_lng_arb,
        "signal_backtest": run_signal_backtest,
    }

    t_suite = time.perf_counter()
    results: dict[str, Any] = {}
    timings: dict[str, float] = {}

    for name in selected:
        t0 = time.perf_counter()
        results[name] = registry[name](store, sample=sample)
        timings[name] = round(time.perf_counter() - t0, 2)

    brief = build_desk_brief_summary(
        store,
        model_results=results,
        sample=sample,
    )
    total_sec = round(time.perf_counter() - t_suite, 2)

    table = Table(title=f"TTF Quantitative Model Suite Complete ({total_sec:.2f}s)")
    table.add_column("Model")
    table.add_column("Data Mode")
    table.add_column("Rows", justify="right")
    table.add_column("Time (s)", justify="right")
    for name in selected:
        meta = results[name]
        table.add_row(
            name,
            str(meta.get("data_mode", "unknown")),
            f"{int(meta.get('row_count', 0)):,}",
            f"{timings[name]:.2f}",
        )
    console.print(table)
    console.print(
        f"[green]Desk Brief Summary written:[/green] {store.gold_dir / 'desk_brief_latest.json'}"
    )

    return {
        "elapsed_seconds": total_sec,
        "timings": timings,
        "models": results,
        "brief": brief,
    }
