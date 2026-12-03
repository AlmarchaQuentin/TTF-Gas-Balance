"""Desk brief synthesis, normalization, and status payload generation for the TTF portal.

Consumes ``data/gold/desk_brief_latest.json`` produced by ``ttf-gas model`` when available,
and falls back cleanly to a deterministic synthesis from Silver/Sample Parquet tables
(``ttf_balance_daily``, ``ttf_curve_clean``, ``ttf_spreads_fixed``) so ``ttf-gas build-site``
always produces a complete, numerically grounded institutional portal.
"""

from __future__ import annotations

import json
import math
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from ttf_gas.config import Settings
from ttf_gas.storage.medallion import MedallionStore

REPO_SLUG = "AlmarchaQuentin/TTF-Gas-Balance"
REPO_URL = f"https://github.com/{REPO_SLUG}"
PAGES_URL = "https://almarchaquentin.github.io/TTF-Gas-Balance/"
RELEASES_URL = f"{REPO_URL}/releases/tag/data-latest"
RELEASES_DOWNLOAD_BASE = f"{REPO_URL}/releases/download/data-latest"

MODEL_SPECS: list[dict[str, str]] = [
    {
        "id": "model1_weather_demand",
        "short_tab": "1 · Weather & 15d Shock",
        "title": "Weather-Normalized Demand & 15-Day Shock",
        "figure_stem": "model1_weather_demand",
        "parquet": "model_weather_demand.parquet",
        "summary": (
            "Piecewise non-linear HDD regression with HC3 robust SEs across Pre-2022, "
            "2022–23 Crisis, and 2024+ regimes plus 15-day ECMWF/GFS demand shock vs 30Y normal."
        ),
    },
    {
        "id": "model2_storage_mc",
        "short_tab": "2 · Storage MC (EoW/EoS)",
        "title": "End-of-Winter & End-of-Summer Monte Carlo Storage",
        "figure_stem": "model2_storage_mc",
        "parquet": "model_storage_mc.parquet",
        "summary": (
            "2,000-path 7-day block-bootstrap Monte Carlo on NL-GTS (144.04 TWh WGV) & EU-27 "
            "incorporating deliverability ratchet curves (<30% fullness) vs EU 90% Nov-1 mandate."
        ),
    },
    {
        "id": "model3_fuel_switching",
        "short_tab": "3 · Fuel Switching & G2P",
        "title": "Coal-to-Gas Fuel-Switching Corridor & G2P Residual Load",
        "figure_stem": "model3_fuel_switching",
        "parquet": "model_fuel_switching.parquet",
        "summary": (
            "Four-rung CCGT vs hard-coal switching corridor (48%/42% soft floor to 58%/36% "
            "ceiling) with EUA carbon intensity and ENTSO-E residual-load G2P regression."
        ),
    },
    {
        "id": "model4_curve_storage_opt",
        "short_tab": "4 · Curve & Storage Option",
        "title": "Fixed-Delivery Curve Convexity & Storage Option Pricer",
        "figure_stem": "model4_curve_storage_opt",
        "parquet": "model_curve_storage_opt.parquet",
        "summary": (
            "Quantile regression of roll-free Win-Sum on storage deviation, LP intrinsic value, "
            "3-factor PCA + GARCH(1,1) rolling-intrinsic extrinsic value, and 10 MW book VaR."
        ),
    },
    {
        "id": "model5_outage_lng_arb",
        "short_tab": "5 · Outages & LNG Arb",
        "title": "REMIT/Gassco Outage Elasticity & Global LNG Netback Arb",
        "figure_stem": "model5_outage_lng_arb",
        "parquet": "model_outage_lng_arb.parquet",
        "summary": (
            "Norwegian unplanned outage event study (ΔP_M1 per 100 GWh/d shock) paired with "
            "USGC full/variable breakeven floors, ACER DES basis, and JKM-TTF diversion arb."
        ),
    },
    {
        "id": "model6_signal_backtest",
        "short_tab": "6 · Regime Signal Backtest",
        "title": "Regime-Split Walk-Forward Fundamental Signal Backtest",
        "figure_stem": "model6_signal_backtest",
        "parquet": "model_signal_backtest.parquet",
        "summary": (
            "Strictly causal (shift-1) composite fundamental signal evaluated with 0.20 EUR/MWh "
            "slippage across Pre-Crisis (2016–20), Crisis (2021–22), and Post-Crisis (2023–26)."
        ),
    },
]


def _safe_float(val: Any, decimals: int = 2) -> float | None:
    if val is None:
        return None
    try:
        f = float(val)
    except (TypeError, ValueError):
        return None
    if math.isnan(f) or math.isinf(f):
        return None
    return round(f, decimals)


def _fmt_num(val: float | None, decimals: int = 2, signed: bool = False, suffix: str = "") -> str:
    if val is None:
        return "—"
    sign = "+" if signed and val > 0 else ""
    return f"{sign}{val:,.{decimals}f}{suffix}"


def compute_storage_reconciliation(balance_df: pd.DataFrame) -> dict[str, Any]:
    """Summarize NL-GTS vs DE-Connected storage split and AGSI stock-flow reconciliation."""
    df = balance_df.copy()
    df["Date"] = pd.to_datetime(df["Date"])
    df = df.sort_values("Date").reset_index(drop=True)
    last = df.iloc[-1]

    nl_inj = _safe_float(last.get("Storage_Inj_NL_GTS"), 2) or 0.0
    nl_with = _safe_float(last.get("Storage_With_NL_GTS"), 2) or 0.0
    de_inj = _safe_float(last.get("Storage_Inj_DE_Connected"), 2) or 0.0
    de_with = _safe_float(last.get("Storage_With_DE_Connected"), 2) or 0.0
    tot_inj = _safe_float(last.get("Storage_Inj"), 2) or (nl_inj + de_inj)
    tot_with = _safe_float(last.get("Storage_With"), 2) or (nl_with + de_with)

    # Reconciliation over the available window (cap at last 180 days for seasonal relevance)
    win = df.tail(min(len(df), 180)).copy()
    nl_cum_net_inj_twh = float(
        (win["Storage_Inj_NL_GTS"].fillna(0.0) - win["Storage_With_NL_GTS"].fillna(0.0)).sum()
        / 1000.0
    )
    de_cum_net_inj_twh = float(
        (
            win["Storage_Inj_DE_Connected"].fillna(0.0)
            - win["Storage_With_DE_Connected"].fillna(0.0)
        ).sum()
        / 1000.0
    )

    agsi_delta_twh: float | None = None
    recon_gap_twh: float | None = None
    if "Storage_Gas_In_Storage_TWh" in win.columns:
        valid_stock = win["Storage_Gas_In_Storage_TWh"].dropna()
        if len(valid_stock) >= 2:
            agsi_delta_twh = float(valid_stock.iloc[-1] - valid_stock.iloc[0])
            recon_gap_twh = float(nl_cum_net_inj_twh - agsi_delta_twh)

    residual_series = (
        (df["Supply_Total"] + df["Storage_Net"]) - (df["Demand_Total"] + df["UIG"])
    ).abs()
    max_residual = float(residual_series.max()) if len(residual_series) else 0.0
    mean_abs_uig = float(df["UIG"].abs().mean()) if "UIG" in df.columns and len(df) else 0.0
    cleaned_days = (
        int(df["Cleaning_Flag"].notna().sum()) if "Cleaning_Flag" in df.columns else 0
    )

    return {
        "latest_date": pd.Timestamp(last["Date"]).strftime("%Y-%m-%d"),
        "window_start": pd.Timestamp(win["Date"].iloc[0]).strftime("%Y-%m-%d"),
        "window_end": pd.Timestamp(win["Date"].iloc[-1]).strftime("%Y-%m-%d"),
        "window_days": int(len(win)),
        "nl_gts_inj_gwh": round(nl_inj, 2),
        "nl_gts_with_gwh": round(nl_with, 2),
        "nl_gts_net_gwh": round(nl_with - nl_inj, 2),
        "de_conn_inj_gwh": round(de_inj, 2),
        "de_conn_with_gwh": round(de_with, 2),
        "de_conn_net_gwh": round(de_with - de_inj, 2),
        "total_inj_gwh": round(tot_inj, 2),
        "total_with_gwh": round(tot_with, 2),
        "total_net_gwh": round(tot_with - tot_inj, 2),
        "nl_fullness_pct": _safe_float(last.get("Storage_Fullness_Pct"), 2),
        "nl_gas_in_storage_twh": _safe_float(last.get("Storage_Gas_In_Storage_TWh"), 3),
        "nl_wgv_twh": _safe_float(last.get("Storage_Working_Gas_Volume_TWh"), 3),
        "window_nl_gts_cum_net_inj_twh": round(nl_cum_net_inj_twh, 2),
        "window_de_conn_cum_net_inj_twh": round(de_cum_net_inj_twh, 2),
        "window_agsi_delta_stock_twh": _safe_float(agsi_delta_twh, 2),
        "window_reconciliation_gap_twh": _safe_float(recon_gap_twh, 2),
        "max_balance_residual_gwh": round(max_residual, 4),
        "mean_abs_uig_gwh": round(mean_abs_uig, 2),
        "cleaned_days": cleaned_days,
    }


def _compute_top_movers(
    balance_df: pd.DataFrame,
    curve_df: pd.DataFrame | None,
    spreads_df: pd.DataFrame | None,
) -> list[dict[str, Any]]:
    """Deterministically rank the top 3 daily physical & curve movers by z-score."""
    candidates: list[dict[str, Any]] = []

    bal = balance_df.sort_values("Date").reset_index(drop=True)
    if len(bal) >= 2:
        bal_specs = [
            ("LDZ_Demand", "Physical Demand", "NL LDZ Heating Demand", "GWh/d"),
            ("LNG_Sendout", "LNG Supply", "NL LNG Sendout (Gate + Eems)", "GWh/d"),
            ("Import_NO", "Pipeline Supply", "Norwegian Pipeline Imports", "GWh/d"),
            ("GasToPower", "Power Burn", "NL Gas-to-Power Burn", "GWh/d"),
            ("Storage_Net", "Storage Flow", "GTS Net Storage Withdrawal", "GWh/d"),
        ]
        for col, cat, label, unit in bal_specs:
            if col not in bal.columns:
                continue
            s = pd.to_numeric(bal[col], errors="coerce").dropna()
            if len(s) < 2:
                continue
            curr = float(s.iloc[-1])
            prev = float(s.iloc[-2])
            delta = curr - prev
            diffs = s.diff().dropna().tail(30)
            std = float(diffs.std()) if len(diffs) >= 5 else 0.0
            z = abs(delta) / std if std > 1e-6 else 0.0
            candidates.append(
                {
                    "metric": label,
                    "category": cat,
                    "value": round(curr, 2),
                    "delta": round(delta, 2),
                    "unit": unit,
                    "value_str": f"{curr:,.1f} {unit}",
                    "delta_str": f"{delta:+,.1f} {unit}",
                    "direction": "up" if delta > 0 else ("down" if delta < 0 else "flat"),
                    "z_score": round(z, 2),
                    "commentary": (
                        f"{label} moved {delta:+,.1f} {unit} d/d to {curr:,.1f} {unit} "
                        f"({z:.1f}σ vs 30d daily move)."
                    ),
                }
            )

    if curve_df is not None and len(curve_df) >= 2:
        cdf = curve_df.sort_values("trade_date").reset_index(drop=True)
        if "is_clean_trading_day" in cdf.columns:
            clean = cdf[cdf["is_clean_trading_day"]].reset_index(drop=True)
            if len(clean) >= 2:
                cdf = clean
        if "M1" in cdf.columns:
            s = pd.to_numeric(cdf["M1"], errors="coerce").dropna()
            if len(s) >= 2:
                curr = float(s.iloc[-1])
                prev = float(s.iloc[-2])
                delta = curr - prev
                diffs = s.diff().dropna().tail(30)
                std = float(diffs.std()) if len(diffs) >= 5 else 0.0
                z = abs(delta) / std if std > 1e-6 else 0.0
                pct = (delta / prev * 100.0) if prev > 0 else 0.0
                candidates.append(
                    {
                        "metric": "TTF Front-Month (M1)",
                        "category": "Curve Outright",
                        "value": round(curr, 2),
                        "delta": round(delta, 2),
                        "unit": "EUR/MWh",
                        "value_str": f"{curr:.2f} EUR/MWh",
                        "delta_str": f"{delta:+.2f} EUR/MWh ({pct:+.1f}%)",
                        "direction": "up" if delta > 0 else ("down" if delta < 0 else "flat"),
                        "z_score": round(z, 2),
                        "commentary": (
                            f"TTF M1 settled at {curr:.2f} EUR/MWh ({delta:+.2f} d/d, "
                            f"{z:.1f}σ move on clean trading days)."
                        ),
                    }
                )

    if spreads_df is not None and len(spreads_df) >= 2 and "Win_Sum_Fixed" in spreads_df.columns:
        sdf = spreads_df.sort_values("trade_date").reset_index(drop=True)
        if "is_frozen_holiday" in sdf.columns:
            sdf = sdf[~sdf["is_frozen_holiday"]].reset_index(drop=True)
        valid = sdf.dropna(subset=["Win_Sum_Fixed"])
        if len(valid) >= 2:
            last_row = valid.iloc[-1]
            curr = float(last_row["Win_Sum_Fixed"])
            label = str(last_row.get("Win_Sum_Fixed_Label") or "Win-Sum Fixed")
            chg = _safe_float(last_row.get("Win_Sum_Fixed_Daily_Chg"), 3)
            if chg is None:
                chg = float(curr - valid.iloc[-2]["Win_Sum_Fixed"])
            diffs = pd.to_numeric(valid["Win_Sum_Fixed_Daily_Chg"], errors="coerce").dropna().tail(
                30
            )
            std = float(diffs.std()) if len(diffs) >= 5 else 0.0
            z = abs(chg) / std if std > 1e-6 else 0.0
            candidates.append(
                {
                    "metric": f"Fixed Spread ({label})",
                    "category": "Storage Economics",
                    "value": round(curr, 2),
                    "delta": round(chg, 2),
                    "unit": "EUR/MWh",
                    "value_str": f"{curr:+.2f} EUR/MWh",
                    "delta_str": f"{chg:+.2f} EUR/MWh d/d",
                    "direction": "up" if chg > 0 else ("down" if chg < 0 else "flat"),
                    "z_score": round(z, 2),
                    "commentary": (
                        f"Roll-free {label} closed at {curr:+.2f} EUR/MWh ({chg:+.2f} d/d; "
                        f"negative print signals summer-above-winter refill inversion)."
                    ),
                }
            )

    candidates.sort(key=lambda item: (item["z_score"], abs(item["delta"])), reverse=True)
    top3 = candidates[:3]
    for idx, item in enumerate(top3, start=1):
        item["rank"] = idx
    return top3


def _compute_fallback_trade_pitch(
    market_strip: dict[str, Any],
    curve_df: pd.DataFrame | None,
    spreads_df: pd.DataFrame | None,
) -> dict[str, Any]:
    """Generate a deterministic, VaR-sized desk trade pitch grounded in Silver data."""
    win_sum = market_strip.get("win_sum_fixed")
    win_sum_label = market_strip.get("win_sum_label") or "Win27-Sum27"
    m1 = market_strip.get("m1")
    fullness = market_strip.get("storage_fullness_pct")

    # Compute 10 MW 1-day historical VaR from clean daily changes
    # 10 MW seasonal strip (~182 days) = 10 * 24 * 182 = 43,680 MWh
    # 10 MW monthly contract (~30 days) = 10 * 24 * 30 = 7,200 MWh
    var95_mwh = 1.15
    var99_mwh = 1.85
    contract_mwh = 43_680.0
    is_spread_trade = win_sum is not None

    if is_spread_trade and spreads_df is not None and "Win_Sum_Fixed_Daily_Chg" in spreads_df:
        chg = pd.to_numeric(spreads_df["Win_Sum_Fixed_Daily_Chg"], errors="coerce").dropna()
        if len(chg) >= 15:
            var95_mwh = round(float(np.percentile(chg.abs(), 95)), 2)
            var99_mwh = round(float(np.percentile(chg.abs(), 99)), 2)
    elif curve_df is not None and "M1" in curve_df:
        contract_mwh = 7_200.0
        chg = pd.to_numeric(curve_df["M1"], errors="coerce").diff().dropna()
        if len(chg) >= 15:
            var95_mwh = round(float(np.percentile(chg.abs(), 95)), 2)
            var99_mwh = round(float(np.percentile(chg.abs(), 99)), 2)

    var95_eur = round(var95_mwh * contract_mwh)
    var99_eur = round(var99_mwh * contract_mwh)

    if win_sum is not None and win_sum < -1.0:
        entry = round(float(win_sum), 2)
        target = round(entry - 2.50, 2) if (fullness is not None and fullness < 72.0) else round(
            entry + 2.50, 2
        )
        if fullness is not None and fullness < 72.0:
            bias = "SHORT Win-Sum (Long Summer Refill Tightness)"
            stop = round(entry + 1.50, 2)
            rationale = (
                f"NL storage enters winter at {fullness:.1f}% fullness with {win_sum_label} "
                f"already inverted at {entry:+.2f} EUR/MWh. Low carry-in stocks raise mandatory "
                "summer refill urgency and keep forward summer bidding supported vs winter."
            )
        else:
            bias = "LONG Win-Sum (Mean-Reversion to Injection Carry)"
            stop = round(entry - 1.50, 2)
            rationale = (
                f"{win_sum_label} trades at {entry:+.2f} EUR/MWh despite comfortable storage "
                "trajectory, pricing extreme summer stress above historical storage-convexity norm."
            )
        return {
            "title": f"{win_sum_label} Seasonal Storage-Economics Spread",
            "bias": bias,
            "instrument": f"TTF {win_sum_label} (10 MW · 43,680 MWh)",
            "entry": f"{entry:+.2f} EUR/MWh",
            "target": f"{target:+.2f} EUR/MWh",
            "stop": f"{stop:+.2f} EUR/MWh",
            "var_10mw_95_eur_mwh": var95_mwh,
            "var_10mw_95_eur": var95_eur,
            "var_10mw_99_eur": var99_eur,
            "horizon": "2–6 weeks (pre-EoW trajectory repricing)",
            "rationale": rationale,
            "catalysts": [
                "15-day ECMWF/GFS HDD revision driving NL LDZ withdrawal acceleration",
                "EU/NL AGSI+ weekly stock trajectory vs 30% EoW deliverability ratchet",
                "Unplanned Norwegian Gassco/REMIT exit reductions or LNG cargo diversion to Asia",
            ],
            "invalidation": [
                "Sustained mild NWE forecast (>2°C above 30Y norm) collapsing heating draws",
                "Surge in USGC/Qatari LNG sendout (>750 GWh/d at Gate + EemsEnergy)",
                f"Daily close beyond stop level ({stop:+.2f} EUR/MWh)",
            ],
        }

    m1_val = float(m1) if m1 is not None else 40.0
    return {
        "title": "TTF Front-Month (M1) Fundamental Regime Positioning",
        "bias": "NEUTRAL / WATCH (Awaiting Model Suite Enrichment)",
        "instrument": "TTF M1 (10 MW · 7,200 MWh)",
        "entry": f"{m1_val:.2f} EUR/MWh",
        "target": f"{m1_val + 3.00:.2f} EUR/MWh",
        "stop": f"{max(1.0, m1_val - 2.00):.2f} EUR/MWh",
        "var_10mw_95_eur_mwh": var95_mwh,
        "var_10mw_95_eur": var95_eur,
        "var_10mw_99_eur": var99_eur,
        "horizon": "1–3 weeks",
        "rationale": (
            "Baseline Silver balance and forward curve metrics staged cleanly. Run `ttf-gas model` "
            "to populate full 6-model quantitative conviction and switching-corridor signals."
        ),
        "catalysts": [
            "ECMWF 00z->12z HDD ensemble shift",
            "Weekly NL-GTS vs EU-27 AGSI storage balance",
        ],
        "invalidation": [
            "Break outside fuel-switching corridor or unplanned supply restoration",
        ],
    }


def synthesize_brief_from_silver(
    balance_df: pd.DataFrame,
    curve_df: pd.DataFrame | None = None,
    spreads_df: pd.DataFrame | None = None,
    *,
    pandera_verified: bool = False,
    sample_mode: bool = False,
) -> dict[str, Any]:
    """Synthesize a clean, schema-aligned ``desk_brief_latest.json`` from Silver/Sample data."""
    now_utc = datetime.now(UTC).strftime("%Y-%m-%d %H:%M UTC")
    bal = balance_df.copy()
    bal["Date"] = pd.to_datetime(bal["Date"])
    bal = bal.sort_values("Date").reset_index(drop=True)
    last_bal = bal.iloc[-1]
    prev_bal = bal.iloc[-2] if len(bal) >= 2 else last_bal

    recon = compute_storage_reconciliation(bal)
    as_of_balance = recon["latest_date"]
    as_of_curve: str | None = None

    da_val = m1_val = m1_chg = q1_val = y1_val = None
    m1_m2_val = win_sum_val = win_sum_chg = None
    win_sum_label = "Win27-Sum27"

    if curve_df is not None and len(curve_df) > 0:
        cdf = curve_df.copy()
        cdf["trade_date"] = pd.to_datetime(cdf["trade_date"])
        cdf = cdf.sort_values("trade_date").reset_index(drop=True)
        if "is_clean_trading_day" in cdf.columns:
            clean = cdf[cdf["is_clean_trading_day"]].reset_index(drop=True)
            if len(clean) > 0:
                cdf = clean
        last_c = cdf.iloc[-1]
        prev_c = cdf.iloc[-2] if len(cdf) >= 2 else last_c
        as_of_curve = pd.Timestamp(last_c["trade_date"]).strftime("%Y-%m-%d")
        da_val = _safe_float(last_c.get("DA"), 2)
        m1_val = _safe_float(last_c.get("M1"), 2)
        prev_m1 = _safe_float(prev_c.get("M1"), 2)
        if m1_val is not None and prev_m1 is not None:
            m1_chg = round(m1_val - prev_m1, 2)
        q1_val = _safe_float(last_c.get("Q1"), 2)
        y1_val = _safe_float(last_c.get("Y1"), 2)

    if spreads_df is not None and len(spreads_df) > 0:
        sdf = spreads_df.copy()
        sdf["trade_date"] = pd.to_datetime(sdf["trade_date"])
        sdf = sdf.sort_values("trade_date").reset_index(drop=True)
        if "is_frozen_holiday" in sdf.columns:
            clean_s = sdf[~sdf["is_frozen_holiday"]].reset_index(drop=True)
            if len(clean_s) > 0:
                sdf = clean_s
        last_s = sdf.iloc[-1]
        if as_of_curve is None:
            as_of_curve = pd.Timestamp(last_s["trade_date"]).strftime("%Y-%m-%d")
        m1_m2_val = _safe_float(last_s.get("M1_M2"), 2)
        win_sum_val = _safe_float(last_s.get("Win_Sum_Fixed"), 2)
        win_sum_chg = _safe_float(last_s.get("Win_Sum_Fixed_Daily_Chg"), 2)
        if pd.notna(last_s.get("Win_Sum_Fixed_Label")):
            win_sum_label = str(last_s["Win_Sum_Fixed_Label"])

    fullness = _safe_float(last_bal.get("Storage_Fullness_Pct"), 2)
    prev_fullness = _safe_float(prev_bal.get("Storage_Fullness_Pct"), 2)
    fullness_chg = (
        round(fullness - prev_fullness, 2)
        if fullness is not None and prev_fullness is not None
        else None
    )

    market_strip: dict[str, Any] = {
        "da": da_val,
        "m1": m1_val,
        "m1_chg": m1_chg,
        "m1_m2": m1_m2_val,
        "q1": q1_val,
        "y1": y1_val,
        "win_sum_fixed": win_sum_val,
        "win_sum_label": win_sum_label,
        "win_sum_chg": win_sum_chg,
        "storage_fullness_pct": fullness,
        "storage_fullness_chg": fullness_chg,
        "gas_in_storage_twh": _safe_float(last_bal.get("Storage_Gas_In_Storage_TWh"), 2),
        "wgv_twh": _safe_float(last_bal.get("Storage_Working_Gas_Volume_TWh"), 2),
        "supply_total_gwh": _safe_float(last_bal.get("Supply_Total"), 1),
        "demand_total_gwh": _safe_float(last_bal.get("Demand_Total"), 1),
        "lng_sendout_gwh": _safe_float(last_bal.get("LNG_Sendout"), 1),
        "ldz_demand_gwh": _safe_float(last_bal.get("LDZ_Demand"), 1),
        "g2p_gwh": _safe_float(last_bal.get("GasToPower"), 1),
        "storage_net_gwh": _safe_float(last_bal.get("Storage_Net"), 1),
        "uig_gwh": _safe_float(last_bal.get("UIG"), 1),
    }

    top_movers = _compute_top_movers(bal, curve_df, spreads_df)
    trade_pitch = _compute_fallback_trade_pitch(market_strip, curve_df, spreads_df)

    models_stub: dict[str, dict[str, Any]] = {}
    for spec in MODEL_SPECS:
        models_stub[spec["id"]] = {
            "status": "pending_model_run",
            "title": spec["title"],
            "figure": f"figures/{spec['figure_stem']}.json",
            "note": "Run `ttf-gas model` to populate full quantitative model outputs and charts.",
        }

    return {
        "generated_utc": now_utc,
        "as_of_balance_date": as_of_balance,
        "as_of_curve_date": as_of_curve or as_of_balance,
        "source_mode": "sample_fallback" if sample_mode else "silver_fallback",
        "pandera_verified": bool(pandera_verified),
        "max_balance_residual_gwh": recon["max_balance_residual_gwh"],
        "row_count": int(len(bal)),
        "market_strip": market_strip,
        "top_movers": top_movers,
        "models": models_stub,
        "trade_pitch": trade_pitch,
        "storage_reconciliation": recon,
    }


def normalize_brief_for_ui(raw: dict[str, Any]) -> dict[str, Any]:
    """Return a copy of ``desk_brief_latest.json`` augmented with clean UI display rows.

    Preserves all original keys emitted by ``ttf_gas.models.brief_summary`` while ensuring
    every template and Typst field has deterministic fallback values.
    """
    brief = dict(raw)
    ms = dict(brief.get("market_strip") or {})

    def _pick(d: dict[str, Any], *keys: str) -> Any:
        for k in keys:
            if k in d and d[k] is not None:
                return d[k]
        return None

    m1 = _safe_float(_pick(ms, "m1", "ttf_m1_eur_mwh", "TTF_M1"), 2)
    m1_chg = _safe_float(_pick(ms, "m1_chg", "ttf_m1_chg_eur_mwh", "m1_daily_chg"), 2)
    da = _safe_float(_pick(ms, "da", "ttf_da_eur_mwh", "TTF_DA"), 2)
    m1_m2 = _safe_float(_pick(ms, "m1_m2", "M1_M2"), 2)
    q1 = _safe_float(_pick(ms, "q1", "ttf_q1_eur_mwh", "Q1"), 2)
    y1 = _safe_float(_pick(ms, "y1", "ttf_y1_eur_mwh", "Y1"), 2)
    win_sum = _safe_float(_pick(ms, "win_sum_fixed", "Win_Sum_Fixed", "win_sum_eur_mwh"), 2)
    win_sum_chg = _safe_float(_pick(ms, "win_sum_chg", "Win_Sum_Fixed_Daily_Chg"), 2)
    win_sum_label = str(_pick(ms, "win_sum_label", "Win_Sum_Fixed_Label") or "Win-Sum Fixed")
    fullness = _safe_float(_pick(ms, "storage_fullness_pct", "nl_storage_fullness_pct"), 2)
    fullness_chg = _safe_float(_pick(ms, "storage_fullness_chg", "nl_storage_fullness_chg"), 2)
    gas_twh = _safe_float(_pick(ms, "gas_in_storage_twh", "nl_gas_in_storage_twh"), 2)
    wgv_twh = _safe_float(_pick(ms, "wgv_twh", "nl_wgv_twh"), 2)
    supply = _safe_float(_pick(ms, "supply_total_gwh", "Supply_Total"), 1)
    demand = _safe_float(_pick(ms, "demand_total_gwh", "Demand_Total"), 1)
    lng = _safe_float(_pick(ms, "lng_sendout_gwh", "LNG_Sendout"), 1)
    stor_net = _safe_float(_pick(ms, "storage_net_gwh", "Storage_Net"), 1)
    uig = _safe_float(_pick(ms, "uig_gwh", "UIG"), 1)

    ms.update(
        {
            "da": da,
            "m1": m1,
            "m1_chg": m1_chg,
            "m1_m2": m1_m2,
            "q1": q1,
            "y1": y1,
            "win_sum_fixed": win_sum,
            "win_sum_label": win_sum_label,
            "win_sum_chg": win_sum_chg,
            "storage_fullness_pct": fullness,
            "storage_fullness_chg": fullness_chg,
            "gas_in_storage_twh": gas_twh,
            "wgv_twh": wgv_twh,
            "supply_total_gwh": supply,
            "demand_total_gwh": demand,
            "lng_sendout_gwh": lng,
            "storage_net_gwh": stor_net,
            "uig_gwh": uig,
        }
    )
    brief["market_strip"] = ms

    brief["display_kpis"] = [
        {
            "label": "TTF Front Month (M1)",
            "value": _fmt_num(m1, 2, suffix=" €/MWh"),
            "sub": f"d/d {_fmt_num(m1_chg, 2, signed=True)} · DA {_fmt_num(da, 2)}",
            "tone": "pos" if (m1_chg or 0) > 0 else ("neg" if (m1_chg or 0) < 0 else ""),
        },
        {
            "label": f"Fixed Spread ({win_sum_label})",
            "value": _fmt_num(win_sum, 2, signed=True, suffix=" €/MWh"),
            "sub": (
                f"d/d {_fmt_num(win_sum_chg, 2, signed=True)} · "
                f"M1-M2 {_fmt_num(m1_m2, 2, signed=True)}"
            ),
            "tone": "neg" if (win_sum or 0) < 0 else "pos",
        },
        {
            "label": "NL AGSI Storage Fill",
            "value": _fmt_num(fullness, 2, suffix="%"),
            "sub": (
                f"{_fmt_num(gas_twh, 1)} / {_fmt_num(wgv_twh, 1)} TWh "
                f"(d/d {_fmt_num(fullness_chg, 2, signed=True)} pp)"
            ),
            "tone": "warn-txt" if (fullness is not None and fullness < 70.0) else "accent-txt",
        },
        {
            "label": "NL LNG Sendout",
            "value": _fmt_num(lng, 0, suffix=" GWh/d"),
            "sub": f"Supply {_fmt_num(supply, 0)} · Demand {_fmt_num(demand, 0)} GWh/d",
            "tone": "pos",
        },
        {
            "label": "GTS Net Storage Flow",
            "value": _fmt_num(stor_net, 0, signed=True, suffix=" GWh/d"),
            "sub": f"(+ withdrawal / - injection) · UIG {_fmt_num(uig, 1, signed=True)}",
            "tone": "accent-txt",
        },
    ]

    brief["strip_table_rows"] = [
        {
            "contract": "TTF Day-Ahead (DA)",
            "level": _fmt_num(da, 2),
            "unit": "EUR/MWh",
            "note": "Spot OTC close",
        },
        {
            "contract": "TTF Front Month (M1)",
            "level": _fmt_num(m1, 2),
            "unit": "EUR/MWh",
            "note": f"1d chg: {_fmt_num(m1_chg, 2, signed=True)} EUR/MWh",
        },
        {
            "contract": "Prompt Spread (M1-M2)",
            "level": _fmt_num(m1_m2, 2, signed=True),
            "unit": "EUR/MWh",
            "note": "Front-month roll carry",
        },
        {
            "contract": f"Fixed Seasonal ({win_sum_label})",
            "level": _fmt_num(win_sum, 2, signed=True),
            "unit": "EUR/MWh",
            "note": f"Roll-free 1d chg: {_fmt_num(win_sum_chg, 2, signed=True)}",
        },
        {
            "contract": "Front Quarter (Q1) / Cal (Y1)",
            "level": f"{_fmt_num(q1, 2)} / {_fmt_num(y1, 2)}",
            "unit": "EUR/MWh",
            "note": "MWh-weighted curve",
        },
        {
            "contract": "NL Storage Fullness (AGSI)",
            "level": _fmt_num(fullness, 2, suffix="%"),
            "unit": "TWh / %",
            "note": f"{_fmt_num(gas_twh, 2)} TWh in stock (WGV {_fmt_num(wgv_twh, 1)} TWh)",
        },
        {
            "contract": "NL Physical Balance (Sup / Dem)",
            "level": f"{_fmt_num(supply, 0)} / {_fmt_num(demand, 0)}",
            "unit": "GWh/d",
            "note": (
                f"Net Stor {_fmt_num(stor_net, 0, signed=True)} · "
                f"UIG {_fmt_num(uig, 1, signed=True)}"
            ),
        },
    ]

    # Normalize top_movers list defensively
    raw_movers = brief.get("top_movers") or []
    norm_movers: list[dict[str, Any]] = []
    for idx, mv in enumerate(raw_movers[:3], start=1):
        if isinstance(mv, dict):
            metric = mv.get("metric") or mv.get("name") or mv.get("title") or f"Mover #{idx}"
            delta = mv.get("delta_str") or mv.get("change") or mv.get("delta") or "—"
            commentary = mv.get("commentary") or mv.get("detail") or mv.get("summary") or ""
            norm_movers.append(
                {
                    "rank": mv.get("rank", idx),
                    "metric": str(metric),
                    "category": str(mv.get("category") or mv.get("group") or "Desk Signal"),
                    "value_str": str(mv.get("value_str") or mv.get("value") or "—"),
                    "delta_str": str(delta),
                    "direction": str(mv.get("direction") or "flat"),
                    "commentary": str(commentary),
                }
            )
    brief["top_movers"] = norm_movers

    # Normalize trade pitch defensively
    tp = dict(brief.get("trade_pitch") or {})
    brief["trade_pitch"] = {
        "title": str(tp.get("title") or "TTF Fundamental Spread Positioning"),
        "bias": str(tp.get("bias") or tp.get("direction") or "ACTIVE MONITOR"),
        "instrument": str(tp.get("instrument") or tp.get("contract") or "TTF M1 / Win-Sum"),
        "entry": str(tp.get("entry") or "Market"),
        "target": str(tp.get("target") or "—"),
        "stop": str(tp.get("stop") or "—"),
        "var_10mw_95_eur": tp.get("var_10mw_95_eur") or tp.get("var_10mw_eur") or "—",
        "var_10mw_99_eur": tp.get("var_10mw_99_eur") or "—",
        "var_10mw_95_eur_mwh": tp.get("var_10mw_95_eur_mwh") or "—",
        "horizon": str(tp.get("horizon") or "2–6 weeks"),
        "rationale": str(tp.get("rationale") or tp.get("thesis") or ""),
        "catalysts": list(tp.get("catalysts") or []),
        "invalidation": list(tp.get("invalidation") or []),
    }

    return brief


def load_or_synthesize_brief(
    settings: Settings,
    *,
    balance_df: pd.DataFrame,
    sample: bool = False,
    pandera_verified: bool = False,
) -> dict[str, Any]:
    """Load ``data/gold/desk_brief_latest.json`` if available, else synthesize from Silver."""
    store = MedallionStore(settings.data_dir)  # type: ignore[arg-type]
    gold_brief_path = settings.gold_dir / "desk_brief_latest.json"

    if not sample and gold_brief_path.is_file():
        raw = json.loads(gold_brief_path.read_text(encoding="utf-8"))
        if "storage_reconciliation" not in raw:
            raw["storage_reconciliation"] = compute_storage_reconciliation(balance_df)
        raw.setdefault("pandera_verified", bool(pandera_verified))
        raw.setdefault("row_count", int(len(balance_df)))
        return normalize_brief_for_ui(raw)

    layer = "sample" if sample else "silver"
    curve_df = (
        store.read(layer, "ttf_curve_clean") if store.exists(layer, "ttf_curve_clean") else None
    )
    spreads_df = (
        store.read(layer, "ttf_spreads_fixed") if store.exists(layer, "ttf_spreads_fixed") else None
    )

    synthesized = synthesize_brief_from_silver(
        balance_df=balance_df,
        curve_df=curve_df,
        spreads_df=spreads_df,
        pandera_verified=pandera_verified,
        sample_mode=sample,
    )
    return normalize_brief_for_ui(synthesized)


def build_status_payload(
    *,
    brief: dict[str, Any],
    build_mode: str,
    sample: bool,
    models_available: list[str],
    pdf_available: bool,
) -> dict[str, Any]:
    """Build ``status.json`` for live portal badges and GitHub 60-day schedule keepalive."""
    return {
        "last_updated_utc": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "pandera_verified": bool(brief.get("pandera_verified", False)),
        "balance_last_date": brief.get("as_of_balance_date"),
        "curve_last_date": brief.get("as_of_curve_date"),
        "row_count": int(brief.get("row_count") or 0),
        "max_residual_gwh": float(brief.get("max_balance_residual_gwh") or 0.0),
        "build_mode": build_mode,
        "sample_mode": bool(sample),
        "models_available": models_available,
        "pdf_available": bool(pdf_available),
    }


def write_json_atomic(path: Path, payload: dict[str, Any]) -> Path:
    """Write JSON atomically with UTF-8 encoding."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    tmp.replace(path)
    return path
