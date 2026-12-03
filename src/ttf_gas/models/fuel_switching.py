"""Model 3 — Coal-to-Gas Fuel-Switching Corridor & G2P Residual Load Regression.

Computes 4 exact merit-order switching rungs using e_g = 0.202, e_c = 0.341 tCO2/MWh_th
and delta_VOM across (48%/42%, 52%/40%, 55%/38%, 58%/36%) efficiencies, overlays TTF
DA/M1/Q1/Y1, and fits a Gas-to-Power residual load & CSS-CDS regression.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import statsmodels.api as sm
from plotly.subplots import make_subplots

from ttf_gas.models.runner import (
    PALETTE,
    apply_desk_theme,
    load_core_inputs,
    load_optional_silver,
    save_figure,
)
from ttf_gas.storage.medallion import MedallionStore

E_GAS = 0.202  # tCO2 / MWh_th
E_COAL = 0.341  # tCO2 / MWh_th
COAL_MWH_PER_TONNE = 6.978  # API2 NAR 6,000 kcal/kg = 6.978 MWh_th / metric tonne

# (label, eta_gas, eta_coal, delta_vom_eur_mwh_th)
SWITCHING_RUNGS: tuple[tuple[str, float, float, float], ...] = (
    ("switch_soft_floor", 0.48, 0.42, 1.20),  # 48% old CCGT vs 42% modern coal
    ("switch_mid_low", 0.52, 0.40, 1.30),  # 52% CCGT vs 40% coal
    ("switch_mid_high", 0.55, 0.38, 1.38),  # 55% CCGT vs 38% coal
    ("switch_soft_ceiling", 0.58, 0.36, 1.45),  # 58% modern CCGT vs 36% old coal
)

# Published historical annual reference anchors (used ONLY when cross_commodity_daily is absent)
# Format: year -> (API2 Coal USD/t, EU ETS EUA EUR/t, EUR/USD)
_OFFLINE_REFERENCE_ANCHORS: dict[int, tuple[float, float, float]] = {
    2016: (60.0, 5.4, 1.11),
    2017: (84.0, 5.8, 1.13),
    2018: (92.0, 15.9, 1.18),
    2019: (61.0, 24.9, 1.12),
    2020: (50.0, 24.7, 1.14),
    2021: (120.0, 53.5, 1.18),
    2022: (290.0, 81.2, 1.05),
    2023: (128.0, 85.3, 1.08),
    2024: (113.0, 65.5, 1.08),
    2025: (112.0, 71.0, 1.08),
    2026: (115.0, 68.0, 1.08),
}


def _offline_reference_series(dates: pd.Series) -> pd.DataFrame:
    """Build smooth historical benchmark anchors when live cross-commodity table is absent."""
    anchor_dates = pd.to_datetime([f"{y}-07-01" for y in sorted(_OFFLINE_REFERENCE_ANCHORS)])
    anchor_ts = anchor_dates.astype("int64").to_numpy(dtype=float)
    target_ts = pd.to_datetime(dates).astype("int64").to_numpy(dtype=float)

    coal_pts = np.array(
        [_OFFLINE_REFERENCE_ANCHORS[y][0] for y in sorted(_OFFLINE_REFERENCE_ANCHORS)]
    )
    eua_pts = np.array(
        [_OFFLINE_REFERENCE_ANCHORS[y][1] for y in sorted(_OFFLINE_REFERENCE_ANCHORS)]
    )
    fx_pts = np.array(
        [_OFFLINE_REFERENCE_ANCHORS[y][2] for y in sorted(_OFFLINE_REFERENCE_ANCHORS)]
    )

    return pd.DataFrame(
        {
            "Date": dates.values,
            "coal_api2_usd_t": np.interp(target_ts, anchor_ts, coal_pts),
            "eua_eur_t": np.interp(target_ts, anchor_ts, eua_pts),
            "eurusd": np.interp(target_ts, anchor_ts, fx_pts),
        }
    )


def compute_switching_corridor(
    dates: pd.Series,
    cross_df: pd.DataFrame | None = None,
) -> tuple[pd.DataFrame, str]:
    """Compute the 4 exact coal-to-gas switching rungs and return (df, data_mode)."""
    ref = _offline_reference_series(dates)
    data_mode = "balance_curve_only"

    if cross_df is not None and not cross_df.empty:
        c = cross_df.copy()
        date_col = "trade_date" if "trade_date" in c.columns else "Date"
        if date_col in c.columns:
            c["Date"] = pd.to_datetime(c[date_col])
            c = c.sort_values("Date").drop_duplicates("Date", keep="last")
            keep_cols = [
                col for col in ("coal_api2_usd_t", "eua_eur_t", "eurusd") if col in c.columns
            ]
            if keep_cols:
                merged = pd.merge_asof(
                    ref[["Date"]].sort_values("Date"),
                    c[["Date", *keep_cols]],
                    on="Date",
                    direction="backward",
                )
                has_live_eua = (
                    "eua_eur_t" in merged.columns and merged["eua_eur_t"].notna().sum() >= 10
                )
                has_live_coal = (
                    "coal_api2_usd_t" in merged.columns
                    and merged["coal_api2_usd_t"].notna().sum() >= 10
                )
                if has_live_eua or has_live_coal:
                    data_mode = "live_enriched"
                for col in keep_cols:
                    ref[col] = merged[col].combine_first(ref[col])

    p_coal_mwh = (ref["coal_api2_usd_t"] / np.maximum(ref["eurusd"], 0.5)) / COAL_MWH_PER_TONNE
    p_eua = ref["eua_eur_t"]
    ref["coal_eur_mwh_th"] = p_coal_mwh

    for name, eta_g, eta_c, delta_vom in SWITCHING_RUNGS:
        ratio = eta_g / eta_c
        ref[name] = ratio * p_coal_mwh + (ratio * E_COAL - E_GAS) * p_eua + delta_vom

    return ref, data_mode


def run_fuel_switching(store: MedallionStore, *, sample: bool = False) -> dict[str, Any]:
    """Run Model 3: Coal-to-Gas Fuel-Switching Corridor & G2P Residual Load Regression."""
    balance_df, curve_df, _ = load_core_inputs(store, sample=sample)
    cross_df = load_optional_silver(store, "cross_commodity_daily", sample=sample)
    power_df = load_optional_silver(store, "power_fundamentals_daily", sample=sample)

    # Align daily calendar across balance and clean curve
    curve_cols = [c for c in ("DA", "M1", "Q1", "Y1", "Y2") if c in curve_df.columns]
    clean_c = (
        curve_df.loc[curve_df["is_clean_trading_day"], ["trade_date", *curve_cols]]
        .rename(columns={"trade_date": "Date"})
        .sort_values("Date")
    )

    df = balance_df[["Date", "GasToPower", "LDZ_Demand"]].copy().sort_values("Date")
    df = pd.merge_asof(df, clean_c, on="Date", direction="backward")
    for col in curve_cols:
        df[col] = df[col].bfill()

    sw_df, sw_mode = compute_switching_corridor(df["Date"], cross_df)
    df = df.merge(sw_df, on="Date", how="left")

    # Switching corridor percentile: 0% = Soft Floor, 100% = Soft Ceiling, >100% = above ceiling
    band_width = np.maximum(df["switch_soft_ceiling"] - df["switch_soft_floor"], 1.0)
    for tenor in ("DA", "M1", "Q1", "Y1"):
        if tenor in df.columns:
            df[f"{tenor.lower()}_corridor_pct"] = (
                100.0 * (df[tenor] - df["switch_soft_floor"]) / band_width
            )

    # Clean Spark Spread minus Clean Dark Spread (EUR/MWh_e): P_power cancels out!
    # Positive => gas cheaper than coal in power merit order (mid-high 55% CCGT vs 38% coal)
    srmc_gas = df["M1"] / 0.55 + (E_GAS / 0.55) * df["eua_eur_t"]
    srmc_coal = df["coal_eur_mwh_th"] / 0.38 + (E_COAL / 0.38) * df["eua_eur_t"]
    df["css_minus_cds_eur_mwh_e"] = srmc_coal - srmc_gas

    # G2P Residual Load Regression
    g2p_mode = "balance_curve_only"
    has_power = (
        power_df is not None
        and not power_df.empty
        and "Date" in power_df.columns
        and "residual_load_gwh_e" in power_df.columns
    )
    if has_power and power_df is not None:
        pw = power_df.copy()
        pw["Date"] = pd.to_datetime(pw["Date"])
        if "country" in pw.columns and (pw["country"] == "NL").any():
            pw = pw[pw["country"] == "NL"].copy()
        pw = pw.sort_values("Date").drop_duplicates("Date", keep="last")
        pw_cols = [
            c
            for c in ("residual_load_gwh_e", "wind_gwh_e", "solar_gwh_e", "da_price_eur_mwh")
            if c in pw.columns
        ]
        df = df.merge(pw[["Date", *pw_cols]], on="Date", how="left")
        if df["residual_load_gwh_e"].notna().sum() >= 30:
            g2p_mode = "live_enriched"

    doy = df["Date"].dt.dayofyear.to_numpy(dtype=float)
    X_dict: dict[str, np.ndarray] = {
        "const": np.ones(len(df), dtype=float),
        "css_minus_cds": df["css_minus_cds_eur_mwh_e"].fillna(0.0).to_numpy(dtype=float),
        "sin_1": np.sin(2.0 * np.pi * doy / 365.25),
        "cos_1": np.cos(2.0 * np.pi * doy / 365.25),
        "sin_2": np.sin(4.0 * np.pi * doy / 365.25),
        "cos_2": np.cos(4.0 * np.pi * doy / 365.25),
    }
    dow = df["Date"].dt.dayofweek.to_numpy()
    for d in range(6):
        X_dict[f"dow_{d}"] = (dow == d).astype(float)

    if g2p_mode == "live_enriched":
        res_load = df["residual_load_gwh_e"].fillna(df["residual_load_gwh_e"].median())
        X_dict["residual_load_gwh_e"] = res_load.to_numpy(dtype=float)
        if "wind_gwh_e" in df.columns and "solar_gwh_e" in df.columns:
            vre = df["wind_gwh_e"].fillna(0.0) + df["solar_gwh_e"].fillna(0.0)
            thresh = float(vre.quantile(0.15))
            df["dunkelflaute_flag"] = (vre <= thresh).astype(int)
        else:
            df["dunkelflaute_flag"] = (res_load >= res_load.quantile(0.85)).astype(int)
    else:
        # Offline proxy: winter high-call G2P regime (no fabricated ENTSO-E wind/solar prints)
        df["residual_load_gwh_e"] = np.nan
        g2p_roll_q85 = df["GasToPower"].rolling(180, min_periods=30).quantile(0.85).bfill().ffill()
        is_winter = df["Date"].dt.month.isin([11, 12, 1, 2, 3])
        df["dunkelflaute_flag"] = ((df["GasToPower"] >= g2p_roll_q85) & is_winter).astype(int)

    X_dict["dunkelflaute_flag"] = df["dunkelflaute_flag"].to_numpy(dtype=float)
    X = pd.DataFrame(X_dict, index=df.index)
    y = df["GasToPower"].astype(float).to_numpy()
    res = sm.OLS(y, X).fit(cov_type="HC3")

    df["g2p_fitted_gwh_d"] = np.maximum(0.0, res.predict(X).to_numpy(dtype=float))
    df["g2p_resid_gwh_d"] = df["GasToPower"] - df["g2p_fitted_gwh_d"]

    data_mode = (
        "live_enriched"
        if (sw_mode == "live_enriched" or g2p_mode == "live_enriched")
        else "balance_curve_only"
    )
    df["data_mode"] = data_mode

    parquet_path = store.write(df, "gold", "model_fuel_switching")

    # Latest curve snapshot (use very latest curve date for headline switching metrics!)
    latest_curve_row = clean_c.iloc[-1]
    latest_sw = compute_switching_corridor(pd.Series([latest_curve_row["Date"]]), cross_df)[0].iloc[
        0
    ]
    latest_m1 = float(latest_curve_row["M1"])
    latest_da = float(latest_curve_row["DA"]) if pd.notna(latest_curve_row.get("DA")) else latest_m1
    latest_q1 = float(latest_curve_row["Q1"]) if pd.notna(latest_curve_row.get("Q1")) else latest_m1
    latest_y1 = float(latest_curve_row["Y1"]) if pd.notna(latest_curve_row.get("Y1")) else latest_m1
    latest_y2 = float(latest_curve_row["Y2"]) if pd.notna(latest_curve_row.get("Y2")) else latest_y1
    floor_v = float(latest_sw["switch_soft_floor"])
    mid_lo_v = float(latest_sw["switch_mid_low"])
    mid_hi_v = float(latest_sw["switch_mid_high"])
    ceil_v = float(latest_sw["switch_soft_ceiling"])
    m1_pct = 100.0 * (latest_m1 - floor_v) / max(ceil_v - floor_v, 1.0)
    y1_pct = 100.0 * (latest_y1 - floor_v) / max(ceil_v - floor_v, 1.0)
    y2_pct = 100.0 * (latest_y2 - floor_v) / max(ceil_v - floor_v, 1.0)

    # Dark-mode 2-panel interactive Plotly figure
    plot_df = df[df["Date"] >= max(df["Date"].min(), pd.Timestamp("2021-01-01"))].copy()
    fig = make_subplots(
        rows=2,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.12,
        row_heights=[0.58, 0.42],
        subplot_titles=(
            "Coal-to-Gas Fuel-Switching Corridor (48%/42% Floor to 58%/36% Ceiling) vs TTF Curve",
            "NL Gas-to-Power Demand (Actual vs Residual-Load / Switching Fitted)",
        ),
    )

    # Shaded switching corridor
    fig.add_trace(
        go.Scatter(
            x=plot_df["Date"],
            y=plot_df["switch_soft_ceiling"],
            name="Soft Ceiling (58% CCGT vs 36% Coal)",
            line={"color": PALETTE["rose"], "width": 1.3, "dash": "dash"},
        ),
        row=1,
        col=1,
    )
    fig.add_trace(
        go.Scatter(
            x=plot_df["Date"],
            y=plot_df["switch_soft_floor"],
            name="Soft Floor (48% CCGT vs 42% Coal)",
            fill="tonexty",
            fillcolor="rgba(245, 158, 11, 0.14)",
            line={"color": PALETTE["emerald"], "width": 1.3, "dash": "dash"},
        ),
        row=1,
        col=1,
    )
    fig.add_trace(
        go.Scatter(
            x=plot_df["Date"],
            y=plot_df["switch_mid_high"],
            name="Mid-High (55% vs 38%)",
            line={"color": PALETTE["amber"], "width": 1.0, "dash": "dot"},
        ),
        row=1,
        col=1,
    )
    fig.add_trace(
        go.Scatter(
            x=plot_df["Date"],
            y=plot_df["switch_mid_low"],
            name="Mid-Low (52% vs 40%)",
            line={"color": PALETTE["slate"], "width": 1.0, "dash": "dot"},
        ),
        row=1,
        col=1,
    )

    # Overlay TTF DA, M1, Q1, Y1
    for col, color, width in (
        ("M1", PALETTE["cyan"], 2.1),
        ("Y1", PALETTE["violet"], 1.7),
        ("Q1", PALETTE["text"], 1.1),
        ("DA", PALETTE["slate"], 0.9),
    ):
        if col in plot_df.columns:
            fig.add_trace(
                go.Scatter(
                    x=plot_df["Date"],
                    y=plot_df[col],
                    name=f"TTF {col}",
                    line={"color": color, "width": width},
                ),
                row=1,
                col=1,
            )

    fig.add_trace(
        go.Scatter(
            x=plot_df["Date"],
            y=plot_df["GasToPower"],
            name="G2P Actual (GWh/d)",
            line={"color": PALETTE["cyan"], "width": 1.4},
        ),
        row=2,
        col=1,
    )
    fig.add_trace(
        go.Scatter(
            x=plot_df["Date"],
            y=plot_df["g2p_fitted_gwh_d"],
            name="G2P Fitted (GWh/d)",
            line={"color": PALETTE["amber"], "width": 1.6, "dash": "dash"},
        ),
        row=2,
        col=1,
    )

    fig.update_yaxes(title_text="EUR/MWh", row=1, col=1)
    fig.update_yaxes(title_text="GWh/d", row=2, col=1)

    zone_label = (
        "ABOVE CEILING (Max Coal Switch)"
        if m1_pct > 100.0
        else ("BELOW FLOOR (Max Gas Burn)" if m1_pct < 0.0 else "INSIDE CORRIDOR")
    )
    apply_desk_theme(
        fig,
        title="Model 3 — Coal-to-Gas Fuel-Switching Corridor & G2P Merit Order",
        subtitle=(
            f"Corridor: {floor_v:.1f}–{ceil_v:.1f} EUR/MWh | "
            f"M1 = {latest_m1:.2f} ({m1_pct:.0f}%, {zone_label}) | "
            f"G2P R² = {res.rsquared:.3f}"
        ),
        height=640,
    )
    fig_json, fig_png = save_figure(fig, store.gold_dir / "figures", "model3_fuel_switching")

    return {
        "model": "fuel_switching",
        "data_mode": data_mode,
        "row_count": len(df),
        "parquet_path": f"data/gold/{parquet_path.name}",
        "figure_json": f"data/gold/figures/{fig_json.name}",
        "figure_png": f"data/gold/figures/{fig_png.name}",
        "as_of_curve_date": latest_curve_row["Date"].strftime("%Y-%m-%d"),
        "switch_soft_floor_eur_mwh": round(floor_v, 2),
        "switch_mid_low_eur_mwh": round(mid_lo_v, 2),
        "switch_mid_high_eur_mwh": round(mid_hi_v, 2),
        "switch_soft_ceiling_eur_mwh": round(ceil_v, 2),
        "ttf_da_eur_mwh": round(latest_da, 2),
        "ttf_m1_eur_mwh": round(latest_m1, 2),
        "ttf_q1_eur_mwh": round(latest_q1, 2),
        "ttf_y1_eur_mwh": round(latest_y1, 2),
        "ttf_y2_eur_mwh": round(latest_y2, 2),
        "m1_corridor_pct": round(m1_pct, 1),
        "y1_corridor_pct": round(y1_pct, 1),
        "y2_corridor_pct": round(y2_pct, 1),
        "corridor_regime": zone_label,
        "latest_css_minus_cds_eur_mwh_e": round(float(df["css_minus_cds_eur_mwh_e"].iloc[-1]), 2),
        "g2p_r_squared": round(float(res.rsquared), 4),
        "g2p_css_cds_beta_gwh_per_eur": round(float(res.params.get("css_minus_cds", 0.0)), 3),
        "g2p_dunkelflaute_uplift_gwh_d": round(float(res.params.get("dunkelflaute_flag", 0.0)), 2),
        "g2p_residual_load_beta": (
            round(float(res.params["residual_load_gwh_e"]), 4)
            if "residual_load_gwh_e" in res.params.index
            else None
        ),
    }
