"""Model 5 — REMIT/Gassco Outage Elasticity & Global LNG Netback / Arb Matrix.

Combines:
1. Norwegian Outage Event Study: detects physical unplanned Import_NO drops (>2 sigma
   below 30d rolling median, plus REMIT/Gassco UMM outages when present) and estimates
   conditional Delta P_M1 per 100 GWh/d outage shock across season & storage regimes.
2. Global LNG Netback & Cargo Diversion Arb Matrix in both USD/MMBtu and EUR/MWh
   (ECB EUR/USD / 3.41214 conversion): USGC Full Breakeven, USGC Variable Shut-In Floor,
   ACER DES NW Europe Basis, and JKM - TTF Diversion Arb.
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

MMBTU_PER_MWH = 3.41214
USGC_FEEDGAS_MULT = 1.15
USGC_LIQ_USD = 2.50
USGC_FREIGHT_USD = 1.20
USGC_REGAS_USD = 0.45
ASIA_SHIPPING_DIFF_USD = 0.45  # Cape/Panama vs Atlantic freight differential (USD/MMBtu)

# Documented historical annual reference anchors used ONLY when cross_commodity_daily is absent
# Format: year -> (HH USD/MMBtu, EUR/USD, ACER DES discount EUR/MWh, JKM-TTF spread USD/MMBtu)
_OFFLINE_LNG_ANCHORS: dict[int, tuple[float, float, float, float]] = {
    2016: (2.52, 1.11, 0.45, 0.85),
    2017: (2.99, 1.13, 0.50, 0.90),
    2018: (3.15, 1.18, 0.55, 1.35),
    2019: (2.56, 1.12, 0.65, 0.95),
    2020: (2.03, 1.14, 0.55, 0.90),
    2021: (3.89, 1.18, 1.20, 2.20),
    2022: (6.45, 1.05, 8.50, 1.50),
    2023: (2.54, 1.08, 1.85, 0.80),
    2024: (2.25, 1.08, 1.10, 0.75),
    2025: (3.45, 1.08, 1.15, 0.65),
    2026: (3.60, 1.08, 1.25, 0.55),
}


def _offline_lng_anchors(dates: pd.Series) -> pd.DataFrame:
    """Interpolated annual benchmark anchors for offline degradation (clearly flagged)."""
    years = sorted(_OFFLINE_LNG_ANCHORS)
    anchor_ts = pd.to_datetime([f"{y}-07-01" for y in years]).astype("int64").to_numpy(dtype=float)
    target_ts = pd.to_datetime(dates).astype("int64").to_numpy(dtype=float)
    return pd.DataFrame(
        {
            "Date": dates.values,
            "hh_usd_mmbtu": np.interp(
                target_ts, anchor_ts, [_OFFLINE_LNG_ANCHORS[y][0] for y in years]
            ),
            "eurusd": np.interp(target_ts, anchor_ts, [_OFFLINE_LNG_ANCHORS[y][1] for y in years]),
            "acer_basis_ref_eur_mwh": np.interp(
                target_ts, anchor_ts, [_OFFLINE_LNG_ANCHORS[y][2] for y in years]
            ),
            "jkm_spread_ref_usd": np.interp(
                target_ts, anchor_ts, [_OFFLINE_LNG_ANCHORS[y][3] for y in years]
            ),
        }
    )


def run_outage_lng_arb(store: MedallionStore, *, sample: bool = False) -> dict[str, Any]:
    """Run Model 5: REMIT/Gassco Outage Elasticity & Global LNG Netback Arb Matrix."""
    balance_df, curve_df, _ = load_core_inputs(store, sample=sample)
    outages_df = load_optional_silver(store, "outages_remit_daily", sample=sample)
    cross_df = load_optional_silver(store, "cross_commodity_daily", sample=sample)
    eu_lng_df = load_optional_silver(store, "eu_lng_daily", sample=sample)

    # 1. Detect Norwegian physical outage events (strictly causal trailing 30d median & std)
    bal = balance_df[["Date", "Import_NO", "LNG_Sendout", "Storage_Fullness_Pct"]].copy()
    bal = bal.sort_values("Date").reset_index(drop=True)

    no_shift = bal["Import_NO"].shift(1)
    bal["no_med_30d"] = no_shift.rolling(30, min_periods=7).median().bfill()
    bal["no_std_30d"] = no_shift.rolling(30, min_periods=7).std().bfill().fillna(10.0)
    bal["no_std_30d"] = np.maximum(bal["no_std_30d"], 5.0)
    bal["no_physical_drop_gwh_d"] = np.maximum(0.0, bal["no_med_30d"] - bal["Import_NO"])
    bal["is_no_outage_event"] = (bal["Import_NO"] < bal["no_med_30d"] - 2.0 * bal["no_std_30d"]) & (
        bal["no_physical_drop_gwh_d"] >= 20.0
    )

    # Merge optional REMIT / Gassco UMM outages
    has_remit = (
        outages_df is not None
        and not outages_df.empty
        and {"Date", "unavailable_gwh_d"}.issubset(outages_df.columns)
    )
    if has_remit and outages_df is not None:
        rem = outages_df.copy()
        rem["Date"] = pd.to_datetime(rem["Date"])
        rem_daily = rem.groupby("Date", as_index=False)["unavailable_gwh_d"].sum()
        rem_daily = rem_daily.rename(columns={"unavailable_gwh_d": "remit_unavail_gwh_d"})
        bal = bal.merge(rem_daily, on="Date", how="left")
        bal["remit_unavail_gwh_d"] = bal["remit_unavail_gwh_d"].fillna(0.0)
    else:
        bal["remit_unavail_gwh_d"] = 0.0

    bal["total_outage_shock_gwh_d"] = np.maximum(
        bal["no_physical_drop_gwh_d"].where(bal["is_no_outage_event"], 0.0),
        bal["remit_unavail_gwh_d"],
    )

    # Align with clean TTF M1 & compute roll-free daily M1 price change
    clean_c = curve_df.loc[curve_df["is_clean_trading_day"], ["trade_date", "M1"]].copy()
    clean_c = clean_c.sort_values("trade_date").reset_index(drop=True)
    is_roll = clean_c["trade_date"].dt.month != clean_c["trade_date"].shift(1).dt.month
    clean_c["dP_m1_eur_mwh"] = clean_c["M1"].diff().mask(is_roll)
    clean_c["dP_m1_pct"] = (clean_c["M1"].pct_change(fill_method=None) * 100.0).mask(is_roll)

    # Join daily balance onto M1 level (bfill weekends) & exact trading-day dP_m1
    df = pd.merge_asof(
        bal.sort_values("Date"),
        clean_c[["trade_date", "M1"]].rename(columns={"trade_date": "Date"}),
        on="Date",
        direction="backward",
    )
    df = df.merge(
        clean_c[["trade_date", "dP_m1_eur_mwh", "dP_m1_pct"]].rename(
            columns={"trade_date": "Date"}
        ),
        on="Date",
        how="left",
    )
    df["M1"] = df["M1"].bfill()

    # Conditional Outage Price Elasticity Regression on clean trading days (dP_M1 per 100 GWh/d)
    ev_df = clean_c.merge(
        bal[
            [
                "Date",
                "Import_NO",
                "no_physical_drop_gwh_d",
                "is_no_outage_event",
                "total_outage_shock_gwh_d",
                "Storage_Fullness_Pct",
            ]
        ].rename(columns={"Date": "trade_date"}),
        on="trade_date",
        how="inner",
    )
    ev_df = ev_df.dropna(subset=["dP_m1_eur_mwh"]).copy()
    ev_df["shock_100"] = ev_df["total_outage_shock_gwh_d"] / 100.0
    ev_df["is_winter"] = ev_df["trade_date"].dt.month.isin([10, 11, 12, 1, 2, 3]).astype(float)
    # Storage tightness indicator: positive when storage is below 60% fullness
    ev_df["tight_storage"] = np.maximum(0.0, (60.0 - ev_df["Storage_Fullness_Pct"]) / 20.0)
    ev_df["shock_x_winter"] = ev_df["shock_100"] * ev_df["is_winter"]
    ev_df["shock_x_tight"] = ev_df["shock_100"] * ev_df["tight_storage"]

    # Trim extreme >25 EUR/MWh 2022 war-shock days so elasticity reflects physical outages
    reg_ev = ev_df[ev_df["dP_m1_eur_mwh"].abs() <= 25.0].copy()
    base_elast = 0.0
    winter_elast = 0.0
    tight_elast = 0.0
    r2_elast = 0.0

    if len(reg_ev) >= 30 and (reg_ev["shock_100"] > 0).sum() >= 3:
        X_ev = pd.DataFrame(
            {
                "const": 1.0,
                "shock_100": reg_ev["shock_100"].to_numpy(dtype=float),
                "shock_x_winter": reg_ev["shock_x_winter"].to_numpy(dtype=float),
                "shock_x_tight": reg_ev["shock_x_tight"].to_numpy(dtype=float),
            },
            index=reg_ev.index,
        )
        y_ev = reg_ev["dP_m1_eur_mwh"].to_numpy(dtype=float)
        res_ev = sm.OLS(y_ev, X_ev).fit(cov_type="HC3")
        base_elast = float(res_ev.params.get("shock_100", 0.0))
        winter_elast = float(base_elast + res_ev.params.get("shock_x_winter", 0.0))
        tight_elast = float(winter_elast + res_ev.params.get("shock_x_tight", 0.0))
        r2_elast = float(res_ev.rsquared)

    # 2. Global LNG Netback / Arb Matrix (USD/MMBtu & EUR/MWh via EURUSD / 3.41214)
    anchors = _offline_lng_anchors(df["Date"])
    df = df.merge(anchors, on="Date", how="left")

    has_live_arb = False
    if cross_df is not None and not cross_df.empty:
        cc = cross_df.copy()
        dcol = "trade_date" if "trade_date" in cc.columns else "Date"
        if dcol in cc.columns:
            cc["Date"] = pd.to_datetime(cc[dcol])
            cc = cc.sort_values("Date").drop_duplicates("Date", keep="last")
            arb_cols = [
                col
                for col in (
                    "hh_usd_mmbtu",
                    "eurusd",
                    "acer_lng_des_eur_mwh",
                    "jkm_proxy_eur_mwh",
                    "jkm_usd_mmbtu",
                )
                if col in cc.columns
            ]
            if arb_cols:
                m_cc = pd.merge_asof(
                    df[["Date"]].sort_values("Date"),
                    cc[["Date", *arb_cols]],
                    on="Date",
                    direction="backward",
                )
                if "hh_usd_mmbtu" in m_cc.columns and m_cc["hh_usd_mmbtu"].notna().sum() >= 10:
                    has_live_arb = True
                for col in arb_cols:
                    if col in df.columns:
                        df[col] = m_cc[col].combine_first(df[col])
                    else:
                        df[col] = m_cc[col]

    # Exact unit conversions: USD/MMBtu <-> EUR/MWh
    eurusd = np.maximum(df["eurusd"].astype(float), 0.5)
    df["ttf_m1_usd_mmbtu"] = df["M1"] * eurusd / MMBTU_PER_MWH

    # USGC Netbacks (exact formulas)
    df["usgc_full_breakeven_usd_mmbtu"] = (
        USGC_FEEDGAS_MULT * df["hh_usd_mmbtu"] + USGC_LIQ_USD + USGC_FREIGHT_USD + USGC_REGAS_USD
    )
    df["usgc_var_shutin_usd_mmbtu"] = USGC_FEEDGAS_MULT * df["hh_usd_mmbtu"] + USGC_FREIGHT_USD
    df["usgc_full_breakeven_eur_mwh"] = df["usgc_full_breakeven_usd_mmbtu"] * MMBTU_PER_MWH / eurusd
    df["usgc_var_shutin_eur_mwh"] = df["usgc_var_shutin_usd_mmbtu"] * MMBTU_PER_MWH / eurusd
    df["usgc_netback_margin_usd_mmbtu"] = (
        df["ttf_m1_usd_mmbtu"] - df["usgc_full_breakeven_usd_mmbtu"]
    )

    # ACER DES NW Europe Basis = TTF_M1 - ACER_DES
    if "acer_lng_des_eur_mwh" in df.columns and df["acer_lng_des_eur_mwh"].notna().any():
        df["acer_des_eur_mwh"] = df["acer_lng_des_eur_mwh"].fillna(
            df["M1"] - df["acer_basis_ref_eur_mwh"]
        )
    else:
        df["acer_des_eur_mwh"] = np.maximum(1.0, df["M1"] - df["acer_basis_ref_eur_mwh"])
    df["acer_des_usd_mmbtu"] = df["acer_des_eur_mwh"] * eurusd / MMBTU_PER_MWH
    df["acer_des_basis_eur_mwh"] = df["M1"] - df["acer_des_eur_mwh"]

    # JKM - TTF Cargo Diversion Arb (net of Panama/Cape shipping differential)
    if "jkm_usd_mmbtu" in df.columns and df["jkm_usd_mmbtu"].notna().any():
        df["jkm_usd_mmbtu"] = df["jkm_usd_mmbtu"].fillna(
            df["ttf_m1_usd_mmbtu"] + df["jkm_spread_ref_usd"]
        )
    elif "jkm_proxy_eur_mwh" in df.columns and df["jkm_proxy_eur_mwh"].notna().any():
        jkm_from_eur = df["jkm_proxy_eur_mwh"] * eurusd / MMBTU_PER_MWH
        df["jkm_usd_mmbtu"] = jkm_from_eur.fillna(df["ttf_m1_usd_mmbtu"] + df["jkm_spread_ref_usd"])
    else:
        df["jkm_usd_mmbtu"] = df["ttf_m1_usd_mmbtu"] + df["jkm_spread_ref_usd"]

    df["jkm_eur_mwh"] = df["jkm_usd_mmbtu"] * MMBTU_PER_MWH / eurusd
    df["jkm_ttf_diversion_arb_usd_mmbtu"] = (
        df["jkm_usd_mmbtu"] - df["ttf_m1_usd_mmbtu"]
    ) - ASIA_SHIPPING_DIFF_USD
    df["jkm_ttf_diversion_arb_eur_mwh"] = (
        df["jkm_ttf_diversion_arb_usd_mmbtu"] * MMBTU_PER_MWH / eurusd
    )

    has_eu_lng = eu_lng_df is not None and not eu_lng_df.empty
    data_mode = (
        "live_enriched" if (has_remit or has_live_arb or has_eu_lng) else "balance_curve_only"
    )
    df["data_mode"] = data_mode

    parquet_path = store.write(df, "gold", "model_outage_lng_arb")

    # Latest curve-date LNG netback snapshot (aligned with very latest curve M1!)
    latest_c = clean_c.iloc[-1]
    latest_m1 = float(latest_c["M1"])
    latest_fx = float(df["eurusd"].iloc[-1])
    latest_hh = float(df["hh_usd_mmbtu"].iloc[-1])
    latest_ttf_usd = latest_m1 * latest_fx / MMBTU_PER_MWH
    latest_usgc_full_usd = (
        USGC_FEEDGAS_MULT * latest_hh + USGC_LIQ_USD + USGC_FREIGHT_USD + USGC_REGAS_USD
    )
    latest_usgc_var_usd = USGC_FEEDGAS_MULT * latest_hh + USGC_FREIGHT_USD
    latest_usgc_full_eur = latest_usgc_full_usd * MMBTU_PER_MWH / latest_fx
    latest_usgc_var_eur = latest_usgc_var_usd * MMBTU_PER_MWH / latest_fx
    latest_acer_basis_eur = float(df["acer_des_basis_eur_mwh"].iloc[-1])
    latest_jkm_arb_usd = float(df["jkm_ttf_diversion_arb_usd_mmbtu"].iloc[-1])
    latest_jkm_arb_eur = latest_jkm_arb_usd * MMBTU_PER_MWH / latest_fx

    # Recent detected Norwegian outages (e.g. 2026-10-26 Import_NO = 0.47 GWh/d)
    detected_outages = df.loc[df["is_no_outage_event"]].tail(10)
    recent_outage_records = [
        {
            "date": row["Date"].strftime("%Y-%m-%d"),
            "import_no_gwh_d": round(float(row["Import_NO"]), 2),
            "drop_gwh_d": round(float(row["no_physical_drop_gwh_d"]), 2),
            "dp_m1_eur_mwh": (
                round(float(row["dP_m1_eur_mwh"]), 3) if pd.notna(row["dP_m1_eur_mwh"]) else None
            ),
        }
        for _, row in detected_outages.iterrows()
    ]

    # Dark-mode 2-panel interactive Plotly figure
    plot_df = df.tail(730).copy()
    fig = make_subplots(
        rows=2,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.14,
        row_heights=[0.52, 0.48],
        subplot_titles=(
            "Global LNG Netback Matrix (USD/MMBtu): TTF M1 vs USGC Full & Shut-In Floor",
            "Norwegian Pipeline Flows (Import_NO, GWh/d) & Detected Unplanned Outage Spikes",
        ),
    )

    fig.add_trace(
        go.Scatter(
            x=plot_df["Date"],
            y=plot_df["ttf_m1_usd_mmbtu"],
            name="TTF M1 (USD/MMBtu)",
            line={"color": PALETTE["cyan"], "width": 2.2},
        ),
        row=1,
        col=1,
    )
    fig.add_trace(
        go.Scatter(
            x=plot_df["Date"],
            y=plot_df["jkm_usd_mmbtu"],
            name="JKM Benchmark (USD/MMBtu)",
            line={"color": PALETTE["violet"], "width": 1.6, "dash": "dot"},
        ),
        row=1,
        col=1,
    )
    fig.add_trace(
        go.Scatter(
            x=plot_df["Date"],
            y=plot_df["usgc_full_breakeven_usd_mmbtu"],
            name="USGC Full Breakeven (1.15·HH+4.15)",
            line={"color": PALETTE["amber"], "width": 1.8, "dash": "dash"},
        ),
        row=1,
        col=1,
    )
    fig.add_trace(
        go.Scatter(
            x=plot_df["Date"],
            y=plot_df["usgc_var_shutin_usd_mmbtu"],
            name="USGC Variable Shut-In Floor",
            line={"color": PALETTE["rose"], "width": 1.5, "dash": "dash"},
        ),
        row=1,
        col=1,
    )

    fig.add_trace(
        go.Scatter(
            x=plot_df["Date"],
            y=plot_df["Import_NO"],
            name="Import_NO Emden (GWh/d)",
            line={"color": PALETTE["emerald"], "width": 1.6},
        ),
        row=2,
        col=1,
    )
    fig.add_trace(
        go.Scatter(
            x=plot_df["Date"],
            y=plot_df["no_med_30d"],
            name="30d Trailing Median",
            line={"color": PALETTE["slate"], "width": 1.3, "dash": "dot"},
        ),
        row=2,
        col=1,
    )
    outage_pts = plot_df.loc[plot_df["is_no_outage_event"]]
    if not outage_pts.empty:
        fig.add_trace(
            go.Scatter(
                x=outage_pts["Date"],
                y=outage_pts["Import_NO"],
                mode="markers",
                name="Detected Outage (>2σ Drop)",
                marker={"color": PALETTE["rose"], "size": 8, "symbol": "x"},
            ),
            row=2,
            col=1,
        )

    fig.update_yaxes(title_text="USD/MMBtu", row=1, col=1)
    fig.update_yaxes(title_text="GWh/d", row=2, col=1)

    apply_desk_theme(
        fig,
        title="Model 5 — Norwegian Outage Elasticity & Global LNG Netback Arb",
        subtitle=(
            f"TTF = ${latest_ttf_usd:.2f}/MMBtu vs USGC Full ${latest_usgc_full_usd:.2f} "
            f"(Margin +${latest_ttf_usd - latest_usgc_full_usd:.2f}) | "
            f"Outages Detected: {int(df['is_no_outage_event'].sum())} | "
            f"Winter Tight-Storage Elasticity: {tight_elast:+.2f} EUR/MWh per 100 GWh/d"
        ),
        height=640,
    )
    fig_json, fig_png = save_figure(fig, store.gold_dir / "figures", "model5_outage_lng_arb")

    return {
        "model": "outage_lng_arb",
        "data_mode": data_mode,
        "row_count": len(df),
        "parquet_path": f"data/gold/{parquet_path.name}",
        "figure_json": f"data/gold/figures/{fig_json.name}",
        "figure_png": f"data/gold/figures/{fig_png.name}",
        "as_of_curve_date": latest_c["trade_date"].strftime("%Y-%m-%d"),
        "outage_event_count": int(df["is_no_outage_event"].sum()),
        "outage_elasticity_eur_per_100gwh": {
            "baseline": round(base_elast, 3),
            "winter": round(winter_elast, 3),
            "winter_tight_storage": round(tight_elast, 3),
            "r_squared": round(r2_elast, 4),
        },
        "recent_no_outages": recent_outage_records[-5:],
        "lng_netback_latest": {
            "eurusd": round(latest_fx, 4),
            "hh_usd_mmbtu": round(latest_hh, 2),
            "ttf_m1_eur_mwh": round(latest_m1, 2),
            "ttf_m1_usd_mmbtu": round(latest_ttf_usd, 2),
            "usgc_full_breakeven_usd_mmbtu": round(latest_usgc_full_usd, 2),
            "usgc_full_breakeven_eur_mwh": round(latest_usgc_full_eur, 2),
            "usgc_var_shutin_usd_mmbtu": round(latest_usgc_var_usd, 2),
            "usgc_var_shutin_eur_mwh": round(latest_usgc_var_eur, 2),
            "usgc_netback_margin_usd_mmbtu": round(latest_ttf_usd - latest_usgc_full_usd, 2),
            "acer_des_basis_eur_mwh": round(latest_acer_basis_eur, 2),
            "jkm_ttf_diversion_arb_usd_mmbtu": round(latest_jkm_arb_usd, 2),
            "jkm_ttf_diversion_arb_eur_mwh": round(latest_jkm_arb_eur, 2),
        },
    }
