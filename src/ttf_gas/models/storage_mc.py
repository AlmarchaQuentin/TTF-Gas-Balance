"""Model 2 — End-of-Winter (Mar 31) & End-of-Summer (Oct 31) Monte Carlo Storage Simulator.

Runs 2,000 vectorized NumPy Monte Carlo paths using 7-day block-bootstrapped
historical net-flow years + AR(1) residuals on LNG/NO/G2P and nonlinear physical
storage deliverability ratchet curves below 30% fullness.

Strictly models NL-GTS using Storage_Inj_NL_GTS / Storage_With_NL_GTS (144.04 TWh WGV)
without conflating DE-connected flows, plus EU-27 / NWE-5 when eu_storage_daily is present.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import plotly.graph_objects as go

from ttf_gas.models.runner import (
    PALETTE,
    apply_desk_theme,
    load_core_inputs,
    load_optional_silver,
    save_figure,
)
from ttf_gas.storage.medallion import MedallionStore

N_PATHS = 2000
BLOCK_DAYS = 7
RNG_SEED = 42
EU_MANDATE_PCT = 90.0
RATCHET_LOW_PCT = 30.0
RATCHET_HIGH_PCT = 80.0
CARGO_TWH = 1.0  # ~1.0 TWh per standard LNG cargo


def _next_season_targets(as_of: pd.Timestamp) -> tuple[pd.Timestamp, pd.Timestamp]:
    """Return the next End-of-Winter (Mar 31) and End-of-Summer (Oct 31) dates after as_of."""
    y = as_of.year
    eow = pd.Timestamp(year=y, month=3, day=31)
    if eow <= as_of:
        eow = pd.Timestamp(year=y + 1, month=3, day=31)
    eos = pd.Timestamp(year=y, month=10, day=31)
    if eos <= as_of:
        eos = pd.Timestamp(year=y + 1, month=10, day=31)
    return eow, eos


def _fit_ar1(series: pd.Series) -> tuple[float, float]:
    """Estimate lag-1 autocorrelation phi and innovation std on de-seasonalized series."""
    clean = series.dropna().astype(float)
    if len(clean) < 20:
        return 0.5, 0.0
    resid = clean - clean.rolling(30, min_periods=7, center=True).mean().bfill().ffill()
    resid = resid.dropna()
    if len(resid) < 15:
        return 0.5, 0.0
    phi = float(resid.autocorr(lag=1))
    if np.isnan(phi):
        phi = 0.5
    phi = float(np.clip(phi, 0.05, 0.92))
    innov = resid.iloc[1:].to_numpy() - phi * resid.iloc[:-1].to_numpy()
    sigma = float(np.std(innov, ddof=1)) if len(innov) > 5 else 0.0
    return phi, sigma


def _simulate_region_paths(
    hist_df: pd.DataFrame,
    *,
    as_of: pd.Timestamp,
    horizon_dates: pd.DatetimeIndex,
    start_stock_twh: float,
    wgv_twh: float,
    max_with_gwh: float,
    max_inj_gwh: float,
    ar1_components: list[tuple[float, float, float]],
    n_paths: int = N_PATHS,
    seed: int = RNG_SEED,
) -> tuple[np.ndarray, np.ndarray]:
    """Simulate 2,000 daily storage trajectories (TWh and %) with 7-day block bootstrap + ratchet.

    hist_df must have columns: Date, net_with_gwh (positive = withdrawal, negative = injection).
    ar1_components is a list of (sign, phi, sigma_gwh) for supply/demand residual shocks.
    """
    rng = np.random.default_rng(seed)
    n_days = len(horizon_dates)

    # Pre-index historical 7-day blocks by starting day-of-year (1..366)
    h = hist_df.sort_values("Date").reset_index(drop=True)
    net_vals = h["net_with_gwh"].to_numpy(dtype=float)
    doys = h["Date"].dt.dayofyear.to_numpy(dtype=int)
    n_hist = len(net_vals)

    # Build calendar-aligned candidate 7-day block start indices per target doy
    block_pool: dict[int, np.ndarray] = {}
    max_start = max(1, n_hist - BLOCK_DAYS)
    start_doys = doys[:max_start]
    for target_doy in range(1, 367):
        dist = np.minimum(np.abs(start_doys - target_doy), 366 - np.abs(start_doys - target_doy))
        cand = np.where(dist <= 14)[0]
        if len(cand) == 0:
            cand = np.arange(max_start)
        block_pool[target_doy] = cand

    # Assemble block-bootstrapped base net-withdrawal matrix: shape (n_paths, n_days)
    n_blocks = int(np.ceil(n_days / BLOCK_DAYS))
    sampled_net = np.empty((n_paths, n_blocks * BLOCK_DAYS), dtype=float)
    offsets = np.arange(BLOCK_DAYS, dtype=int)

    for b in range(n_blocks):
        day_idx = min(b * BLOCK_DAYS, n_days - 1)
        doy = int(horizon_dates[day_idx].dayofyear)
        candidates = block_pool[doy]
        chosen_starts = rng.choice(candidates, size=n_paths, replace=True)
        # Vectorized gather of 7-day contiguous blocks preserving cold-snap autocorrelation
        idx_mat = np.minimum(chosen_starts[:, None] + offsets[None, :], n_hist - 1)
        sampled_net[:, b * BLOCK_DAYS : (b + 1) * BLOCK_DAYS] = net_vals[idx_mat]

    net_flow = sampled_net[:, :n_days].copy()

    # Add AR(1) innovations on LNG/NO/G2P residuals (scaled conservatively)
    for sign, phi, sigma in ar1_components:
        if sigma <= 0.0:
            continue
        eps = rng.normal(0.0, sigma * 0.35, size=(n_paths, n_days))
        ar = np.zeros((n_paths, n_days), dtype=float)
        ar[:, 0] = eps[:, 0]
        for t in range(1, n_days):
            ar[:, t] = phi * ar[:, t - 1] + eps[:, t]
        net_flow += sign * ar

    # Daily stock evolution with nonlinear deliverability ratchet curves
    stocks = np.empty((n_paths, n_days), dtype=float)
    cur = np.full(n_paths, start_stock_twh, dtype=float)

    for t in range(n_days):
        full_pct = 100.0 * cur / wgv_twh
        # Nonlinear withdrawal degradation below 30% fullness
        with_factor = np.where(
            full_pct < RATCHET_LOW_PCT,
            np.maximum(0.05, (np.maximum(full_pct, 0.0) / RATCHET_LOW_PCT) ** 0.75),
            1.0,
        )
        # Back-pressure injection degradation above 80% fullness
        inj_factor = np.where(
            full_pct > RATCHET_HIGH_PCT,
            np.maximum(0.15, ((100.0 - np.minimum(full_pct, 99.5)) / 20.0) ** 0.5),
            1.0,
        )
        eff_max_with = max_with_gwh * with_factor
        eff_max_inj = max_inj_gwh * inj_factor
        clamped_net = np.clip(net_flow[:, t], -eff_max_inj, eff_max_with)
        cur = np.clip(cur - clamped_net / 1000.0, 0.0, wgv_twh)
        stocks[:, t] = cur

    pcts = 100.0 * stocks / wgv_twh
    return stocks, pcts


def _summarize_trajectories(
    region: str,
    horizon_dates: pd.DatetimeIndex,
    stocks: np.ndarray,
    pcts: np.ndarray,
    wgv_twh: float,
    data_mode: str,
) -> pd.DataFrame:
    """Compute P10/P25/P50/P75/P90 trajectory DataFrame for one region."""
    q_twh = np.percentile(stocks, [10, 25, 50, 75, 90], axis=0)
    q_pct = np.percentile(pcts, [10, 25, 50, 75, 90], axis=0)
    return pd.DataFrame(
        {
            "Date": horizon_dates,
            "region": region,
            "wgv_twh": wgv_twh,
            "p10_twh": q_twh[0],
            "p25_twh": q_twh[1],
            "p50_twh": q_twh[2],
            "p75_twh": q_twh[3],
            "p90_twh": q_twh[4],
            "p10_pct": q_pct[0],
            "p25_pct": q_pct[1],
            "p50_pct": q_pct[2],
            "p75_pct": q_pct[3],
            "p90_pct": q_pct[4],
            "prob_below_15pct": (pcts < 15.0).mean(axis=0),
            "prob_above_90pct": (pcts >= EU_MANDATE_PCT).mean(axis=0),
            "eu_mandate_pct": EU_MANDATE_PCT,
            "data_mode": data_mode,
        }
    )


def run_storage_mc(store: MedallionStore, *, sample: bool = False) -> dict[str, Any]:
    """Run Model 2: EoW (Mar 31) & EoS (Oct 31) 2,000-Path Monte Carlo Storage Simulator."""
    balance_df, _, _ = load_core_inputs(store, sample=sample)
    eu_storage_df = load_optional_silver(store, "eu_storage_daily", sample=sample)

    as_of = balance_df["Date"].max()
    next_eow, next_eos = _next_season_targets(as_of)
    end_horizon = max(next_eow, next_eos)
    horizon_dates = pd.date_range(as_of + pd.Timedelta(days=1), end_horizon, freq="D")

    # Strictly NL-GTS flows (NEVER mix Storage_Inj_DE_Connected / Storage_With_DE_Connected!)
    nl_hist = pd.DataFrame(
        {
            "Date": balance_df["Date"],
            "net_with_gwh": (
                balance_df["Storage_With_NL_GTS"].astype(float)
                - balance_df["Storage_Inj_NL_GTS"].astype(float)
            ),
        }
    )

    last_row = balance_df.iloc[-1]
    nl_wgv = float(last_row.get("Storage_Working_Gas_Volume_TWh", 144.043))
    if np.isnan(nl_wgv) or nl_wgv <= 0:
        nl_wgv = 144.043
    nl_stock_0 = float(last_row.get("Storage_Gas_In_Storage_TWh", np.nan))
    nl_full_0 = float(last_row["Storage_Fullness_Pct"])
    if np.isnan(nl_stock_0):
        nl_stock_0 = nl_wgv * nl_full_0 / 100.0

    # Calibrate physical withdrawal / injection capacities from NL-GTS history
    max_with_nl = float(np.maximum(650.0, np.percentile(balance_df["Storage_With_NL_GTS"], 99)))
    max_inj_nl = float(np.maximum(550.0, np.percentile(balance_df["Storage_Inj_NL_GTS"], 99)))

    # AR(1) supply/demand residual processes:
    # Lower LNG or NO supply => higher withdrawal (+sign = -1); higher G2P => higher withdrawal (+1)
    phi_lng, sig_lng = _fit_ar1(balance_df["LNG_Sendout"])
    phi_no, sig_no = _fit_ar1(balance_df["Import_NO"])
    phi_g2p, sig_g2p = _fit_ar1(balance_df["GasToPower"])
    ar1_nl = [(-1.0, phi_lng, sig_lng), (-1.0, phi_no, sig_no), (1.0, phi_g2p, sig_g2p)]

    has_eu = (
        eu_storage_df is not None
        and not eu_storage_df.empty
        and {"Date", "country", "gas_in_storage_twh", "working_gas_volume_twh"}.issubset(
            eu_storage_df.columns
        )
    )
    data_mode = "live_enriched" if has_eu else "balance_curve_only"

    nl_stocks, nl_pcts = _simulate_region_paths(
        nl_hist,
        as_of=as_of,
        horizon_dates=horizon_dates,
        start_stock_twh=nl_stock_0,
        wgv_twh=nl_wgv,
        max_with_gwh=max_with_nl,
        max_inj_gwh=max_inj_nl,
        ar1_components=ar1_nl,
    )
    frames = [
        _summarize_trajectories("NL_GTS", horizon_dates, nl_stocks, nl_pcts, nl_wgv, data_mode)
    ]

    eu_kpis: dict[str, Any] = {}
    if has_eu and eu_storage_df is not None:
        eu = eu_storage_df.copy()
        eu["Date"] = pd.to_datetime(eu["Date"])
        for region_label, countries in (
            ("EU27", ["EU"]),
            ("NWE5", ["NL", "DE", "FR", "BE", "AT"]),
        ):
            sub = eu[eu["country"].isin(countries)]
            if sub.empty:
                continue
            grp = (
                sub.groupby("Date", as_index=False)
                .agg(
                    gas_in_storage_twh=("gas_in_storage_twh", "sum"),
                    working_gas_volume_twh=("working_gas_volume_twh", "sum"),
                    injection_gwh=("injection_gwh", "sum"),
                    withdrawal_gwh=("withdrawal_gwh", "sum"),
                )
                .sort_values("Date")
            )
            if len(grp) < 30:
                continue
            grp["net_with_gwh"] = grp["withdrawal_gwh"] - grp["injection_gwh"]
            reg_wgv = float(grp["working_gas_volume_twh"].iloc[-1])
            reg_stock_0 = float(grp["gas_in_storage_twh"].iloc[-1])
            if reg_wgv <= 0:
                continue
            reg_max_w = float(np.maximum(reg_wgv * 8.0, np.percentile(grp["withdrawal_gwh"], 99)))
            reg_max_i = float(np.maximum(reg_wgv * 6.0, np.percentile(grp["injection_gwh"], 99)))
            scale = reg_wgv / nl_wgv
            ar1_reg = [(s, p, sig * min(scale, 6.0)) for s, p, sig in ar1_nl]
            r_stocks, r_pcts = _simulate_region_paths(
                grp[["Date", "net_with_gwh"]],
                as_of=as_of,
                horizon_dates=horizon_dates,
                start_stock_twh=reg_stock_0,
                wgv_twh=reg_wgv,
                max_with_gwh=reg_max_w,
                max_inj_gwh=reg_max_i,
                ar1_components=ar1_reg,
                seed=RNG_SEED + (1 if region_label == "EU27" else 2),
            )
            reg_df = _summarize_trajectories(
                region_label, horizon_dates, r_stocks, r_pcts, reg_wgv, data_mode
            )
            frames.append(reg_df)
            eow_row = reg_df[reg_df["Date"] == next_eow].iloc[0]
            eos_row = reg_df[reg_df["Date"] == next_eos].iloc[0]
            eu_kpis[region_label] = {
                "start_full_pct": round(100.0 * reg_stock_0 / reg_wgv, 2),
                "wgv_twh": round(reg_wgv, 2),
                "eow_p50_pct": round(float(eow_row["p50_pct"]), 2),
                "eos_p50_pct": round(float(eos_row["p50_pct"]), 2),
                "prob_hit_90pct_eos": round(float(eos_row["prob_above_90pct"]) * 100.0, 1),
            }

    out_df = pd.concat(frames, ignore_index=True)
    parquet_path = store.write(out_df, "gold", "model_storage_mc")

    # Extract NL-GTS headline EoW & EoS metrics
    nl_out = frames[0]
    eow_row = nl_out[nl_out["Date"] == next_eow].iloc[0]
    eos_row = nl_out[nl_out["Date"] == next_eos].iloc[0]

    # Implied Required LNG Sendout to hit 90% EU mandate by Oct 31 (Nov 1)
    target_90_twh = 0.90 * nl_wgv
    eos_p50_twh = float(eos_row["p50_twh"])
    gap_to_90_twh = max(0.0, target_90_twh - eos_p50_twh)
    summer_days = 214.0  # Apr 1 -> Oct 31 inclusive
    baseline_lng_gwh_d = float(balance_df["LNG_Sendout"].tail(365).mean())
    implied_add_lng_gwh_d = (gap_to_90_twh * 1000.0) / summer_days
    implied_req_lng_gwh_d = baseline_lng_gwh_d + implied_add_lng_gwh_d
    implied_req_cargoes_mo = (implied_req_lng_gwh_d * 30.4375) / (CARGO_TWH * 1000.0)
    implied_add_cargoes_mo = (implied_add_lng_gwh_d * 30.4375) / (CARGO_TWH * 1000.0)

    # Historical 5Y seasonal band (day-of-year min/max/median over trailing 5 years)
    hist_5y = balance_df[balance_df["Date"] >= as_of - pd.Timedelta(days=365 * 5)].copy()
    hist_5y["doy"] = hist_5y["Date"].dt.dayofyear
    doy_stats = hist_5y.groupby("doy")["Storage_Fullness_Pct"].agg(["min", "median", "max"])
    norm_5y_med = nl_out["Date"].dt.dayofyear.map(doy_stats["median"])

    # Dark-mode interactive fan chart
    fig = go.Figure()

    recent_actual = balance_df.tail(180)
    fig.add_trace(
        go.Scatter(
            x=recent_actual["Date"],
            y=recent_actual["Storage_Fullness_Pct"],
            name="Actual NL-GTS Fullness (%)",
            line={"color": PALETTE["text"], "width": 2.2},
        )
    )
    # P10-P90 outer fan
    fig.add_trace(
        go.Scatter(
            x=nl_out["Date"],
            y=nl_out["p90_pct"],
            line={"width": 0},
            showlegend=False,
            hoverinfo="skip",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=nl_out["Date"],
            y=nl_out["p10_pct"],
            fill="tonexty",
            fillcolor="rgba(56, 189, 248, 0.14)",
            line={"width": 0},
            name="MC P10–P90 Band (2,000 paths)",
        )
    )
    # P25-P75 inner fan
    fig.add_trace(
        go.Scatter(
            x=nl_out["Date"],
            y=nl_out["p75_pct"],
            line={"width": 0},
            showlegend=False,
            hoverinfo="skip",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=nl_out["Date"],
            y=nl_out["p25_pct"],
            fill="tonexty",
            fillcolor="rgba(56, 189, 248, 0.28)",
            line={"width": 0},
            name="MC P25–P75 Interquartile",
        )
    )
    # P50 Median trajectory
    fig.add_trace(
        go.Scatter(
            x=nl_out["Date"],
            y=nl_out["p50_pct"],
            name="NL-GTS P50 Median Trajectory",
            line={"color": PALETTE["cyan"], "width": 2.6},
        )
    )
    # 5Y Seasonal Median reference
    fig.add_trace(
        go.Scatter(
            x=nl_out["Date"],
            y=norm_5y_med,
            name="5Y Historical Median (%)",
            line={"color": PALETTE["amber"], "width": 1.6, "dash": "dot"},
        )
    )

    # Reference lines: 90% EU mandate and 30% deliverability ratchet threshold
    fig.add_hline(
        y=EU_MANDATE_PCT,
        line_dash="dash",
        line_color=PALETTE["emerald"],
        annotation_text="EU 90% Nov-1 Mandate",
        annotation_position="top left",
        annotation_font={"color": PALETTE["emerald"], "size": 11},
    )
    fig.add_hline(
        y=RATCHET_LOW_PCT,
        line_dash="dot",
        line_color=PALETTE["rose"],
        annotation_text="30% Deliverability Ratchet",
        annotation_position="bottom left",
        annotation_font={"color": PALETTE["rose"], "size": 11},
    )

    # Highlight EoW & EoS vertical markers
    for dt_mark, label, color in (
        (
            next_eow,
            f"EoW {next_eow.strftime('%b %y')} (P50 {eow_row['p50_pct']:.1f}%)",
            PALETTE["violet"],
        ),
        (
            next_eos,
            f"EoS {next_eos.strftime('%b %y')} (P50 {eos_row['p50_pct']:.1f}%)",
            PALETTE["emerald"],
        ),
    ):
        fig.add_vline(
            x=dt_mark.timestamp() * 1000,
            line_dash="dot",
            line_color=color,
            annotation_text=label,
            annotation_position="top",
            annotation_font={"color": color, "size": 10},
        )

    fig.update_yaxes(title_text="Storage Fullness (%)", range=[0, 105])
    apply_desk_theme(
        fig,
        title="Model 2 — NL-GTS Storage Monte Carlo Trajectory (2,000 Paths, 7d Block Bootstrap)",
        subtitle=(
            f"WGV = {nl_wgv:.2f} TWh | EoW P50 = {eow_row['p50_pct']:.1f}% "
            f"({eow_row['p50_twh']:.1f} TWh) | "
            f"EoS P50 = {eos_row['p50_pct']:.1f}% | Req. LNG = {implied_req_lng_gwh_d:.0f} GWh/d "
            f"({implied_req_cargoes_mo:.1f} cargoes/mo)"
        ),
        height=580,
    )
    fig_json, fig_png = save_figure(fig, store.gold_dir / "figures", "model2_storage_mc")

    return {
        "model": "storage_mc",
        "data_mode": data_mode,
        "row_count": len(out_df),
        "parquet_path": f"data/gold/{parquet_path.name}",
        "figure_json": f"data/gold/figures/{fig_json.name}",
        "figure_png": f"data/gold/figures/{fig_png.name}",
        "as_of_date": as_of.strftime("%Y-%m-%d"),
        "n_paths": N_PATHS,
        "nl_wgv_twh": round(nl_wgv, 3),
        "nl_start_stock_twh": round(nl_stock_0, 3),
        "nl_start_full_pct": round(nl_full_0, 2),
        "next_eow_date": next_eow.strftime("%Y-%m-%d"),
        "next_eos_date": next_eos.strftime("%Y-%m-%d"),
        "nl_eow_p10_pct": round(float(eow_row["p10_pct"]), 2),
        "nl_eow_p50_pct": round(float(eow_row["p50_pct"]), 2),
        "nl_eow_p90_pct": round(float(eow_row["p90_pct"]), 2),
        "nl_eow_p50_twh": round(float(eow_row["p50_twh"]), 2),
        "nl_eow_prob_below_15pct": round(float(eow_row["prob_below_15pct"]) * 100.0, 1),
        "nl_eos_p10_pct": round(float(eos_row["p10_pct"]), 2),
        "nl_eos_p50_pct": round(float(eos_row["p50_pct"]), 2),
        "nl_eos_p90_pct": round(float(eos_row["p90_pct"]), 2),
        "nl_eos_p50_twh": round(float(eos_row["p50_twh"]), 2),
        "nl_eos_gap_to_90pct_twh": round(gap_to_90_twh, 2),
        "nl_eos_prob_hit_90pct": round(float(eos_row["prob_above_90pct"]) * 100.0, 1),
        "baseline_lng_sendout_gwh_d": round(baseline_lng_gwh_d, 1),
        "implied_additional_lng_gwh_d": round(implied_add_lng_gwh_d, 1),
        "implied_required_lng_gwh_d": round(implied_req_lng_gwh_d, 1),
        "implied_required_cargoes_per_month": round(implied_req_cargoes_mo, 2),
        "implied_additional_cargoes_per_month": round(implied_add_cargoes_mo, 2),
        "eu_regions": eu_kpis,
    }
