"""Model 1 — Weather-Normalized LDZ Demand & 15-Day Shock Calculator.

Fits a piecewise non-linear Heating Degree Day (HDD) OLS model with HC3 robust
standard errors across structural regimes (Pre-2022, 2022-23 Crisis, 2024+)
and runs a profile-likelihood search over base temperature T_b in [14.5, 18.0] C.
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

REGIME_ORDER = ("Pre-2022", "2022-23 Crisis", "2024+")
TB_GRID = np.arange(14.5, 18.01, 0.5)

# Major Dutch national holidays (month, day) affecting commercial/LDZ load
_NL_FIXED_HOLIDAYS = {(1, 1), (4, 27), (5, 5), (12, 25), (12, 26)}


def _assign_regime(dates: pd.Series) -> pd.Series:
    """Assign each gas day to its structural gas-demand regime."""
    years = dates.dt.year
    return pd.Series(
        np.where(
            years < 2022,
            "Pre-2022",
            np.where(years <= 2023, "2022-23 Crisis", "2024+"),
        ),
        index=dates.index,
        dtype="object",
    )


def _climatology_temp_wind(dates: pd.Series) -> tuple[np.ndarray, np.ndarray]:
    """Deterministic NWE/De Bilt 30-year harmonic temperature (C) and wind (m/s) normal."""
    doy = dates.dt.dayofyear.to_numpy(dtype=float)
    angle = 2.0 * np.pi * (doy - 20.0) / 365.25
    # De Bilt 1991-2020 normals: ~3.1 C Jan trough, ~18.2 C Jul peak, ~10.6 C annual mean
    temp_norm = 10.65 - 7.55 * np.cos(angle) - 0.35 * np.sin(2.0 * angle)
    wind_norm = 4.65 + 1.05 * np.cos(2.0 * np.pi * (doy - 15.0) / 365.25)
    return temp_norm, wind_norm


def _holiday_indicator(dates: pd.Series) -> np.ndarray:
    """Return 1.0 on major Dutch national holidays, 0.0 otherwise."""
    return np.array(
        [1.0 if (d.month, d.day) in _NL_FIXED_HOLIDAYS else 0.0 for d in dates],
        dtype=float,
    )


def _extract_weather_series(
    weather_df: pd.DataFrame | None,
    hist_dates: pd.Series,
) -> tuple[pd.DataFrame, pd.DataFrame, str]:
    """Prepare historical weather and optional 15-day forecast from Silver weather table."""
    hist_t_norm, hist_w_norm = _climatology_temp_wind(hist_dates)
    fallback_hist = pd.DataFrame(
        {
            "Date": hist_dates.values,
            "temp_c": hist_t_norm,
            "temp_normal_c": hist_t_norm,
            "wind_mps": hist_w_norm,
            "wind_normal_mps": hist_w_norm,
        }
    )

    if weather_df is None or weather_df.empty or "Date" not in weather_df.columns:
        return fallback_hist, pd.DataFrame(), "balance_curve_only"

    w = weather_df.copy()
    w["Date"] = pd.to_datetime(w["Date"])
    if "hub" in w.columns:
        if (w["hub"] == "NWE_POP_WEIGHTED").any():
            w = w[w["hub"] == "NWE_POP_WEIGHTED"].copy()
        else:
            num_cols = [
                c
                for c in (
                    "temp_c",
                    "wind_mps",
                    "ensemble_p10_temp_c",
                    "ensemble_p50_temp_c",
                    "ensemble_p90_temp_c",
                    "run_delta_hdd_12z_vs_00z",
                )
                if c in w.columns
            ]
            agg = {c: "mean" for c in num_cols}
            if "is_forecast" in w.columns:
                agg["is_forecast"] = "max"
            w = w.groupby("Date", as_index=False).agg(agg)

    if "temp_c" not in w.columns:
        return fallback_hist, pd.DataFrame(), "balance_curve_only"

    if "wind_mps" not in w.columns:
        _, w_norm = _climatology_temp_wind(w["Date"])
        w["wind_mps"] = w_norm

    is_fc = (
        w["is_forecast"].fillna(False).astype(bool)
        if "is_forecast" in w.columns
        else pd.Series(False, index=w.index)
    )
    w_hist = w.loc[~is_fc].sort_values("Date").drop_duplicates("Date", keep="last")
    w_fc = w.loc[is_fc].sort_values("Date").drop_duplicates("Date", keep="last")

    merged = fallback_hist[["Date", "temp_normal_c", "wind_normal_mps"]].merge(
        w_hist[["Date", "temp_c", "wind_mps"]],
        on="Date",
        how="left",
    )
    overlap_ratio = float(merged["temp_c"].notna().mean())
    if overlap_ratio < 0.25:
        return fallback_hist, pd.DataFrame(), "balance_curve_only"

    # Compute empirical 30-yr / sample normal by day-of-year if multi-year weather exists
    if len(w_hist) >= 365 * 3:
        w_hist_doy = w_hist.assign(doy=w_hist["Date"].dt.dayofyear)
        doy_norm = w_hist_doy.groupby("doy")[["temp_c", "wind_mps"]].mean()
        merged["temp_normal_c"] = (
            merged["Date"].dt.dayofyear.map(doy_norm["temp_c"]).fillna(merged["temp_normal_c"])
        )
        merged["wind_normal_mps"] = (
            merged["Date"].dt.dayofyear.map(doy_norm["wind_mps"]).fillna(merged["wind_normal_mps"])
        )

    merged["temp_c"] = merged["temp_c"].fillna(merged["temp_normal_c"])
    merged["wind_mps"] = merged["wind_mps"].fillna(merged["wind_normal_mps"])
    return merged, w_fc, "live_enriched"


def _build_design_matrix(
    df: pd.DataFrame,
    *,
    hdd_col: str,
    hdd_lag_col: str,
    wind_col: str,
    active_regimes: list[str],
    include_wind_interaction: bool = True,
    force_regime: str | None = None,
) -> pd.DataFrame:
    """Construct the piecewise non-linear HDD design matrix."""
    n = len(df)
    hdd = df[hdd_col].to_numpy(dtype=float)
    hdd_sq = hdd**2
    hdd_lag = df[hdd_lag_col].to_numpy(dtype=float)
    wind = df[wind_col].to_numpy(dtype=float)
    regimes = (
        np.full(n, force_regime, dtype=object)
        if force_regime is not None
        else df["regime"].to_numpy(dtype=object)
    )

    cols: dict[str, np.ndarray] = {}
    for reg in active_regimes:
        mask = (regimes == reg).astype(float)
        cols[f"alpha_{reg}"] = mask
        cols[f"hdd_{reg}"] = mask * hdd
        cols[f"hdd2_{reg}"] = mask * hdd_sq

    cols["hdd_delta"] = hdd_lag - hdd
    if include_wind_interaction:
        # Center wind around NWE mean (4.65 m/s) so HDD slope is orthogonal to wind-chill term
        cols["hdd_x_wind"] = hdd * (wind - 4.65)

    dow = df["Date"].dt.dayofweek.to_numpy()
    for d in range(6):  # Mon=0 .. Sat=5; Sun=6 reference
        cols[f"dow_{d}"] = (dow == d).astype(float)

    cols["is_holiday"] = _holiday_indicator(df["Date"])
    cols["ln_m1"] = np.log(np.maximum(df["m1_eur_mwh"].to_numpy(dtype=float), 1.0))

    return pd.DataFrame(cols, index=df.index)


def run_weather_demand(store: MedallionStore, *, sample: bool = False) -> dict[str, Any]:
    """Run Model 1: Weather-Normalized Demand & 15-Day Shock Calculator."""
    balance_df, curve_df, _ = load_core_inputs(store, sample=sample)
    weather_df = load_optional_silver(store, "weather_nwe_daily", sample=sample)

    # Align TTF M1 onto daily calendar (forward-fill weekends/holidays strictly causally)
    clean_curve = (
        curve_df.loc[curve_df["M1"].notna(), ["trade_date", "M1"]]
        .rename(columns={"trade_date": "Date", "M1": "m1_eur_mwh"})
        .sort_values("Date")
    )
    df = balance_df[["Date", "LDZ_Demand"]].copy()
    df = pd.merge_asof(df.sort_values("Date"), clean_curve, on="Date", direction="backward")
    df["m1_eur_mwh"] = df["m1_eur_mwh"].bfill().fillna(35.0)
    df["regime"] = _assign_regime(df["Date"])

    weather_hist, weather_fc, data_mode = _extract_weather_series(weather_df, df["Date"])
    df = df.merge(weather_hist, on="Date", how="left")

    active_regimes = [r for r in REGIME_ORDER if (df["regime"] == r).sum() >= 15]
    if not active_regimes:
        active_regimes = [str(df["regime"].iloc[-1])]

    include_wind = data_mode == "live_enriched"

    # Profile-likelihood grid search over T_b in [14.5, 18.0] step 0.5 C
    y = df["LDZ_Demand"].to_numpy(dtype=float)
    best_tb = 16.5
    best_ssr = float("inf")
    best_res: Any = None
    best_X: pd.DataFrame | None = None
    profile_ssr: dict[str, float] = {}

    for tb in TB_GRID:
        hdd = np.maximum(0.0, tb - df["temp_c"].to_numpy(dtype=float))
        df["_hdd"] = hdd
        df["_hdd_lag"] = pd.Series(hdd, index=df.index).shift(1).bfill().to_numpy(dtype=float)
        X = _build_design_matrix(
            df,
            hdd_col="_hdd",
            hdd_lag_col="_hdd_lag",
            wind_col="wind_mps",
            active_regimes=active_regimes,
            include_wind_interaction=include_wind,
        )
        res = sm.OLS(y, X).fit(cov_type="HC3")
        ssr = float(np.sum(res.resid**2))
        profile_ssr[f"{tb:.1f}"] = round(ssr, 2)
        if ssr < best_ssr:
            best_ssr = ssr
            best_tb = float(tb)
            best_res = res
            best_X = X

    assert best_res is not None and best_X is not None

    df["hdd_opt"] = np.maximum(0.0, best_tb - df["temp_c"])
    df["hdd_opt_lag1"] = df["hdd_opt"].shift(1).bfill()
    df["hdd_normal"] = np.maximum(0.0, best_tb - df["temp_normal_c"])
    df["hdd_normal_lag1"] = df["hdd_normal"].shift(1).bfill()
    df["ldz_actual"] = df["LDZ_Demand"].astype(float)
    df["ldz_fitted"] = np.maximum(0.0, best_res.predict(best_X).to_numpy(dtype=float))

    # Weather-normalized counterfactual (active regime evaluated at 30-yr normal weather)
    X_norm = _build_design_matrix(
        df,
        hdd_col="hdd_normal",
        hdd_lag_col="hdd_normal_lag1",
        wind_col="wind_normal_mps",
        active_regimes=active_regimes,
        include_wind_interaction=include_wind,
    )
    df["ldz_weather_norm"] = np.maximum(0.0, best_res.predict(X_norm).to_numpy(dtype=float))

    # Pre-2022 structural counterfactual to measure demand destruction
    ref_regime = "Pre-2022" if "Pre-2022" in active_regimes else active_regimes[0]
    X_pre = _build_design_matrix(
        df,
        hdd_col="hdd_opt",
        hdd_lag_col="hdd_opt_lag1",
        wind_col="wind_mps",
        active_regimes=active_regimes,
        include_wind_interaction=include_wind,
        force_regime=ref_regime,
    )
    df["ldz_pre2022_counterfactual"] = np.maximum(
        20.0, best_res.predict(X_pre).to_numpy(dtype=float)
    )
    df["ldz_demand_destruction_pct"] = np.clip(
        100.0
        * (df["ldz_actual"] - df["ldz_pre2022_counterfactual"])
        / df["ldz_pre2022_counterfactual"],
        -80.0,
        80.0,
    )
    df["is_forecast"] = False
    df["shock_gwh_d"] = df["ldz_actual"] - df["ldz_weather_norm"]
    df["cumulative_shock_twh"] = np.nan
    df["ecmwf_00z_to_12z_delta_twh"] = np.nan
    df["data_mode"] = data_mode

    # 15-day forward forecast shock horizon
    last_date = df["Date"].max()
    fc_dates = pd.date_range(last_date + pd.Timedelta(days=1), periods=15, freq="D")
    fc_t_norm, fc_w_norm = _climatology_temp_wind(pd.Series(fc_dates))
    last_m1 = float(df["m1_eur_mwh"].iloc[-1])
    latest_regime = active_regimes[-1]

    fc_df = pd.DataFrame(
        {
            "Date": fc_dates,
            "regime": latest_regime,
            "m1_eur_mwh": last_m1,
            "temp_normal_c": fc_t_norm,
            "wind_normal_mps": fc_w_norm,
        }
    )

    ecmwf_delta_twh: float | None = None
    if data_mode == "live_enriched" and not weather_fc.empty:
        fc_merge = fc_df.merge(
            weather_fc[
                [
                    c
                    for c in (
                        "Date",
                        "temp_c",
                        "wind_mps",
                        "run_delta_hdd_12z_vs_00z",
                    )
                    if c in weather_fc.columns
                ]
            ],
            on="Date",
            how="left",
        )
        fc_df["temp_c"] = fc_merge["temp_c"].fillna(fc_df["temp_normal_c"])
        fc_df["wind_mps"] = fc_merge["wind_mps"].fillna(fc_df["wind_normal_mps"])
        fc_df["hdd_opt"] = np.maximum(0.0, best_tb - fc_df["temp_c"])
        fc_df["hdd_normal"] = np.maximum(0.0, best_tb - fc_df["temp_normal_c"])
        fc_df["hdd_opt_lag1"] = fc_df["hdd_opt"].shift(1).fillna(float(df["hdd_opt"].iloc[-1]))
        fc_df["hdd_normal_lag1"] = (
            fc_df["hdd_normal"].shift(1).fillna(float(df["hdd_normal"].iloc[-1]))
        )
        X_fc = _build_design_matrix(
            fc_df,
            hdd_col="hdd_opt",
            hdd_lag_col="hdd_opt_lag1",
            wind_col="wind_mps",
            active_regimes=active_regimes,
            include_wind_interaction=include_wind,
            force_regime=latest_regime,
        )
        X_fc_norm = _build_design_matrix(
            fc_df,
            hdd_col="hdd_normal",
            hdd_lag_col="hdd_normal_lag1",
            wind_col="wind_normal_mps",
            active_regimes=active_regimes,
            include_wind_interaction=include_wind,
            force_regime=latest_regime,
        )
        fc_df["ldz_fitted"] = np.maximum(0.0, best_res.predict(X_fc).to_numpy(dtype=float))
        fc_df["ldz_weather_norm"] = np.maximum(
            0.0, best_res.predict(X_fc_norm).to_numpy(dtype=float)
        )
        fc_df["shock_gwh_d"] = fc_df["ldz_fitted"] - fc_df["ldz_weather_norm"]

        if (
            "run_delta_hdd_12z_vs_00z" in fc_merge.columns
            and fc_merge["run_delta_hdd_12z_vs_00z"].notna().any()
        ):
            slope_param = float(best_res.params.get(f"hdd_{latest_regime}", 35.0))
            delta_hdd_sum = float(fc_merge["run_delta_hdd_12z_vs_00z"].fillna(0.0).sum())
            ecmwf_delta_twh = round(delta_hdd_sum * slope_param / 1000.0, 3)
            fc_df["ecmwf_00z_to_12z_delta_twh"] = (
                fc_merge["run_delta_hdd_12z_vs_00z"].fillna(0.0).cumsum() * slope_param / 1000.0
            )
        else:
            fc_df["ecmwf_00z_to_12z_delta_twh"] = np.nan
    else:
        # Offline mode: DO NOT fabricate fake weather forecasts.
        # Project normal seasonal LDZ + AR(1) persistence of latest observed LDZ anomaly.
        fc_df["temp_c"] = fc_df["temp_normal_c"]
        fc_df["wind_mps"] = fc_df["wind_normal_mps"]
        fc_df["hdd_opt"] = np.maximum(0.0, best_tb - fc_df["temp_c"])
        fc_df["hdd_normal"] = fc_df["hdd_opt"]
        fc_df["hdd_opt_lag1"] = fc_df["hdd_opt"].shift(1).fillna(float(df["hdd_opt"].iloc[-1]))
        fc_df["hdd_normal_lag1"] = fc_df["hdd_opt_lag1"]
        X_fc_norm = _build_design_matrix(
            fc_df,
            hdd_col="hdd_normal",
            hdd_lag_col="hdd_normal_lag1",
            wind_col="wind_normal_mps",
            active_regimes=active_regimes,
            include_wind_interaction=include_wind,
            force_regime=latest_regime,
        )
        fc_df["ldz_weather_norm"] = np.maximum(
            0.0, best_res.predict(X_fc_norm).to_numpy(dtype=float)
        )
        resid_tail = (df["ldz_actual"] - df["ldz_weather_norm"]).tail(30)
        phi = float(np.clip(resid_tail.autocorr(lag=1) if len(resid_tail) > 5 else 0.7, 0.2, 0.85))
        if np.isnan(phi):
            phi = 0.65
        anom_0 = float((df["ldz_actual"] - df["ldz_weather_norm"]).tail(5).mean())
        horizons = np.arange(1, 16, dtype=float)
        fc_df["shock_gwh_d"] = anom_0 * (phi**horizons)
        fc_df["ldz_fitted"] = np.maximum(0.0, fc_df["ldz_weather_norm"] + fc_df["shock_gwh_d"])
        fc_df["ecmwf_00z_to_12z_delta_twh"] = np.nan

    fc_df["cumulative_shock_twh"] = fc_df["shock_gwh_d"].cumsum() / 1000.0
    fc_df["ldz_actual"] = np.nan
    X_fc_pre = _build_design_matrix(
        fc_df,
        hdd_col="hdd_opt",
        hdd_lag_col="hdd_opt_lag1",
        wind_col="wind_mps",
        active_regimes=active_regimes,
        include_wind_interaction=include_wind,
        force_regime=ref_regime,
    )
    fc_df["ldz_pre2022_counterfactual"] = np.maximum(
        20.0, best_res.predict(X_fc_pre).to_numpy(dtype=float)
    )
    fc_df["ldz_demand_destruction_pct"] = np.clip(
        100.0
        * (fc_df["ldz_fitted"] - fc_df["ldz_pre2022_counterfactual"])
        / fc_df["ldz_pre2022_counterfactual"],
        -80.0,
        80.0,
    )
    fc_df["is_forecast"] = True
    fc_df["data_mode"] = data_mode

    out_cols = [
        "Date",
        "regime",
        "is_forecast",
        "temp_c",
        "temp_normal_c",
        "wind_mps",
        "hdd_opt",
        "hdd_normal",
        "m1_eur_mwh",
        "ldz_actual",
        "ldz_fitted",
        "ldz_weather_norm",
        "ldz_pre2022_counterfactual",
        "ldz_demand_destruction_pct",
        "shock_gwh_d",
        "cumulative_shock_twh",
        "ecmwf_00z_to_12z_delta_twh",
        "data_mode",
    ]
    out_df = pd.concat([df[out_cols], fc_df[out_cols]], ignore_index=True)
    out_df["base_temp_opt_c"] = best_tb
    parquet_path = store.write(out_df, "gold", "model_weather_demand")

    # Compute regime structural demand destruction at benchmark winter day (HDD = 10 C)
    hdd_grid = np.linspace(0.0, 16.0, 65)
    regime_curves: dict[str, np.ndarray] = {}
    bench_row = pd.DataFrame(
        {
            "Date": pd.date_range("2026-01-14", periods=len(hdd_grid), freq="D"),
            "regime": active_regimes[-1],
            "hdd_opt": hdd_grid,
            "hdd_opt_lag1": hdd_grid,
            "wind_mps": np.full(len(hdd_grid), 4.65),
            "m1_eur_mwh": np.full(len(hdd_grid), 40.0),
        }
    )
    for reg in active_regimes:
        X_grid = _build_design_matrix(
            bench_row,
            hdd_col="hdd_opt",
            hdd_lag_col="hdd_opt_lag1",
            wind_col="wind_mps",
            active_regimes=active_regimes,
            include_wind_interaction=include_wind,
            force_regime=reg,
        )
        # Neutralize DOW/holiday to average weekday
        for d in range(6):
            X_grid[f"dow_{d}"] = 1.0 / 7.0
        X_grid["is_holiday"] = 0.0
        regime_curves[reg] = np.maximum(0.0, best_res.predict(X_grid).to_numpy(dtype=float))

    # Build dark-mode 2-panel interactive Plotly figure
    fig = make_subplots(
        rows=2,
        cols=1,
        shared_xaxes=False,
        vertical_spacing=0.14,
        row_heights=[0.54, 0.46],
        subplot_titles=(
            "Recent 180d NL LDZ Actual vs Weather-Normalized Baseline + 15-Day Shock",
            f"Structural Demand Destruction: Piecewise HDD Response (T_b = {best_tb:.1f}°C)",
        ),
    )

    recent_hist = df.tail(180)
    fig.add_trace(
        go.Scatter(
            x=recent_hist["Date"],
            y=recent_hist["ldz_actual"],
            name="LDZ Actual (GWh/d)",
            line={"color": PALETTE["cyan"], "width": 1.8},
        ),
        row=1,
        col=1,
    )
    fig.add_trace(
        go.Scatter(
            x=recent_hist["Date"],
            y=recent_hist["ldz_weather_norm"],
            name="Weather-Normalized LDZ",
            line={"color": PALETTE["amber"], "width": 1.6, "dash": "dash"},
        ),
        row=1,
        col=1,
    )
    fig.add_trace(
        go.Scatter(
            x=fc_df["Date"],
            y=fc_df["ldz_fitted"],
            name="15d Forecast LDZ",
            line={"color": PALETTE["emerald"], "width": 2.2},
        ),
        row=1,
        col=1,
    )
    fig.add_trace(
        go.Scatter(
            x=fc_df["Date"],
            y=fc_df["ldz_weather_norm"],
            name="15d 30Y Normal",
            line={"color": PALETTE["slate"], "width": 1.4, "dash": "dot"},
            showlegend=False,
        ),
        row=1,
        col=1,
    )

    reg_colors = {
        "Pre-2022": PALETTE["slate"],
        "2022-23 Crisis": PALETTE["rose"],
        "2024+": PALETTE["cyan"],
    }
    for reg in active_regimes:
        fig.add_trace(
            go.Scatter(
                x=hdd_grid,
                y=regime_curves[reg],
                name=f"Regime: {reg}",
                line={"color": reg_colors.get(reg, PALETTE["violet"]), "width": 2.4},
            ),
            row=2,
            col=1,
        )

    fig.update_yaxes(title_text="GWh/d", row=1, col=1)
    fig.update_yaxes(title_text="LDZ Demand (GWh/d)", row=2, col=1)
    fig.update_xaxes(title_text=f"Heating Degree Days (T_b = {best_tb:.1f}°C)", row=2, col=1)

    cum_shock_15d = float(fc_df["cumulative_shock_twh"].iloc[-1])
    mode_tag = "Live Open-Meteo" if data_mode == "live_enriched" else "Climatology Proxy (Offline)"
    apply_desk_theme(
        fig,
        title="Model 1 — Weather-Normalized LDZ Demand & 15-Day Shock",
        subtitle=(
            f"R² = {best_res.rsquared:.3f} | T_b* = {best_tb:.1f}°C | "
            f"15d Cum. Shock = {cum_shock_15d:+.2f} TWh | Mode: {mode_tag}"
        ),
        height=640,
    )
    fig_json, fig_png = save_figure(fig, store.gold_dir / "figures", "model1_weather_demand")

    # Summary KPIs
    idx_hdd10 = int(np.argmin(np.abs(hdd_grid - 10.0)))
    destruction_hdd10_pct: float | None = None
    if "Pre-2022" in regime_curves and "2024+" in regime_curves:
        pre_v = float(regime_curves["Pre-2022"][idx_hdd10])
        post_v = float(regime_curves["2024+"][idx_hdd10])
        if pre_v > 0:
            destruction_hdd10_pct = round(100.0 * (post_v - pre_v) / pre_v, 2)

    recent_30d_dest = float(df["ldz_demand_destruction_pct"].tail(30).mean())
    # Exact marginal steady-state heating slope d(LDZ)/d(HDD) around HDD = 8 C
    idx_lo = int(np.argmin(np.abs(hdd_grid - 7.0)))
    idx_hi = int(np.argmin(np.abs(hdd_grid - 9.0)))
    slope_latest = float(
        (regime_curves[latest_regime][idx_hi] - regime_curves[latest_regime][idx_lo])
        / max(hdd_grid[idx_hi] - hdd_grid[idx_lo], 1e-6)
    )
    price_elast = float(best_res.params.get("ln_m1", 0.0))

    return {
        "model": "weather_demand",
        "data_mode": data_mode,
        "row_count": len(out_df),
        "parquet_path": f"data/gold/{parquet_path.name}",
        "figure_json": f"data/gold/figures/{fig_json.name}",
        "figure_png": f"data/gold/figures/{fig_png.name}",
        "as_of_date": df["Date"].max().strftime("%Y-%m-%d"),
        "optimal_base_temp_c": best_tb,
        "r_squared": round(float(best_res.rsquared), 4),
        "adj_r_squared": round(float(best_res.rsquared_adj), 4),
        "rmse_gwh_d": round(float(np.sqrt(np.mean(best_res.resid**2))), 2),
        "latest_ldz_actual_gwh_d": round(float(df["ldz_actual"].iloc[-1]), 2),
        "latest_ldz_weather_norm_gwh_d": round(float(df["ldz_weather_norm"].iloc[-1]), 2),
        "latest_hdd_slope_gwh_per_c": round(slope_latest, 2),
        "price_semi_elasticity_gwh_per_ln_m1": round(price_elast, 2),
        "structural_destruction_hdd10_pct": destruction_hdd10_pct,
        "trailing_30d_destruction_pct": round(recent_30d_dest, 2),
        "forecast_15d_avg_shock_gwh_d": round(float(fc_df["shock_gwh_d"].mean()), 2),
        "forecast_15d_cum_shock_twh": round(cum_shock_15d, 3),
        "ecmwf_00z_to_12z_delta_twh": ecmwf_delta_twh,
    }
