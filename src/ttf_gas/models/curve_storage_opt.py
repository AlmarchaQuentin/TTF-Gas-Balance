"""Model 4 — Fixed-Delivery Curve Analytics, Storage Option Pricer & 10 MW Risk Book.

Combines:
1. Storage-Spread Convexity Quantile Regression (QuantReg q=0.10, 0.50, 0.90) on Win_Sum_Fixed.
2. Intrinsic Storage Value LP (scipy.optimize.linprog HiGHS) over M1..M12/M24 forward curve.
3. Extrinsic Rolling-Intrinsic Storage Option Valuation via 3-Factor Curve PCA + GARCH(1,1).
4. Samuelson Realized Volatility Term Structure (M1..Y2) & 10 MW Historical/Parametric VaR.
"""

from __future__ import annotations

import calendar
import warnings
from typing import Any

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from arch import arch_model
from plotly.subplots import make_subplots
from scipy.optimize import linprog
from scipy.stats import norm
from sklearn.decomposition import PCA
from statsmodels.regression.quantile_regression import QuantReg

from ttf_gas.models.runner import (
    PALETTE,
    apply_desk_theme,
    load_core_inputs,
    load_optional_silver,
    save_figure,
)
from ttf_gas.storage.medallion import MedallionStore

WGV_NORM_GWH = 100.0  # 100 GWh = 100,000 MWh normalized storage contract
VAR_COST_EUR_MWH = 0.35  # variable injection/withdrawal tariff (EUR/MWh)
MAX_INJ_FRAC = 1.0 / 5.0  # 5 months to fill from 0 -> 100%
MAX_WITH_FRAC = 1.0 / 4.0  # 4 months to empty from 100% -> 0
BOOK_MW = 10.0  # Standard 10 MW trading-desk risk book
SEASON_HOURS = 182.0 * 24.0  # 4,368 hours per 6-month seasonal strip
N_OPT_PATHS = 220
RNG_SEED = 42


def _solve_storage_lp(
    prices: np.ndarray,
    *,
    wgv_gwh: float = WGV_NORM_GWH,
    s0_gwh: float = 0.0,
    s_end_gwh: float = 0.0,
    max_inj_gwh: float = WGV_NORM_GWH * MAX_INJ_FRAC,
    max_with_gwh: float = WGV_NORM_GWH * MAX_WITH_FRAC,
    c_var: float = VAR_COST_EUR_MWH,
) -> tuple[float, np.ndarray, np.ndarray, np.ndarray]:
    """Solve deterministic monthly storage optimization LP via HiGHS.

    Maximizes sum_t [ P_t * (w_t - i_t) - c_var * (i_t + w_t) ] (in EUR/MWh * GWh -> kEUR).
    Returns (value_eur_per_mwh_wgv, inj_gwh, with_gwh, end_stock_gwh).
    """
    n = len(prices)
    if n == 0:
        return 0.0, np.array([]), np.array([]), np.array([])

    # Decision vector x = [i_0..i_{n-1}, w_0..w_{n-1}]
    # Minimize -objective = sum_t (P_t + c_var) * i_t + (-P_t + c_var) * w_t
    c = np.concatenate([prices + c_var, -prices + c_var])

    # Cumulative inventory S_t = s0 + sum_{k<=t} (i_k - w_k) in [0, wgv_gwh]
    tril = np.tril(np.ones((n, n), dtype=float))
    # Upper bound: sum_{k<=t} (i_k - w_k) <= wgv_gwh - s0
    a_upper = np.hstack([tril, -tril])
    b_upper = np.full(n, wgv_gwh - s0_gwh, dtype=float)
    # Lower bound: -sum_{k<=t} (i_k - w_k) <= s0
    a_lower = np.hstack([-tril, tril])
    b_lower = np.full(n, s0_gwh, dtype=float)

    a_ub = np.vstack([a_upper, a_lower])
    b_ub = np.concatenate([b_upper, b_lower])

    # End-of-cycle inventory constraint: sum_t (i_t - w_t) == s_end_gwh - s0_gwh
    a_eq = np.hstack([np.ones((1, n)), -np.ones((1, n))])
    b_eq = np.array([s_end_gwh - s0_gwh], dtype=float)

    bounds = [(0.0, max_inj_gwh)] * n + [(0.0, max_with_gwh)] * n
    res = linprog(c, A_ub=a_ub, b_ub=b_ub, A_eq=a_eq, b_eq=b_eq, bounds=bounds, method="highs")

    if not res.success or res.x is None:
        zeros = np.zeros(n, dtype=float)
        return 0.0, zeros, zeros, np.full(n, s0_gwh, dtype=float)

    inj = res.x[:n]
    wth = res.x[n:]
    stocks = s0_gwh + np.cumsum(inj - wth)
    total_obj_eur_mwh_per_wgv = float(max(0.0, -res.fun / max(wgv_gwh, 1e-6)))
    return total_obj_eur_mwh_per_wgv, inj, wth, stocks


def _roll_free_log_returns(df: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    """Compute roll-free daily log returns on clean trading days (excl. roll jumps)."""
    clean = df.loc[df["is_clean_trading_day"]].sort_values("trade_date").copy()
    is_roll = clean["trade_date"].dt.month != clean["trade_date"].shift(1).dt.month
    rets = pd.DataFrame(index=clean.index)
    rets["trade_date"] = clean["trade_date"]
    for c in cols:
        if c not in clean.columns:
            continue
        s = clean[c].astype(float)
        lr = np.log(s / s.shift(1))
        lr = lr.mask(is_roll)
        # Clip extreme 2022 crisis prints only at +/-35% to protect PCA/GARCH stability
        rets[c] = lr.clip(-0.35, 0.35)
    return rets


def _calibrate_pca_garch_and_rolling_intrinsic(
    curve_df: pd.DataFrame,
    f0_12: np.ndarray,
    *,
    n_paths: int = N_OPT_PATHS,
    seed: int = RNG_SEED,
) -> dict[str, Any]:
    """Calibrate 3-factor PCA + GARCH(1,1) and price Rolling-Intrinsic storage option."""
    m_cols = [f"M{k}" for k in range(1, 13) if f"M{k}" in curve_df.columns]
    rets_df = _roll_free_log_returns(curve_df, m_cols)
    mat_df = rets_df[m_cols].dropna()

    # Fallback gracefully on tiny sample datasets
    if len(mat_df) < 30 or len(m_cols) < 12:
        daily_vols = np.full(12, 0.032)
        evr = [0.85, 0.10, 0.03]
        garch_cond_ann_vol = 0.55
        loadings = np.zeros((3, 12))
        loadings[0, :] = np.linspace(1.2, 0.6, 12) / np.sqrt(12)
        loadings[1, :] = np.linspace(-1.0, 1.0, 12) / np.sqrt(12)
        loadings[2, :] = np.cos(np.linspace(0, np.pi, 12)) / np.sqrt(12)
        factor_daily_stds = np.array([0.08, 0.025, 0.012])
        vol_scale = 1.0
    else:
        X_mat = mat_df.to_numpy(dtype=float)
        pca = PCA(n_components=3, random_state=seed)
        scores = pca.fit_transform(X_mat)
        evr = [round(float(v), 4) for v in pca.explained_variance_ratio_]
        loadings = pca.components_  # shape (3, 12)
        factor_daily_stds = np.std(scores, axis=0, ddof=1)
        daily_vols = np.std(X_mat, axis=0, ddof=1)

        # GARCH(1,1) on M1 roll-free log-returns (%)
        m1_pct = mat_df["M1"].to_numpy(dtype=float) * 100.0
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                am = arch_model(m1_pct, vol="Garch", p=1, q=1, mean="Zero", dist="normal")
                g_res = am.fit(disp="off", show_warning=False)
                cond_vol_daily = float(g_res.conditional_volatility[-1]) / 100.0
                garch_cond_ann_vol = cond_vol_daily * np.sqrt(252.0)
                hist_m1_daily = float(np.std(mat_df["M1"].to_numpy(dtype=float), ddof=1))
                vol_scale = float(np.clip(cond_vol_daily / max(hist_m1_daily, 1e-4), 0.5, 2.0))
        except Exception:
            garch_cond_ann_vol = float(daily_vols[0] * np.sqrt(252.0))
            vol_scale = 1.0

    # Intrinsic LP at t=0 on M1..M12
    intrinsic_val, inj_0, wth_0, stk_0 = _solve_storage_lp(f0_12)

    # Simulate n_paths monthly forward-curve trajectories using calibrated 3-factor PCA + GARCH
    rng = np.random.default_rng(seed)
    n_months = len(f0_12)
    dt_days = 21.0  # ~21 trading days per month
    sqrt_dt = np.sqrt(dt_days)

    # Monthly factor shock matrix: (n_paths, n_months - 1, 3)
    z = rng.standard_normal((n_paths, n_months - 1, 3))
    scaled_f_std = factor_daily_stds * vol_scale * sqrt_dt
    # Project factor shocks to monthly log-returns across remaining tenors
    dlog_f = np.einsum("ptk,kj->ptj", z * scaled_f_std[None, None, :], loadings)
    # Martingale drift adjustment (-0.5 * var) so E[F_t] == F_0 (no spurious directional drift)
    tenor_var = np.sum((scaled_f_std[:, None] * loadings) ** 2, axis=0)

    # Rolling-Intrinsic Valuation (rebalance at bi-monthly checkpoints to stay < 0.6s)
    rebal_months = list(range(1, n_months - 1, 2))
    path_pnls = np.empty(n_paths, dtype=float)

    for p in range(n_paths):
        # Current locked-in schedule (net withdrawal w - i) and locked PnL at t=0
        sched_i = inj_0.copy()
        sched_w = wth_0.copy()
        locked_pnl = float(
            np.sum(f0_12 * (sched_w - sched_i) - VAR_COST_EUR_MWH * (sched_i + sched_w))
        )
        f_cur = f0_12.copy()

        for m in range(1, n_months - 1):
            # Evolve still-open forward contracts m..n_months-1
            f_cur[m:] = f_cur[m:] * np.exp(dlog_f[p, m - 1, m:] - 0.5 * tenor_var[m:])
            if m not in rebal_months:
                continue

            # Inventory already committed up to month m-1
            s_m = float(np.sum(sched_i[:m] - sched_w[:m]))
            s_m = float(np.clip(s_m, 0.0, WGV_NORM_GWH))

            # Value of keeping existing remaining schedule vs re-optimizing from month m onward
            rem_f = f_cur[m:]
            hold_rem = float(
                np.sum(
                    rem_f * (sched_w[m:] - sched_i[m:])
                    - VAR_COST_EUR_MWH * (sched_i[m:] + sched_w[m:])
                )
            )
            opt_per_wgv, new_i, new_w, _ = _solve_storage_lp(rem_f, s0_gwh=s_m, s_end_gwh=0.0)
            opt_rem = opt_per_wgv * WGV_NORM_GWH

            # Re-hedge lock-in: delta profit is strictly >= 0 by LP optimality
            if opt_rem > hold_rem + 1e-6:
                locked_pnl += opt_rem - hold_rem
                sched_i[m:] = new_i
                sched_w[m:] = new_w

        path_pnls[p] = locked_pnl / WGV_NORM_GWH

    total_val = float(np.mean(path_pnls))
    extrinsic_val = max(0.0, total_val - intrinsic_val)

    return {
        "intrinsic_eur_mwh": round(intrinsic_val, 3),
        "extrinsic_eur_mwh": round(extrinsic_val, 3),
        "total_option_eur_mwh": round(total_val, 3),
        "option_p90_eur_mwh": round(float(np.percentile(path_pnls, 90)), 3),
        "pca_explained_variance": evr,
        "garch_cond_ann_vol_pct": round(garch_cond_ann_vol * 100.0, 2),
        "inj_schedule_gwh": inj_0,
        "with_schedule_gwh": wth_0,
        "stock_schedule_gwh": stk_0,
    }


def _compute_var_metrics(
    daily_chg: pd.Series,
    notional_mwh: float,
    *,
    window: int = 252,
) -> dict[str, float]:
    """Compute 95% and 99% Historical and Parametric 1-day VaR in EUR/MWh and EUR."""
    s = daily_chg.dropna().tail(window).astype(float)
    if len(s) < 10:
        return {
            "notional_mwh": round(notional_mwh, 1),
            "hist_var95_eur_mwh": 0.0,
            "hist_var99_eur_mwh": 0.0,
            "param_var95_eur_mwh": 0.0,
            "param_var99_eur_mwh": 0.0,
            "hist_var95_eur": 0.0,
            "hist_var99_eur": 0.0,
            "param_var95_eur": 0.0,
            "param_var99_eur": 0.0,
        }
    sigma = float(s.std(ddof=1))
    hist_95 = float(max(0.0, -np.percentile(s, 5)))
    hist_99 = float(max(0.0, -np.percentile(s, 1)))
    param_95 = float(norm.ppf(0.95) * sigma)
    param_99 = float(norm.ppf(0.99) * sigma)
    return {
        "notional_mwh": round(notional_mwh, 1),
        "hist_var95_eur_mwh": round(hist_95, 3),
        "hist_var99_eur_mwh": round(hist_99, 3),
        "param_var95_eur_mwh": round(param_95, 3),
        "param_var99_eur_mwh": round(param_99, 3),
        "hist_var95_eur": round(hist_95 * notional_mwh, 0),
        "hist_var99_eur": round(hist_99 * notional_mwh, 0),
        "param_var95_eur": round(param_95 * notional_mwh, 0),
        "param_var99_eur": round(param_99 * notional_mwh, 0),
    }


def run_curve_storage_opt(store: MedallionStore, *, sample: bool = False) -> dict[str, Any]:
    """Run Model 4: Fixed-Delivery Curve Analytics, Storage Option Pricer & 10 MW Risk Book."""
    balance_df, curve_df, spreads_df = load_core_inputs(store, sample=sample)
    eu_storage_df = load_optional_silver(store, "eu_storage_daily", sample=sample)

    has_eu = (
        eu_storage_df is not None
        and not eu_storage_df.empty
        and {"Date", "country", "full_pct"}.issubset(eu_storage_df.columns)
    )
    data_mode = "live_enriched" if has_eu else "balance_curve_only"

    # 1. Storage-Spread Convexity Quantile Regression (QuantReg q=0.10, 0.50, 0.90)
    bal = balance_df[["Date", "Storage_Fullness_Pct"]].copy().sort_values("Date")
    bal["doy"] = bal["Date"].dt.dayofyear
    doy_norm_5y = bal.tail(365 * 5).groupby("doy")["Storage_Fullness_Pct"].mean()
    bal["storage_norm_5y_pct"] = (
        bal["doy"].map(doy_norm_5y).fillna(bal["Storage_Fullness_Pct"].mean())
    )
    bal["storage_dev_5y_pct"] = bal["Storage_Fullness_Pct"] - bal["storage_norm_5y_pct"]

    clean_spr = spreads_df.loc[
        (~spreads_df["is_frozen_holiday"]) & (~spreads_df["is_bad_quarter_end"])
    ].copy()
    conv_df = pd.merge_asof(
        clean_spr.sort_values("trade_date"),
        bal.rename(columns={"Date": "trade_date"}).sort_values("trade_date"),
        on="trade_date",
        direction="backward",
    )
    reg_df = conv_df[["trade_date", "Win_Sum_Fixed", "storage_dev_5y_pct"]].dropna().copy()

    quant_params: dict[str, dict[str, float]] = {}
    if len(reg_df) >= 25:
        X_q = pd.DataFrame(
            {
                "const": 1.0,
                "dev": reg_df["storage_dev_5y_pct"].to_numpy(dtype=float),
                "dev_sq": (reg_df["storage_dev_5y_pct"].to_numpy(dtype=float) ** 2) / 100.0,
            },
            index=reg_df.index,
        )
        y_q = reg_df["Win_Sum_Fixed"].to_numpy(dtype=float)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            for q in (0.10, 0.50, 0.90):
                q_res = QuantReg(y_q, X_q).fit(q=q, max_iter=500)
                reg_df[f"win_sum_q{int(q * 100)}"] = q_res.predict(X_q).to_numpy(dtype=float)
                quant_params[f"q{int(q * 100)}"] = {
                    "intercept": round(float(q_res.params["const"]), 4),
                    "slope_dev": round(float(q_res.params["dev"]), 4),
                    "convexity_dev_sq": round(float(q_res.params["dev_sq"]), 4),
                }
    else:
        for q in (10, 50, 90):
            reg_df[f"win_sum_q{q}"] = (
                float(reg_df["Win_Sum_Fixed"].median()) if not reg_df.empty else 0.0
            )

    # 2 & 3. Intrinsic Storage LP & Extrinsic Rolling-Intrinsic Option Pricer (PCA + GARCH)
    clean_curve = curve_df.loc[curve_df["is_clean_trading_day"]].sort_values("trade_date").copy()
    latest_c = clean_curve.iloc[-1]
    as_of_curve = latest_c["trade_date"]

    m12_cols = [f"M{k}" for k in range(1, 13)]
    f0_12 = np.array([float(latest_c[c]) for c in m12_cols], dtype=float)
    f0_12 = pd.Series(f0_12).interpolate().bfill().ffill().to_numpy(dtype=float)

    m24_cols = [
        f"M{k}"
        for k in range(1, 25)
        if f"M{k}" in clean_curve.columns and pd.notna(latest_c[f"M{k}"])
    ]
    f0_full = np.array([float(latest_c[c]) for c in m24_cols], dtype=float)
    intrinsic_24m, _, _, _ = (
        _solve_storage_lp(f0_full)
        if len(f0_full) >= 12
        else (0.0, np.array([]), np.array([]), np.array([]))
    )

    opt_res = _calibrate_pca_garch_and_rolling_intrinsic(curve_df, f0_12)

    # 4. Samuelson Realized Volatility Term Structure (M1 -> Y2)
    sam_tenors = [
        t for t in ("M1", "M2", "M3", "M6", "M12", "Q1", "Y1", "Y2") if t in clean_curve.columns
    ]
    rets_sam = _roll_free_log_returns(curve_df, sam_tenors)
    samuelson_vol: dict[str, dict[str, float | None]] = {}
    for tenor in sam_tenors:
        s = rets_sam[tenor].dropna()
        samuelson_vol[tenor] = {}
        for w in (20, 60, 252):
            val = (
                float(s.tail(w).std(ddof=1) * np.sqrt(252.0) * 100.0)
                if len(s) >= min(w, 10)
                else None
            )
            samuelson_vol[tenor][f"vol_{w}d_pct"] = (
                round(val, 2) if val is not None and not np.isnan(val) else None
            )

    # 10 MW Risk Book 1-day VaR (M1 directional & Win_Sum_Fixed seasonal spread)
    next_m_year = as_of_curve.year + (1 if as_of_curve.month == 12 else 0)
    next_m_month = 1 if as_of_curve.month == 12 else as_of_curve.month + 1
    days_in_m1 = calendar.monthrange(next_m_year, next_m_month)[1]
    notional_m1_mwh = BOOK_MW * 24.0 * days_in_m1
    notional_spread_mwh = BOOK_MW * SEASON_HOURS

    # Roll-free M1 daily price change
    is_roll = clean_curve["trade_date"].dt.month != clean_curve["trade_date"].shift(1).dt.month
    m1_daily_chg = clean_curve["M1"].diff().mask(is_roll)
    spread_daily_chg = clean_spr["Win_Sum_Fixed_Daily_Chg"]

    var_m1 = _compute_var_metrics(m1_daily_chg, notional_m1_mwh, window=252)
    var_spread = _compute_var_metrics(spread_daily_chg, notional_spread_mwh, window=252)

    # Assemble Gold Parquet table (daily convexity + rolling vol time series)
    out_df = conv_df[
        [
            "trade_date",
            "M1_M2",
            "Q1_Q2",
            "Y1_Y2",
            "Win_Sum_Fixed",
            "Win_Sum_Fixed_Label",
            "Win_Sum_Fixed_Daily_Chg",
            "Storage_Fullness_Pct",
            "storage_dev_5y_pct",
        ]
    ].merge(
        reg_df[["trade_date", "win_sum_q10", "win_sum_q50", "win_sum_q90"]],
        on="trade_date",
        how="left",
    )
    m1_roll_vol_20 = rets_sam["M1"].rolling(20, min_periods=10).std() * np.sqrt(252.0) * 100.0
    m1_vol_df = pd.DataFrame(
        {"trade_date": rets_sam["trade_date"], "m1_realized_vol_20d_pct": m1_roll_vol_20}
    )
    out_df = out_df.merge(m1_vol_df, on="trade_date", how="left")
    out_df["intrinsic_12m_eur_mwh"] = opt_res["intrinsic_eur_mwh"]
    out_df["extrinsic_12m_eur_mwh"] = opt_res["extrinsic_eur_mwh"]
    out_df["total_option_12m_eur_mwh"] = opt_res["total_option_eur_mwh"]
    out_df["data_mode"] = data_mode

    parquet_path = store.write(out_df, "gold", "model_curve_storage_opt")

    # Dark-mode 2x2 interactive Plotly figure
    fig = make_subplots(
        rows=2,
        cols=2,
        vertical_spacing=0.18,
        horizontal_spacing=0.10,
        subplot_titles=(
            "Storage–Spread Convexity (QuantReg Q10/Q50/Q90)",
            f"Forward Curve ({as_of_curve.strftime('%Y-%m-%d')}) & Intrinsic LP Schedule",
            "Samuelson Realized Volatility Term Structure (Annualized %)",
            "Storage Option Value (EUR/MWh) & 10 MW 1-Day 95% VaR (kEUR)",
        ),
    )

    # (1,1) Storage-Spread Convexity
    plot_q = reg_df.sort_values("storage_dev_5y_pct")
    fig.add_trace(
        go.Scatter(
            x=reg_df["storage_dev_5y_pct"],
            y=reg_df["Win_Sum_Fixed"],
            mode="markers",
            name="Historical Win-Sum Fixed",
            marker={"color": PALETTE["slate"], "size": 3.5, "opacity": 0.45},
        ),
        row=1,
        col=1,
    )
    for q_col, q_lbl, q_clr in (
        ("win_sum_q90", "Q90 (Tight/Contango)", PALETTE["emerald"]),
        ("win_sum_q50", "Q50 Median", PALETTE["cyan"]),
        ("win_sum_q10", "Q10 (Inversion Tail)", PALETTE["rose"]),
    ):
        if q_col in plot_q.columns:
            fig.add_trace(
                go.Scatter(
                    x=plot_q["storage_dev_5y_pct"],
                    y=plot_q[q_col],
                    name=q_lbl,
                    line={"color": q_clr, "width": 2.0},
                ),
                row=1,
                col=1,
            )
    if not reg_df.empty:
        cur_pt = reg_df.iloc[-1]
        fig.add_trace(
            go.Scatter(
                x=[cur_pt["storage_dev_5y_pct"]],
                y=[cur_pt["Win_Sum_Fixed"]],
                mode="markers",
                name="Latest Print",
                marker={"color": PALETTE["amber"], "size": 10, "symbol": "diamond"},
            ),
            row=1,
            col=1,
        )

    # (1,2) Forward Curve + Intrinsic LP Schedule
    net_sched = opt_res["with_schedule_gwh"] - opt_res["inj_schedule_gwh"]
    fig.add_trace(
        go.Scatter(
            x=m12_cols,
            y=f0_12,
            name="TTF M1..M12 (EUR/MWh)",
            line={"color": PALETTE["cyan"], "width": 2.4},
            mode="lines+markers",
        ),
        row=1,
        col=2,
    )
    fig.add_trace(
        go.Bar(
            x=m12_cols,
            y=net_sched,
            name="LP Net With(+)/Inj(-) GWh",
            marker_color=[PALETTE["emerald"] if v >= 0 else PALETTE["amber"] for v in net_sched],
            opacity=0.65,
        ),
        row=1,
        col=2,
    )

    # (2,1) Samuelson Realized Vol Term Structure
    for w_key, w_lbl, w_clr in (
        ("vol_20d_pct", "20d Realized Vol", PALETTE["rose"]),
        ("vol_60d_pct", "60d Realized Vol", PALETTE["amber"]),
        ("vol_252d_pct", "252d Realized Vol", PALETTE["cyan"]),
    ):
        fig.add_trace(
            go.Scatter(
                x=sam_tenors,
                y=[samuelson_vol[t][w_key] for t in sam_tenors],
                name=w_lbl,
                line={"color": w_clr, "width": 2.0},
                mode="lines+markers",
            ),
            row=2,
            col=1,
        )

    # (2,2) Option Valuation & 10 MW VaR comparison
    fig.add_trace(
        go.Bar(
            x=["Intrinsic\n(EUR/MWh)", "Extrinsic\n(EUR/MWh)", "Total Opt\n(EUR/MWh)"],
            y=[
                opt_res["intrinsic_eur_mwh"],
                opt_res["extrinsic_eur_mwh"],
                opt_res["total_option_eur_mwh"],
            ],
            name="Storage Value (EUR/MWh)",
            marker_color=[PALETTE["amber"], PALETTE["violet"], PALETTE["emerald"]],
            text=[
                f"{opt_res['intrinsic_eur_mwh']:.2f}",
                f"{opt_res['extrinsic_eur_mwh']:.2f}",
                f"{opt_res['total_option_eur_mwh']:.2f}",
            ],
            textposition="outside",
        ),
        row=2,
        col=2,
    )

    fig.update_xaxes(title_text="NL Storage Dev vs 5Y (%)", row=1, col=1)
    fig.update_yaxes(title_text="Win-Sum Fixed (EUR/MWh)", row=1, col=1)
    fig.update_yaxes(title_text="EUR/MWh & GWh", row=1, col=2)
    fig.update_yaxes(title_text="Annualized Vol (%)", row=2, col=1)
    fig.update_yaxes(title_text="EUR/MWh of WGV", row=2, col=2)

    latest_win_sum = (
        float(clean_spr["Win_Sum_Fixed"].dropna().iloc[-1])
        if clean_spr["Win_Sum_Fixed"].notna().any()
        else 0.0
    )
    latest_label = (
        str(clean_spr["Win_Sum_Fixed_Label"].dropna().iloc[-1])
        if clean_spr["Win_Sum_Fixed_Label"].notna().any()
        else "Win-Sum"
    )

    apply_desk_theme(
        fig,
        title="Model 4 — Curve Convexity, Rolling-Intrinsic Storage Option & 10 MW VaR",
        subtitle=(
            f"{latest_label} = {latest_win_sum:+.2f} EUR/MWh | "
            f"12M Opt: Intrinsic {opt_res['intrinsic_eur_mwh']:.2f} + "
            f"Extrinsic {opt_res['extrinsic_eur_mwh']:.2f} "
            f"= {opt_res['total_option_eur_mwh']:.2f} EUR/MWh | "
            f"10 MW M1 95% VaR = €{var_m1['hist_var95_eur']:,.0f}"
        ),
        height=680,
    )
    fig_json, fig_png = save_figure(fig, store.gold_dir / "figures", "model4_curve_storage_opt")

    return {
        "model": "curve_storage_opt",
        "data_mode": data_mode,
        "row_count": len(out_df),
        "parquet_path": f"data/gold/{parquet_path.name}",
        "figure_json": f"data/gold/figures/{fig_json.name}",
        "figure_png": f"data/gold/figures/{fig_png.name}",
        "as_of_curve_date": as_of_curve.strftime("%Y-%m-%d"),
        "active_spread_label": latest_label,
        "active_win_sum_fixed_eur_mwh": round(latest_win_sum, 3),
        "latest_storage_dev_5y_pct": (
            round(float(reg_df["storage_dev_5y_pct"].iloc[-1]), 2) if not reg_df.empty else None
        ),
        "quant_reg_params": quant_params,
        "storage_option": {
            "wgv_norm_gwh": WGV_NORM_GWH,
            "intrinsic_12m_eur_mwh": opt_res["intrinsic_eur_mwh"],
            "intrinsic_24m_eur_mwh": round(intrinsic_24m, 3),
            "extrinsic_12m_eur_mwh": opt_res["extrinsic_eur_mwh"],
            "total_option_12m_eur_mwh": opt_res["total_option_eur_mwh"],
            "option_p90_12m_eur_mwh": opt_res["option_p90_eur_mwh"],
            "pca_explained_variance": opt_res["pca_explained_variance"],
            "garch_cond_ann_vol_pct": opt_res["garch_cond_ann_vol_pct"],
        },
        "samuelson_vol_term_structure": samuelson_vol,
        "risk_book_10mw": {
            "book_mw": BOOK_MW,
            "m1_directional": var_m1,
            "seasonal_spread": var_spread,
        },
    }
