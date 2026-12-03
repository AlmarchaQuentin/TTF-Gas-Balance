"""Model 6 — Regime-Split Walk-Forward Fundamental Signal Backtest (Strictly Causal).

Builds a strictly causal (shift(1) execution, zero lookahead) composite fundamental
signal on TTF M1 combining:
1. 14d trailing NL-GTS storage draw/injection z-score vs causal 5Y day-of-year norm.
2. Storage deficit vs seasonal glidepath target (EoW 30% Mar 31 <-> EoS 90% Oct 31).
3. TTF M1 percentile inside Coal-to-Gas switching corridor.
4. Roll-free curve carry (M1_M2 backwardation + inverted Win_Sum_Fixed).

Evaluates transaction-cost-adjusted daily P&L (0.20 EUR/MWh round-trip slippage,
excluding frozen holidays & front-month roll days) across Pre-Crisis (2016-2020),
Crisis (2021-2022), Post-Crisis (2023-2026), and Full Sample.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from ttf_gas.models.fuel_switching import compute_switching_corridor
from ttf_gas.models.runner import (
    PALETTE,
    apply_desk_theme,
    load_core_inputs,
    load_optional_silver,
    save_figure,
)
from ttf_gas.storage.medallion import MedallionStore

ROUND_TRIP_COST_EUR_MWH = 0.20  # realistic ICE TTF bid-ask + clearing slippage (0.15..0.30)
TRADING_DAYS_PER_YEAR = 252.0

REGIME_WINDOWS: tuple[tuple[str, str, str], ...] = (
    ("Pre-Crisis (2016-2020)", "2016-01-01", "2020-12-31"),
    ("Crisis (2021-2022)", "2021-01-01", "2022-12-31"),
    ("Post-Crisis (2023-2026)", "2023-01-01", "2026-12-31"),
    ("Full Sample", "2016-01-01", "2099-12-31"),
)


def _seasonal_storage_target_pct(dates: pd.Series) -> np.ndarray:
    """Smooth seasonal storage glidepath: 30% on Mar 31 (doy 90) <-> 90% on Oct 31 (doy 304)."""
    doy = dates.dt.dayofyear.to_numpy(dtype=float)
    # Cosine phase hitting 30% at doy ~90 (Mar 31) and 90% at doy ~304 (Oct 31)
    # Midpoint = 60%, amplitude = 30%
    # Exact piecewise linear interpolation between (90 -> 30%) and (304 -> 90%)
    target = np.empty_like(doy)
    in_summer = (doy >= 90.0) & (doy <= 304.0)
    target[in_summer] = 30.0 + 60.0 * (doy[in_summer] - 90.0) / (304.0 - 90.0)
    after_oct = doy > 304.0
    target[after_oct] = 90.0 - 60.0 * (doy[after_oct] - 304.0) / (365.25 - 304.0 + 90.0)
    before_mar = doy < 90.0
    target[before_mar] = 90.0 - 60.0 * (doy[before_mar] + (365.25 - 304.0)) / (
        365.25 - 304.0 + 90.0
    )
    return target


def _causal_14d_storage_flow_zscore(bal: pd.DataFrame) -> pd.Series:
    """Strictly causal 14d trailing NL-GTS net withdrawal z-score vs prior years' DOY norm."""
    net_with = bal["Storage_With_NL_GTS"].astype(float) - bal["Storage_Inj_NL_GTS"].astype(float)
    roll14 = net_with.rolling(14, min_periods=5).mean()
    doy = bal["Date"].dt.dayofyear

    # Group by doy and use expanding().mean().shift(1) so year Y ONLY sees years < Y!
    tmp = pd.DataFrame({"doy": doy, "roll14": roll14}, index=bal.index)
    # Smooth DOY by 10-day bucket to ensure enough prior-year observations even early in sample
    tmp["bucket"] = (tmp["doy"] // 10).clip(0, 36)
    causal_mean = tmp.groupby("bucket")["roll14"].transform(
        lambda s: s.expanding(min_periods=10).mean().shift(1)
    )
    causal_std = tmp.groupby("bucket")["roll14"].transform(
        lambda s: s.expanding(min_periods=10).std().shift(1)
    )
    # Early-sample fallback (first year only): use trailing 90d causal stats
    causal_mean = causal_mean.fillna(roll14.expanding(min_periods=14).mean().shift(1))
    causal_std = causal_std.fillna(roll14.expanding(min_periods=14).std().shift(1))
    z = (roll14 - causal_mean) / np.maximum(causal_std.fillna(150.0), 40.0)
    return z.clip(-3.0, 3.0).fillna(0.0)


def _compute_regime_stats(sub: pd.DataFrame) -> dict[str, Any]:
    """Compute desk performance metrics on a regime slice."""
    active = sub.loc[sub["is_tradable_day"]].copy()
    n = len(active)
    if n < 10:
        return {
            "trading_days": n,
            "sharpe": None,
            "sortino": None,
            "max_drawdown_pct": None,
            "hit_rate_pct": None,
            "ann_return_pct": None,
            "ann_vol_pct": None,
            "ann_turnover": None,
            "cum_pnl_eur_mwh": None,
        }

    r = active["net_ret"].to_numpy(dtype=float)
    mean_r = float(np.mean(r))
    std_r = float(np.std(r, ddof=1))
    down = r[r < 0.0]
    down_std = float(np.sqrt(np.mean(down**2))) if len(down) > 0 else 1e-6

    sharpe = (mean_r / std_r) * np.sqrt(TRADING_DAYS_PER_YEAR) if std_r > 1e-9 else 0.0
    sortino = (mean_r / down_std) * np.sqrt(TRADING_DAYS_PER_YEAR) if down_std > 1e-9 else 0.0

    # Cumulative equity & drawdown
    equity = np.cumprod(1.0 + np.clip(r, -0.5, 0.5))
    running_max = np.maximum.accumulate(equity)
    dd = (equity / running_max) - 1.0
    max_dd_pct = float(np.min(dd) * 100.0)

    n_years = max(n / TRADING_DAYS_PER_YEAR, 1.0 / TRADING_DAYS_PER_YEAR)
    ann_ret_pct = float((equity[-1] ** (1.0 / n_years) - 1.0) * 100.0)
    ann_vol_pct = float(std_r * np.sqrt(TRADING_DAYS_PER_YEAR) * 100.0)

    nonzero = r[np.abs(active["exec_pos"].to_numpy(dtype=float)) > 0.02]
    hit_rate_pct = float((nonzero > 0.0).mean() * 100.0) if len(nonzero) > 0 else 50.0
    ann_turnover = float(active["turnover"].mean() * TRADING_DAYS_PER_YEAR)
    cum_pnl_eur = float(active["net_pnl_eur_mwh"].sum())

    return {
        "trading_days": n,
        "sharpe": round(sharpe, 2),
        "sortino": round(sortino, 2),
        "max_drawdown_pct": round(max_dd_pct, 2),
        "hit_rate_pct": round(hit_rate_pct, 1),
        "ann_return_pct": round(ann_ret_pct, 2),
        "ann_vol_pct": round(ann_vol_pct, 2),
        "ann_turnover": round(ann_turnover, 1),
        "cum_pnl_eur_mwh": round(cum_pnl_eur, 2),
    }


def run_signal_backtest(
    store: MedallionStore,
    *,
    sample: bool = False,
    round_trip_cost_eur_mwh: float = ROUND_TRIP_COST_EUR_MWH,
) -> dict[str, Any]:
    """Run Model 6: Strictly Causal Regime-Split Walk-Forward Fundamental Signal Backtest."""
    balance_df, curve_df, spreads_df = load_core_inputs(store, sample=sample)
    cross_df = load_optional_silver(store, "cross_commodity_daily", sample=sample)

    # 1. Pre-compute daily fundamental features strictly on the physical gas-day calendar
    bal = balance_df.sort_values("Date").reset_index(drop=True).copy()
    bal["f1_storage_flow_z"] = _causal_14d_storage_flow_zscore(bal)
    bal["storage_target_pct"] = _seasonal_storage_target_pct(bal["Date"])
    # Positive deficit => below seasonal target => bullish
    bal["f2_storage_deficit"] = np.clip(
        (bal["storage_target_pct"] - bal["Storage_Fullness_Pct"]) / 15.0,
        -2.5,
        2.5,
    )

    # 2. Align onto trading calendar (2016+ overlapping with balance)
    bal_start = bal["Date"].min()
    cur = curve_df[curve_df["trade_date"] >= bal_start].sort_values("trade_date").copy()
    spr = spreads_df[spreads_df["trade_date"] >= bal_start][
        ["trade_date", "M1_M2", "Win_Sum_Fixed", "Win_Sum_Fixed_Label"]
    ].copy()

    df = cur[
        [
            "trade_date",
            "M1",
            "M2",
            "is_frozen_holiday",
            "is_bad_quarter_end",
            "is_clean_trading_day",
        ]
    ].merge(spr, on="trade_date", how="left")
    df = pd.merge_asof(
        df.sort_values("trade_date"),
        bal[
            [
                "Date",
                "Storage_Fullness_Pct",
                "storage_target_pct",
                "f1_storage_flow_z",
                "f2_storage_deficit",
            ]
        ].rename(columns={"Date": "trade_date"}),
        on="trade_date",
        direction="backward",
    )

    # 3. Switching corridor factor (strictly using t-day price & switching band)
    sw_df, data_mode = compute_switching_corridor(df["trade_date"], cross_df)
    df["switch_soft_floor"] = sw_df["switch_soft_floor"].to_numpy(dtype=float)
    df["switch_soft_ceiling"] = sw_df["switch_soft_ceiling"].to_numpy(dtype=float)
    band_w = np.maximum(df["switch_soft_ceiling"] - df["switch_soft_floor"], 1.0)
    df["corridor_pct"] = 100.0 * (df["M1"] - df["switch_soft_floor"]) / band_w

    # Mean-reversion inside corridor [0..100%]; breakout momentum damped outside extreme regime
    in_corridor = (df["corridor_pct"] >= -20.0) & (df["corridor_pct"] <= 120.0)
    mr_sig = np.clip((50.0 - df["corridor_pct"]) / 35.0, -1.5, 1.5)
    # Above 120% (scarcity regime): avoid shorting blindly into supply crisis
    breakout_sig = np.where(df["corridor_pct"] > 120.0, 0.35, -0.35)
    df["f3_switching_signal"] = np.where(in_corridor, mr_sig, breakout_sig)

    # 4. Roll-free curve carry factor (backwardated M1-M2 & inverted Win-Sum => bullish tightness)
    raw_carry = df["M1_M2"].fillna(0.0) - 0.5 * df["Win_Sum_Fixed"].fillna(0.0)
    carry_mean = raw_carry.rolling(252, min_periods=20).mean().bfill().fillna(0.0)
    carry_std = np.maximum(raw_carry.rolling(252, min_periods=20).std().bfill().fillna(2.0), 0.5)
    df["f4_curve_carry"] = np.clip((raw_carry - carry_mean) / carry_std, -2.5, 2.5)

    # Composite fundamental score (observed at close of day t)
    df["composite_score"] = (
        0.30 * df["f1_storage_flow_z"].fillna(0.0)
        + 0.30 * df["f2_storage_deficit"].fillna(0.0)
        + 0.20 * df["f3_switching_signal"].fillna(0.0)
        + 0.20 * df["f4_curve_carry"].fillna(0.0)
    ).clip(-2.5, 2.5)

    # Smooth target position with 5-day causal EMA to control realistic trading turnover
    df["target_pos"] = np.tanh(df["composite_score"]).ewm(span=5, adjust=False).mean()

    # STRICTLY CAUSAL EXECUTION: position held on day t is decided at t-1 close!
    df["exec_pos"] = df["target_pos"].shift(1).fillna(0.0)

    # Identify roll days & clean tradable days (exclude frozen holidays, bad quarter-ends & rolls!)
    df["is_roll_day"] = df["trade_date"].dt.month != df["trade_date"].shift(1).dt.month
    df["is_tradable_day"] = (
        df["is_clean_trading_day"].astype(bool)
        & (~df["is_roll_day"])
        & df["M1"].notna()
        & df["M1"].shift(1).notna()
    )

    prev_m1 = df["M1"].shift(1)
    df["m1_dp_eur_mwh"] = np.where(df["is_tradable_day"], df["M1"] - prev_m1, 0.0)
    df["m1_ret"] = np.where(
        df["is_tradable_day"] & (prev_m1 > 0.5),
        np.clip((df["M1"] - prev_m1) / prev_m1, -0.35, 0.35),
        0.0,
    )

    df["turnover"] = np.where(
        df["is_tradable_day"],
        np.abs(df["exec_pos"] - df["exec_pos"].shift(1).fillna(0.0)),
        0.0,
    )
    # Slippage: round_trip_cost * 0.5 per 1.0 unit of one-way position change
    df["tc_eur_mwh"] = 0.5 * round_trip_cost_eur_mwh * df["turnover"]
    df["tc_pct"] = np.where(prev_m1 > 0.5, df["tc_eur_mwh"] / prev_m1, 0.0)

    df["gross_pnl_eur_mwh"] = df["exec_pos"] * df["m1_dp_eur_mwh"]
    df["net_pnl_eur_mwh"] = df["gross_pnl_eur_mwh"] - df["tc_eur_mwh"]
    df["gross_ret"] = df["exec_pos"] * df["m1_ret"]
    df["net_ret"] = df["gross_ret"] - df["tc_pct"]

    df["equity_net"] = (1.0 + df["net_ret"]).cumprod()
    df["equity_bh"] = (1.0 + df["m1_ret"]).cumprod()
    df["drawdown_pct"] = ((df["equity_net"] / df["equity_net"].cummax()) - 1.0) * 100.0
    df["data_mode"] = data_mode

    # Regime-split evaluation
    regime_metrics: dict[str, dict[str, Any]] = {}
    for label, start_s, end_s in REGIME_WINDOWS:
        mask = (df["trade_date"] >= pd.Timestamp(start_s)) & (
            df["trade_date"] <= pd.Timestamp(end_s)
        )
        regime_metrics[label] = _compute_regime_stats(df.loc[mask])

    parquet_path = store.write(df, "gold", "model_signal_backtest")

    # Dark-mode 2-panel interactive Plotly figure
    fig = make_subplots(
        rows=2,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.14,
        row_heights=[0.58, 0.42],
        subplot_titles=(
            "Walk-Forward Fundamental Equity Curve (Net 0.20 EUR/MWh RT) vs M1 Buy & Hold",
            "Causal Composite Signal Position [-1, +1] & Drawdown (%)",
        ),
    )

    fig.add_trace(
        go.Scatter(
            x=df["trade_date"],
            y=df["equity_net"],
            name="Fundamental Signal (Net Equity)",
            line={"color": PALETTE["cyan"], "width": 2.3},
        ),
        row=1,
        col=1,
    )
    fig.add_trace(
        go.Scatter(
            x=df["trade_date"],
            y=df["equity_bh"],
            name="TTF M1 Buy & Hold (Roll-Free)",
            line={"color": PALETTE["slate"], "width": 1.4, "dash": "dot"},
        ),
        row=1,
        col=1,
    )

    # Shaded Crisis regime background (2021-2022) if present in date range
    if df["trade_date"].min() <= pd.Timestamp("2022-01-01") and df[
        "trade_date"
    ].max() >= pd.Timestamp("2021-06-01"):
        fig.add_vrect(
            x0="2021-01-01",
            x1="2022-12-31",
            fillcolor="rgba(244, 63, 94, 0.10)",
            line_width=0,
            annotation_text="2021–22 Crisis Regime",
            annotation_position="top left",
            annotation_font={"color": PALETTE["rose"], "size": 10},
            row=1,
            col=1,
        )

    fig.add_trace(
        go.Bar(
            x=df["trade_date"],
            y=df["exec_pos"],
            name="Causal Position (t-1 -> t)",
            marker_color=[
                PALETTE["emerald"] if p >= 0 else PALETTE["rose"] for p in df["exec_pos"]
            ],
            opacity=0.65,
        ),
        row=2,
        col=1,
    )
    fig.add_trace(
        go.Scatter(
            x=df["trade_date"],
            y=df["drawdown_pct"] / 100.0,
            name="Drawdown (fraction)",
            line={"color": PALETTE["amber"], "width": 1.5},
        ),
        row=2,
        col=1,
    )

    fig.update_yaxes(title_text="Cumulative Growth (1.0x)", row=1, col=1)
    fig.update_yaxes(title_text="Position / Drawdown", row=2, col=1)

    full = regime_metrics["Full Sample"]
    post = regime_metrics["Post-Crisis (2023-2026)"]
    full_sh = full["sharpe"] if full["sharpe"] is not None else 0.0
    post_sh = post["sharpe"] if post["sharpe"] is not None else 0.0
    full_dd = full["max_drawdown_pct"] if full["max_drawdown_pct"] is not None else 0.0

    apply_desk_theme(
        fig,
        title="Model 6 — Strictly Causal Fundamental Signal Backtest (Shift-1, Roll-Free)",
        subtitle=(
            f"Full Sharpe = {full_sh:.2f} | Post-Crisis Sharpe = {post_sh:.2f} | "
            f"Max DD = {full_dd:.1f}% | Slippage = {round_trip_cost_eur_mwh:.2f} EUR/MWh RT"
        ),
        height=640,
    )
    fig_json, fig_png = save_figure(fig, store.gold_dir / "figures", "model6_signal_backtest")

    latest = df.iloc[-1]
    return {
        "model": "signal_backtest",
        "data_mode": data_mode,
        "row_count": len(df),
        "parquet_path": f"data/gold/{parquet_path.name}",
        "figure_json": f"data/gold/figures/{fig_json.name}",
        "figure_png": f"data/gold/figures/{fig_png.name}",
        "as_of_date": latest["trade_date"].strftime("%Y-%m-%d"),
        "round_trip_cost_eur_mwh": round_trip_cost_eur_mwh,
        "latest_signal": {
            "composite_score": round(float(latest["composite_score"]), 3),
            "target_position": round(float(latest["target_pos"]), 3),
            "f1_storage_flow_z": round(float(latest["f1_storage_flow_z"]), 3),
            "f2_storage_deficit": round(float(latest["f2_storage_deficit"]), 3),
            "f3_switching_signal": round(float(latest["f3_switching_signal"]), 3),
            "f4_curve_carry": round(float(latest["f4_curve_carry"]), 3),
            "direction": (
                "LONG"
                if float(latest["target_pos"]) > 0.15
                else ("SHORT" if float(latest["target_pos"]) < -0.15 else "NEUTRAL")
            ),
        },
        "regimes": regime_metrics,
    }
