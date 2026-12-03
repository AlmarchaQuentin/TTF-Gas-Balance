"""Historical parity regression tests comparing v2 `build_balance` to v1 baseline CSV."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from ttf_gas.transform.balance import build_balance
from ttf_gas.validation.schemas import (
    DEAD_BALANCE_COLUMNS,
    DEMAND_COLUMNS,
    SUPPLY_COLUMNS,
    validate_balance_df,
    validate_cleaning_log_df,
)


def test_historical_parity_against_v1_balance_csv(
    real_supply_csv: Path,
    real_demand_csv: Path,
    real_storage_csv: Path,
    real_balance_csv: Path,
) -> None:
    """v2 `build_balance` must reproduce 2016-01-01..2026-11-02 (3,959 rows) with exact
    parity on non-cleaned days while passing every Pandera hard-fail validation gate.
    """
    supply = pd.read_csv(real_supply_csv, parse_dates=["Date"])
    demand = pd.read_csv(real_demand_csv, parse_dates=["Date"])
    storage = pd.read_csv(real_storage_csv, parse_dates=["Date"])
    v1 = pd.read_csv(real_balance_csv, parse_dates=["Date"]).sort_values("Date").reset_index(
        drop=True
    )

    bal, cleaning_log = build_balance(supply, demand, storage, start_date="2016-01-01")
    bal = bal.copy()
    bal["Date"] = pd.to_datetime(bal["Date"])
    bal = bal.sort_values("Date").reset_index(drop=True)

    # 1. Exact row count & contiguous date span
    assert len(bal) == 3959
    assert len(bal) == len(v1)
    assert bal["Date"].iloc[0] == pd.Timestamp("2016-01-01")
    assert bal["Date"].iloc[-1] == pd.Timestamp("2026-11-02")

    # 2. Dead columns removed
    for dead_col in DEAD_BALANCE_COLUMNS:
        assert dead_col not in bal.columns

    # 3. Full Pandera validation gates pass on 100% of rows
    bal_report = validate_balance_df(
        bal,
        check_freshness=False,
        require_start_date="2016-01-01",
    )
    assert bal_report.passed is True, f"Balance validation failed: {bal_report.errors}"
    assert bal_report.max_balance_residual_gwh <= 0.05

    log_report = validate_cleaning_log_df(cleaning_log)
    assert log_report.passed is True, f"Cleaning log validation failed: {log_report.errors}"

    # 4. Exact parity on non-cleaned historical days
    v1_clean_mask = v1["Cleaning_Flag"].isna()
    v2_clean_mask = (
        bal["Cleaning_Flag"].isna()
        if "Cleaning_Flag" in bal.columns
        else pd.Series(True, index=bal.index)
    )
    uncleaned = v1_clean_mask & v2_clean_mask

    # Ensure causal MAD did not over-clean valid historical days (v1 had 11 cleaned days)
    assert int(uncleaned.sum()) >= 3920, (
        f"Too many rows flagged as cleaned: {len(bal) - int(uncleaned.sum())}"
    )

    v1_supply_total = v1[list(SUPPLY_COLUMNS)].sum(axis=1)
    v1_demand_total = v1[list(DEMAND_COLUMNS)].sum(axis=1)
    v1_storage_net = v1["Storage_With"] - v1["Storage_Inj"]

    compare_pairs = [
        ("Supply_Total", bal["Supply_Total"], v1_supply_total),
        ("Demand_Total", bal["Demand_Total"], v1_demand_total),
        ("Storage_Inj", bal["Storage_Inj"], v1["Storage_Inj"]),
        ("Storage_With", bal["Storage_With"], v1["Storage_With"]),
        ("Storage_Net", bal["Storage_Net"], v1_storage_net),
        ("Storage_Fullness_Pct", bal["Storage_Fullness_Pct"], v1["Storage_Fullness_Pct"]),
        ("UIG", bal["UIG"], v1["UIG"]),
    ]
    for name, s_v2, s_v1 in compare_pairs:
        max_diff = float((s_v2[uncleaned] - s_v1[uncleaned]).abs().max())
        assert max_diff <= 0.05, (
            f"Parity drift on {name} across {int(uncleaned.sum())} uncleaned days: "
            f"max |diff| = {max_diff:.4f} GWh/d"
        )

    for flow_col in (*SUPPLY_COLUMNS, *DEMAND_COLUMNS):
        max_diff = float((bal.loc[uncleaned, flow_col] - v1.loc[uncleaned, flow_col]).abs().max())
        assert max_diff <= 0.05, (
            f"Parity drift on {flow_col} across uncleaned days: max |diff| = {max_diff:.4f}"
        )

    # Provenance flags identical across uncleaned days
    for src_col in ("GasToPower_source", "Industrial_source", "Storage_source"):
        assert (bal.loc[uncleaned, src_col] == v1.loc[uncleaned, src_col]).all(), (
            f"Provenance mismatch in {src_col}"
        )

    # Mass-balance UIG noise stays tight (no DE-storage omission or sign inversion):
    # Excluding 2020 (where AGSI fallback replaces missing GTS storage meters), std is ~28 GWh/d.
    uig_excl_2020 = bal.loc[bal["Date"].dt.year != 2020, "UIG"]
    assert float(uig_excl_2020.std()) < 35.0
    assert float(bal["UIG"].std()) < 65.0
