"""Storage NL vs DE-connected reconciliation tests (Fix #3).

Proves that exposing `Storage_Inj_NL_GTS`/`Storage_With_NL_GTS` separately from
`Storage_Inj_DE_Connected`/`Storage_With_DE_Connected` eliminates the 6.86 TWh/season
Summer 2026 reconciliation gap against NL AGSI stock change while preserving exact
total-grid storage identities.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest


def test_storage_split_identities_on_built_balance(
    real_supply_csv: Path,
    real_demand_csv: Path,
    real_storage_csv: Path,
) -> None:
    """Total Storage_Inj/With must equal NL_GTS + DE_Connected on 100% of rows."""
    balance_mod = pytest.importorskip("ttf_gas.transform.balance")
    supply = pd.read_csv(real_supply_csv, parse_dates=["Date"])
    demand = pd.read_csv(real_demand_csv, parse_dates=["Date"])
    storage = pd.read_csv(real_storage_csv, parse_dates=["Date"])

    bal, _ = balance_mod.build_balance(supply, demand, storage, start_date="2016-01-01")

    for col in [
        "Storage_Inj_NL_GTS",
        "Storage_With_NL_GTS",
        "Storage_Inj_DE_Connected",
        "Storage_With_DE_Connected",
        "Storage_Inj",
        "Storage_With",
        "Storage_Net",
    ]:
        assert col in bal.columns, f"Missing expected storage column: {col}"
        assert bal[col].notna().all(), f"Unexpected NaNs in {col}"

    inj_err = (
        bal["Storage_Inj"] - (bal["Storage_Inj_NL_GTS"] + bal["Storage_Inj_DE_Connected"])
    ).abs()
    with_err = (
        bal["Storage_With"] - (bal["Storage_With_NL_GTS"] + bal["Storage_With_DE_Connected"])
    ).abs()
    net_err = (bal["Storage_Net"] - (bal["Storage_With"] - bal["Storage_Inj"])).abs()

    assert inj_err.max() <= 0.05
    assert with_err.max() <= 0.05
    assert net_err.max() <= 0.05


def test_summer_2026_nl_only_reconciles_with_agsi_stock_change(
    real_storage_csv: Path,
) -> None:
    """Summer 2026 (Apr-Oct): NL-only flows match NL AGSI stock delta within ~1 TWh,
    whereas mixing DE-connected storages creates the audited ~6.86 TWh mismatch.
    """
    sto = pd.read_csv(real_storage_csv, parse_dates=["Date"]).sort_values("Date")
    s26 = sto[(sto["Date"] >= "2026-04-01") & (sto["Date"] <= "2026-10-31")].copy()
    assert len(s26) == 214

    # AGSI Storage_Gas_In_Storage is reported in GWh in ttf_storage_daily.csv
    mar31_stock_twh = (
        sto.loc[sto["Date"] == "2026-03-31", "Storage_Gas_In_Storage"].iloc[0] / 1000.0
    )
    oct31_stock_twh = (
        sto.loc[sto["Date"] == "2026-10-31", "Storage_Gas_In_Storage"].iloc[0] / 1000.0
    )
    delta_agsi_twh = oct31_stock_twh - mar31_stock_twh

    cum_nl_net_inj_twh = (
        s26["Storage_Inj_NL_GTS"] - s26["Storage_With_NL_GTS"]
    ).sum() / 1000.0
    cum_de_net_inj_twh = (
        s26["Storage_Inj_DE_Connected"] - s26["Storage_With_DE_Connected"]
    ).sum() / 1000.0
    cum_mixed_net_inj_twh = cum_nl_net_inj_twh + cum_de_net_inj_twh

    # Mixing DE-connected storages causes ~6.86-6.90 TWh mismatch
    mixed_gap_twh = abs(cum_mixed_net_inj_twh - delta_agsi_twh)
    assert mixed_gap_twh > 6.0, f"Expected >6 TWh mixed NL+DE mismatch, got {mixed_gap_twh:.2f}"

    # NL-only cumulative net injection matches NL AGSI stock change tightly (within 1.5 TWh)
    nl_gap_twh = abs(cum_nl_net_inj_twh - delta_agsi_twh)
    assert nl_gap_twh < 1.5, f"NL-only reconciliation gap too large: {nl_gap_twh:.3f} TWh"
    assert nl_gap_twh < mixed_gap_twh / 5.0


def test_summer_2026_built_balance_nl_reconciliation(
    real_supply_csv: Path,
    real_demand_csv: Path,
    real_storage_csv: Path,
) -> None:
    """End-to-end check that `build_balance` preserves tight NL-only Summer 2026 reconciliation."""
    balance_mod = pytest.importorskip("ttf_gas.transform.balance")
    supply = pd.read_csv(real_supply_csv, parse_dates=["Date"])
    demand = pd.read_csv(real_demand_csv, parse_dates=["Date"])
    storage = pd.read_csv(real_storage_csv, parse_dates=["Date"])

    bal, _ = balance_mod.build_balance(supply, demand, storage, start_date="2016-01-01")
    bal["Date"] = pd.to_datetime(bal["Date"])

    s26 = bal[(bal["Date"] >= "2026-04-01") & (bal["Date"] <= "2026-10-31")]
    mar31_stock_twh = (
        storage.loc[storage["Date"] == "2026-03-31", "Storage_Gas_In_Storage"].iloc[0] / 1000.0
    )
    oct31_stock_twh = (
        storage.loc[storage["Date"] == "2026-10-31", "Storage_Gas_In_Storage"].iloc[0] / 1000.0
    )
    delta_agsi_twh = oct31_stock_twh - mar31_stock_twh

    nl_net_inj_twh = (s26["Storage_Inj_NL_GTS"] - s26["Storage_With_NL_GTS"]).sum() / 1000.0
    assert abs(nl_net_inj_twh - delta_agsi_twh) < 1.5
