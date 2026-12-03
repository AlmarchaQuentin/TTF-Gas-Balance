"""Shared pytest fixtures and helpers for the TTF Gas Desk v2 test suite."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

# Ensure `src/` is importable even before `pip install -e .`
REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from ttf_gas.validation.schemas import (  # noqa: E402
    DEFAULT_EXCLUDED_PREFIXES,
    DEFAULT_EXCLUDED_SUBSTRINGS,
    DEFAULT_POINT_GROUPS,
    DEMAND_COLUMNS,
    SUPPLY_COLUMNS,
)


@pytest.fixture(scope="session")
def repo_root() -> Path:
    return REPO_ROOT


@pytest.fixture(scope="session")
def real_balance_csv(repo_root: Path) -> Path:
    return repo_root / "pipeline" / "transformation" / "ttf_gas_balance_daily.csv"


@pytest.fixture(scope="session")
def real_supply_csv(repo_root: Path) -> Path:
    return repo_root / "pipeline" / "extraction" / "supply" / "ttf_supply_daily.csv"


@pytest.fixture(scope="session")
def real_demand_csv(repo_root: Path) -> Path:
    return repo_root / "pipeline" / "extraction" / "demand" / "ttf_demand_daily.csv"


@pytest.fixture(scope="session")
def real_storage_csv(repo_root: Path) -> Path:
    return repo_root / "pipeline" / "extraction" / "storage" / "ttf_storage_daily.csv"


@pytest.fixture(scope="session")
def real_entsog_flows_csv(repo_root: Path) -> Path:
    return repo_root / "pipeline" / "extraction" / "raw" / "entsog_physical_flows.csv"


@pytest.fixture(scope="session")
def real_curve_csv(repo_root: Path) -> Path:
    return repo_root / "Gas Prices" / "db" / "ttf_curve_daily.csv"


@pytest.fixture(scope="session")
def point_groups_config() -> dict:
    """Default ENTSO-G point classification config matching `configs/entsog_points.yaml`."""
    return {
        "point_groups": {k: list(v) for k, v in DEFAULT_POINT_GROUPS.items()},
        "excluded_prefixes": list(DEFAULT_EXCLUDED_PREFIXES),
        "excluded_substrings": list(DEFAULT_EXCLUDED_SUBSTRINGS),
    }


def make_synthetic_balance_df(
    start: str = "2025-01-01",
    periods: int = 30,
) -> pd.DataFrame:
    """Build a physically consistent, schema-valid synthetic Silver balance DataFrame."""
    dates = pd.date_range(start, periods=periods, freq="D")
    rng = np.random.default_rng(42)

    data: dict[str, object] = {"Date": dates}
    for col in SUPPLY_COLUMNS:
        data[col] = np.round(rng.uniform(50.0, 250.0, size=periods), 2)
    for col in DEMAND_COLUMNS:
        data[col] = np.round(rng.uniform(40.0, 220.0, size=periods), 2)

    data["Storage_Inj_NL_GTS"] = np.round(rng.uniform(10.0, 120.0, size=periods), 2)
    data["Storage_With_NL_GTS"] = np.round(rng.uniform(10.0, 120.0, size=periods), 2)
    data["Storage_Inj_DE_Connected"] = np.round(rng.uniform(0.0, 40.0, size=periods), 2)
    data["Storage_With_DE_Connected"] = np.round(rng.uniform(0.0, 40.0, size=periods), 2)

    df = pd.DataFrame(data)
    df["Storage_Inj"] = (df["Storage_Inj_NL_GTS"] + df["Storage_Inj_DE_Connected"]).round(2)
    df["Storage_With"] = (df["Storage_With_NL_GTS"] + df["Storage_With_DE_Connected"]).round(2)
    df["Storage_Net"] = (df["Storage_With"] - df["Storage_Inj"]).round(2)
    df["Supply_Total"] = df[list(SUPPLY_COLUMNS)].sum(axis=1).round(2)
    df["Demand_Total"] = df[list(DEMAND_COLUMNS)].sum(axis=1).round(2)
    df["UIG"] = (df["Supply_Total"] + df["Storage_Net"] - df["Demand_Total"]).round(2)
    df["Storage_Fullness_Pct"] = np.round(np.linspace(45.0, 75.0, periods), 2)
    df["GasToPower_source"] = "metered"
    df["Industrial_source"] = "metered"
    df["Storage_source"] = "GTS"
    df["Cleaning_Flag"] = None
    return df


@pytest.fixture
def synthetic_balance_df() -> pd.DataFrame:
    return make_synthetic_balance_df()


@pytest.fixture
def synthetic_curve_df() -> pd.DataFrame:
    """Build a valid synthetic Silver `ttf_curve_clean` DataFrame."""
    dates = pd.bdate_range("2026-09-25", periods=10)
    base = np.linspace(35.0, 38.0, len(dates))
    df = pd.DataFrame({"trade_date": dates})
    for m in range(1, 25):
        df[f"M{m}"] = np.round(base + 0.1 * m, 3)
    df["Q1"] = np.round(df[["M1", "M2", "M3"]].mean(axis=1), 3)
    df["WIN1"] = np.round(base + 2.0, 3)
    df["SUM1"] = np.round(base + 1.0, 3)
    df["Y1"] = np.round(base + 1.5, 3)
    df["Y2"] = np.round(base + 1.2, 3)
    df["is_frozen_holiday"] = False
    df["is_bad_quarter_end"] = False
    return df
