"""Unit tests for Pandera validation gates in `ttf_gas.validation.schemas`."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from ttf_gas.validation.schemas import (
    ValidationReport,
    validate_all,
    validate_balance_df,
    validate_cleaning_log_df,
    validate_curve_df,
)


def test_valid_synthetic_balance_passes(synthetic_balance_df: pd.DataFrame) -> None:
    report = validate_balance_df(
        synthetic_balance_df,
        check_freshness=False,
        require_start_date="2025-01-01",
    )
    assert isinstance(report, ValidationReport)
    assert report.passed is True
    assert report.errors == []
    assert report.row_count == len(synthetic_balance_df)
    assert report.last_date == "2025-01-30"
    assert report.max_balance_residual_gwh <= 0.05

    payload = report.to_dict()
    assert payload["passed"] is True
    assert payload["row_count"] == 30
    assert payload["last_date"] == "2025-01-30"
    assert isinstance(payload["checks"], list) and len(payload["checks"]) >= 4


def test_mass_balance_perturbation_fails(synthetic_balance_df: pd.DataFrame) -> None:
    df = synthetic_balance_df.copy()
    df.loc[5, "UIG"] = df.loc[5, "UIG"] + 0.12  # violates 0.05 GWh/d tolerance
    report = validate_balance_df(df, check_freshness=False, require_start_date=None)
    assert report.passed is False
    assert report.max_balance_residual_gwh > 0.05
    assert any("mass_balance" in err for err in report.errors)


def test_storage_nl_de_split_mismatch_fails(synthetic_balance_df: pd.DataFrame) -> None:
    df = synthetic_balance_df.copy()
    df.loc[0, "Storage_Inj_DE_Connected"] = df.loc[0, "Storage_Inj_DE_Connected"] + 5.0
    report = validate_balance_df(df, check_freshness=False, require_start_date=None)
    assert report.passed is False
    assert any("storage_inj_nl_de_split" in err for err in report.errors)


def test_supply_and_demand_total_mismatch_fails(synthetic_balance_df: pd.DataFrame) -> None:
    df = synthetic_balance_df.copy()
    df.loc[2, "Supply_Total"] = df.loc[2, "Supply_Total"] + 1.0
    df.loc[2, "UIG"] = df.loc[2, "UIG"] + 1.0  # keep top-level identity valid, break subtotal
    report = validate_balance_df(df, check_freshness=False, require_start_date=None)
    assert report.passed is False
    assert any("supply_total_identity" in err for err in report.errors)


@pytest.mark.parametrize("col", ["Industrial", "LNG_Sendout", "Storage_Inj_DE_Connected"])
def test_negative_gross_flow_fails(synthetic_balance_df: pd.DataFrame, col: str) -> None:
    df = synthetic_balance_df.copy()
    df.loc[3, col] = -2.5
    report = validate_balance_df(df, check_freshness=False, require_start_date=None)
    assert report.passed is False
    assert len(report.errors) > 0


@pytest.mark.parametrize("bad_pct", [110.0, -0.5])
def test_storage_fullness_out_of_bounds_fails(
    synthetic_balance_df: pd.DataFrame,
    bad_pct: float,
) -> None:
    df = synthetic_balance_df.copy()
    df.loc[4, "Storage_Fullness_Pct"] = bad_pct
    report = validate_balance_df(df, check_freshness=False, require_start_date=None)
    assert report.passed is False


def test_invalid_provenance_enum_fails(synthetic_balance_df: pd.DataFrame) -> None:
    df = synthetic_balance_df.copy()
    df.loc[0, "GasToPower_source"] = "interpolated"
    df.loc[1, "Storage_source"] = "UNKNOWN"
    report = validate_balance_df(df, check_freshness=False, require_start_date=None)
    assert report.passed is False


def test_missing_date_gap_fails(synthetic_balance_df: pd.DataFrame) -> None:
    df = synthetic_balance_df.drop(index=10).reset_index(drop=True)
    report = validate_balance_df(df, check_freshness=False, require_start_date="2025-01-01")
    assert report.passed is False
    assert any("contiguous_gas_days" in err for err in report.errors)


def test_require_start_date_violation_fails(synthetic_balance_df: pd.DataFrame) -> None:
    report = validate_balance_df(
        synthetic_balance_df,
        check_freshness=False,
        require_start_date="2016-01-01",
    )
    assert report.passed is False
    assert any("contiguous_gas_days" in err for err in report.errors)


@pytest.mark.parametrize("row_idx", [0, -1])
def test_boundary_nan_fails(synthetic_balance_df: pd.DataFrame, row_idx: int) -> None:
    df = synthetic_balance_df.copy()
    target = df.index[row_idx]
    df.loc[target, "Import_UK"] = np.nan
    report = validate_balance_df(df, check_freshness=False, require_start_date=None)
    assert report.passed is False


@pytest.mark.parametrize("dead_col", ["Shrinkage", "Linepack_Change"])
def test_dead_columns_present_fails(
    synthetic_balance_df: pd.DataFrame,
    dead_col: str,
) -> None:
    df = synthetic_balance_df.copy()
    df[dead_col] = 0.0
    report = validate_balance_df(df, check_freshness=False, require_start_date=None)
    assert report.passed is False
    assert any("no_dead_columns" in err for err in report.errors)


def test_freshness_check_warns_when_stale(synthetic_balance_df: pd.DataFrame) -> None:
    # 2025-01-30 is older than 48h relative to current wall clock
    report = validate_balance_df(
        synthetic_balance_df,
        check_freshness=True,
        max_stale_hours=48,
        require_start_date=None,
    )
    assert report.passed is True  # staleness is surfaced as a warning, not a schema crash
    assert len(report.warnings) == 1
    assert "stale" in report.warnings[0].lower()


def test_curve_validation_passes_and_rejects_bad_inputs(
    synthetic_curve_df: pd.DataFrame,
) -> None:
    ok = validate_curve_df(synthetic_curve_df)
    assert ok.passed is True

    # Non-positive price fails
    bad_price = synthetic_curve_df.copy()
    bad_price.loc[2, "M3"] = 0.0
    assert validate_curve_df(bad_price).passed is False

    # Unsorted trade_date fails
    unsorted = synthetic_curve_df.iloc[::-1].reset_index(drop=True)
    assert validate_curve_df(unsorted).passed is False

    # Missing required boolean flag fails
    missing_flag = synthetic_curve_df.drop(columns=["is_bad_quarter_end"])
    assert validate_curve_df(missing_flag).passed is False


def test_cleaning_log_null_raw_value_on_outlier_fails() -> None:
    bad_log = pd.DataFrame(
        [
            {
                "Date": pd.Timestamp("2016-04-13"),
                "Column_Name": "Industrial",
                "Reason": "outlier (negative)",
                "Raw_Value": None,
                "Clean_Value": 145.2,
            }
        ]
    )
    report = validate_cleaning_log_df(bad_log)
    assert report.passed is False
    assert any("outlier_raw_value_non_null" in err for err in report.errors)


def test_cleaning_log_valid_and_empty_pass() -> None:
    # Empty log with proper schema passes (0 cleaned rows handled gracefully)
    empty_log = pd.DataFrame(columns=["Date", "Column_Name", "Reason", "Raw_Value", "Clean_Value"])
    assert validate_cleaning_log_df(empty_log).passed is True

    # Valid outlier + missing rows pass
    valid_log = pd.DataFrame(
        [
            {
                "Date": pd.Timestamp("2016-04-13"),
                "Column_Name": "Industrial",
                "Reason": "outlier (negative)",
                "Raw_Value": -12.4,
                "Clean_Value": 145.2,
            },
            {
                "Date": pd.Timestamp("2019-11-26"),
                "Column_Name": "Import_UK",
                "Reason": "missing",
                "Raw_Value": np.nan,
                "Clean_Value": 0.0,
            },
        ]
    )
    assert validate_cleaning_log_df(valid_log).passed is True


def test_validate_all_sample_mode_and_unmapped_point_gate(
    tmp_path: Path,
    synthetic_balance_df: pd.DataFrame,
    synthetic_curve_df: pd.DataFrame,
) -> None:
    synthetic_balance_df.to_parquet(tmp_path / "ttf_balance_daily.parquet", index=False)
    synthetic_curve_df.to_parquet(tmp_path / "ttf_curve_clean.parquet", index=False)

    # Clean sample run passes
    report = validate_all(tmp_path, sample_mode=True)
    assert report.passed is True
    assert report.row_count == len(synthetic_balance_df)

    # Adding bronze flows with an unmapped physical point fails validate_all
    flows_df = pd.DataFrame(
        [
            {
                "gas_day": "2025-01-01",
                "operator": "GTS",
                "point": "New LNG Terminal Rotterdam",
                "direction": "entry",
                "gwh": 50.0,
            }
        ]
    )
    flows_df.to_parquet(tmp_path / "entsog_physical_flows.parquet", index=False)

    failed_report = validate_all(tmp_path, sample_mode=True)
    assert failed_report.passed is False
    assert any("New LNG Terminal Rotterdam" in err for err in failed_report.errors)
