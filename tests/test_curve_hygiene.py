"""TTF forward curve hygiene and fixed-delivery spread continuity tests (Fix #4)."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from ttf_gas.transform.curve import clean_ttf_curve
from ttf_gas.validation.schemas import validate_curve_df


def test_frozen_holiday_rows_detected(real_curve_csv: Path) -> None:
    """Detect ~20-22 frozen holiday rows where M1..M24 identically repeat t-1."""
    raw = pd.read_csv(real_curve_csv, parse_dates=["trade_date"])
    clean_df, _ = clean_ttf_curve(raw)

    assert "is_frozen_holiday" in clean_df.columns
    frozen = clean_df[clean_df["is_frozen_holiday"]]
    # Real CSV has ~20-22 exact frozen holiday rows (Boxing Day / Easter Monday / UK Bank Holidays)
    assert 18 <= len(frozen) <= 30, f"Unexpected frozen holiday row count: {len(frozen)}"

    frozen_dates = set(pd.to_datetime(frozen["trade_date"]).dt.strftime("%Y-%m-%d"))
    for known_holiday in ["2024-12-26", "2025-04-21", "2025-12-26", "2026-04-06"]:
        assert known_holiday in frozen_dates, f"Missed known frozen holiday {known_holiday}"


def test_bad_bcfv_quarter_end_prints_flagged_and_repaired(real_curve_csv: Path) -> None:
    """Flag the 3 bad BCFV quarter-end prints (2026-03-31, 2026-06-30, 2026-09-30)."""
    raw = pd.read_csv(real_curve_csv, parse_dates=["trade_date"])
    clean_df, _ = clean_ttf_curve(raw)

    assert "is_bad_quarter_end" in clean_df.columns
    bad_qe = clean_df[clean_df["is_bad_quarter_end"]]
    bad_dates = set(pd.to_datetime(bad_qe["trade_date"]).dt.strftime("%Y-%m-%d"))

    for expected_bad in ["2026-03-31", "2026-06-30", "2026-09-30"]:
        assert expected_bad in bad_dates, f"Missed bad BCFV quarter-end print {expected_bad}"

        # Repaired Q1 should sit close to the M1..M3 strip average (not 3-7 EUR below!)
        row = clean_df[pd.to_datetime(clean_df["trade_date"]) == pd.Timestamp(expected_bad)].iloc[0]
        if pd.notna(row["Q1"]):
            m_strip = float(row[["M1", "M2", "M3"]].mean())
            assert abs(float(row["Q1"]) - m_strip) < 1.0, (
                f"Q1 on {expected_bad} still diverges from M1..M3 strip: "
                f"Q1={row['Q1']}, M1..M3={m_strip:.3f}"
            )


def test_fixed_delivery_spread_continuity_across_oct1_and_apr1_rolls(
    real_curve_csv: Path,
) -> None:
    """Fixed-delivery `Win27_Sum27` must stay smooth across Oct-1 & Apr-1 rolls,
    eliminating the ~20-27 EUR/MWh jump seen in naive `WIN1 - SUM1`.
    """
    raw = pd.read_csv(real_curve_csv, parse_dates=["trade_date"])
    clean_df, spreads_df = clean_ttf_curve(raw)

    # Validate Silver clean curve passes Pandera schema gate
    assert validate_curve_df(clean_df).passed is True

    spreads_df = spreads_df.copy()
    spreads_df["trade_date"] = pd.to_datetime(spreads_df["trade_date"])
    spreads_df = spreads_df.set_index("trade_date").sort_index()

    for col in ["M1_M2", "Q1_Q2", "Y1_Y2", "Win27_Sum27", "Win_Sum_Fixed"]:
        assert col in spreads_df.columns, f"Missing expected spread column: {col}"

    # Verify naive WIN1-SUM1 jumps sharply on 2026-10-01 while Win27_Sum27 is smooth
    raw_idx = raw.set_index("trade_date").sort_index()
    naive_oct_jump = abs(
        (raw_idx.loc["2026-10-01", "WIN1"] - raw_idx.loc["2026-10-01", "SUM1"])
        - (raw_idx.loc["2026-09-30", "WIN1"] - raw_idx.loc["2026-09-30", "SUM1"])
    )
    assert naive_oct_jump > 15.0, f"Expected large naive Oct-1 roll jump, got {naive_oct_jump:.2f}"

    fixed_oct_move = abs(
        float(spreads_df.loc["2026-10-01", "Win27_Sum27"])
        - float(spreads_df.loc["2026-09-30", "Win27_Sum27"])
    )
    assert fixed_oct_move < 2.0, (
        f"Win27_Sum27 suffered roll jump across 2026-10-01: {fixed_oct_move:.2f} EUR/MWh"
    )

    # Verify Apr-1 2026 roll continuity as well
    naive_apr_jump = abs(
        (raw_idx.loc["2026-04-01", "WIN1"] - raw_idx.loc["2026-04-01", "SUM1"])
        - (raw_idx.loc["2026-03-31", "WIN1"] - raw_idx.loc["2026-03-31", "SUM1"])
    )
    assert naive_apr_jump > 8.0

    fixed_apr_move = abs(
        float(spreads_df.loc["2026-04-01", "Win27_Sum27"])
        - float(spreads_df.loc["2026-03-31", "Win27_Sum27"])
    )
    assert fixed_apr_move < 2.0, (
        f"Win27_Sum27 suffered roll jump across 2026-04-01: {fixed_apr_move:.2f} EUR/MWh"
    )
