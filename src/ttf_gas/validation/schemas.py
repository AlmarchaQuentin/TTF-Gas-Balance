"""Pandera validation gates, mass-balance checks, and unmapped ENTSO-G point detection.

All gates are designed to fail hard on data integrity violations (mass-balance drift,
negative gross flows, NaN leakage, missing gas days, dead columns, unmapped physical
points, or malformed cleaning logs) while allowing offline sample-mode validation.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pandera.pandas as pa
import yaml

# ---------------------------------------------------------------------------
# Column groups & constants
# ---------------------------------------------------------------------------

MASS_BALANCE_TOLERANCE_GWH: float = 0.05

SUPPLY_COLUMNS: tuple[str, ...] = (
    "Prod_Offshore",
    "Prod_Onshore",
    "LNG_Sendout",
    "Import_NO",
    "Import_DE",
    "Import_BE",
    "Import_UK",
)

DEMAND_COLUMNS: tuple[str, ...] = (
    "LDZ_Demand",
    "Industrial",
    "GasToPower",
    "Export_DE",
    "Export_BE",
    "Export_UK",
)

STORAGE_COLUMNS: tuple[str, ...] = (
    "Storage_Inj_NL_GTS",
    "Storage_With_NL_GTS",
    "Storage_Inj_DE_Connected",
    "Storage_With_DE_Connected",
    "Storage_Inj",
    "Storage_With",
)

NON_NEGATIVE_FLOW_COLUMNS: tuple[str, ...] = (
    *SUPPLY_COLUMNS,
    *DEMAND_COLUMNS,
    *STORAGE_COLUMNS,
)

DEAD_BALANCE_COLUMNS: tuple[str, ...] = ("Shrinkage", "Linepack_Change")

PROVENANCE_ALLOWED: dict[str, set[str]] = {
    "GasToPower_source": {"metered", "estimated"},
    "Industrial_source": {"metered", "derived"},
    "Storage_source": {"GTS", "AGSI"},
}

CURVE_KNOWN_PRICE_COLUMNS: tuple[str, ...] = (
    "DA",
    "WKND",
    "BOW",
    "WKAH",
    "BOM",
    *(f"M{i}" for i in range(1, 25)),
    *(f"Q{i}" for i in range(1, 9)),
    "WIN1",
    "SUM1",
    "WIN2",
    "SUM2",
    "Y1",
    "Y2",
)

DEFAULT_EXCLUDED_PREFIXES: tuple[str, ...] = ("VIP", "Zone ")
DEFAULT_EXCLUDED_SUBSTRINGS: tuple[str, ...] = ("Julianadorp",)

# Mirrors pipeline/extraction/common.py POINT_GROUPS (priority order preserved)
DEFAULT_POINT_GROUPS: dict[str, list[str]] = {
    "Storage_DE": ["Epe (DE)", "Etzel (DE)", "Jemgum (DE)", "ttermoor", "Kalle (DE)"],
    "NO": ["Emden (EPT1)", "Emden (NPT)"],
    "DE": [
        "Bocholtz",
        "Bunde (DE) / Oude Statenzijl",
        "Dinxperlo",
        "Haanrade",
        "Tegelen",
        "Vlieghuis",
        "Winterswijk",
        "Zevenaar",
    ],
    "BE": ["'s Gravenvoeren", "Hilvarenbeek", "Poppel (BE)", "Zandvliet", "Zelzate"],
    "UK": ["Bacton (BBL)"],
    "Production": ["Production (NL)"],
    "Production_Green": ["Production Green Gas"],
    "LNG": ["Gate Terminal", "Eems Energy Terminal"],
    "Storage_NL": ["Alkmaar", "Bergermeer", "Grijpskerk", "Norg", "Zuidwending"],
    "LDC": ["Local Distribution Companies"],
    "Industrial": ["Industrial Consumers H-gas", "Industrial Consumers L-gas"],
    "Power": ["Industrial Consumers Power"],
    "Industrial_Total": [
        "Industrial Consumers (NL)",
        "Private Distribution Companies",
        "Power Distribution Companies",
    ],
}

_CONFIG_META_KEYS: frozenset[str] = frozenset(
    {
        "point_groups",
        "POINT_GROUPS",
        "excluded_prefixes",
        "excluded_substrings",
        "excluded",
        "operators",
        "ENTSOG_OPERATORS",
        "archive_operators",
        "ENTSOG_ARCHIVE_OPERATORS",
        "structural_breaks",
        "g2p_calibration",
        "monthly_g2p_calibration",
    }
)


# ---------------------------------------------------------------------------
# ValidationReport
# ---------------------------------------------------------------------------


@dataclass
class ValidationReport:
    """Structured result emitted by all TTF Gas Desk validation gates."""

    passed: bool = True
    checks: list[dict[str, Any]] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)
    max_balance_residual_gwh: float = 0.0
    row_count: int = 0
    last_date: str | None = None

    def add_check(self, name: str, passed: bool, details: str = "") -> None:
        self.checks.append({"name": name, "passed": bool(passed), "details": details})
        if not passed:
            self.passed = False
            self.errors.append(f"[{name}] {details}" if details else f"[{name}] failed")

    def add_warning(self, message: str) -> None:
        self.warnings.append(message)

    def merge(self, other: ValidationReport, *, prefix: str | None = None) -> None:
        """Merge another ValidationReport into this one."""
        for chk in other.checks:
            name = f"{prefix}.{chk['name']}" if prefix else chk["name"]
            self.checks.append({"name": name, "passed": chk["passed"], "details": chk["details"]})
        self.warnings.extend(
            f"[{prefix}] {w}" if prefix else w for w in other.warnings
        )
        self.errors.extend(
            f"[{prefix}] {e}" if prefix else e for e in other.errors
        )
        if not other.passed:
            self.passed = False
        self.max_balance_residual_gwh = max(
            self.max_balance_residual_gwh,
            other.max_balance_residual_gwh,
        )
        if self.row_count == 0 and other.row_count > 0:
            self.row_count = other.row_count
        if self.last_date is None and other.last_date is not None:
            self.last_date = other.last_date

    def to_dict(self) -> dict[str, Any]:
        return {
            "passed": self.passed,
            "checks": list(self.checks),
            "warnings": list(self.warnings),
            "errors": list(self.errors),
            "max_balance_residual_gwh": float(self.max_balance_residual_gwh),
            "row_count": int(self.row_count),
            "last_date": self.last_date,
        }


# ---------------------------------------------------------------------------
# Helper checks for Pandera
# ---------------------------------------------------------------------------


def _is_finite_series(s: pd.Series) -> pd.Series:
    return pd.Series(np.isfinite(pd.to_numeric(s, errors="coerce")), index=s.index)


def _no_dead_columns(df: pd.DataFrame) -> bool:
    return not any(col in df.columns for col in DEAD_BALANCE_COLUMNS)


def _check_supply_total(df: pd.DataFrame) -> bool:
    expected = df[list(SUPPLY_COLUMNS)].sum(axis=1)
    return bool(((df["Supply_Total"] - expected).abs() <= MASS_BALANCE_TOLERANCE_GWH).all())


def _check_demand_total(df: pd.DataFrame) -> bool:
    expected = df[list(DEMAND_COLUMNS)].sum(axis=1)
    return bool(((df["Demand_Total"] - expected).abs() <= MASS_BALANCE_TOLERANCE_GWH).all())


def _check_storage_inj_split(df: pd.DataFrame) -> bool:
    expected = df["Storage_Inj_NL_GTS"] + df["Storage_Inj_DE_Connected"]
    return bool(((df["Storage_Inj"] - expected).abs() <= MASS_BALANCE_TOLERANCE_GWH).all())


def _check_storage_with_split(df: pd.DataFrame) -> bool:
    expected = df["Storage_With_NL_GTS"] + df["Storage_With_DE_Connected"]
    return bool(((df["Storage_With"] - expected).abs() <= MASS_BALANCE_TOLERANCE_GWH).all())


def _check_storage_net(df: pd.DataFrame) -> bool:
    expected = df["Storage_With"] - df["Storage_Inj"]
    return bool(((df["Storage_Net"] - expected).abs() <= MASS_BALANCE_TOLERANCE_GWH).all())


def _check_mass_balance(df: pd.DataFrame) -> bool:
    residual = (df["Supply_Total"] + df["Storage_Net"]) - (df["Demand_Total"] + df["UIG"])
    return bool((residual.abs() <= MASS_BALANCE_TOLERANCE_GWH).all())


# ---------------------------------------------------------------------------
# Pandera Schemas
# ---------------------------------------------------------------------------


def _non_negative_float_col() -> pa.Column:
    return pa.Column(
        float,
        nullable=False,
        coerce=True,
        checks=[
            pa.Check.greater_than_or_equal_to(0.0, name="non_negative"),
            pa.Check(_is_finite_series, name="finite", error="contains NaN or infinite values"),
        ],
    )


def _finite_float_col() -> pa.Column:
    return pa.Column(
        float,
        nullable=False,
        coerce=True,
        checks=[
            pa.Check(_is_finite_series, name="finite", error="contains NaN or infinite values"),
        ],
    )


BALANCE_SCHEMA = pa.DataFrameSchema(
    columns={
        "Date": pa.Column(
            "datetime64[ns]",
            nullable=False,
            coerce=True,
            unique=True,
        ),
        **{col: _non_negative_float_col() for col in NON_NEGATIVE_FLOW_COLUMNS},
        "Supply_Total": _non_negative_float_col(),
        "Demand_Total": _non_negative_float_col(),
        "Storage_Net": _finite_float_col(),
        "Storage_Fullness_Pct": pa.Column(
            float,
            nullable=False,
            coerce=True,
            checks=[
                pa.Check.in_range(0.0, 105.0, include_min=True, include_max=True),
                pa.Check(_is_finite_series, name="finite"),
            ],
        ),
        "UIG": _finite_float_col(),
        "GasToPower_source": pa.Column(
            str,
            nullable=False,
            checks=pa.Check.isin(sorted(PROVENANCE_ALLOWED["GasToPower_source"])),
        ),
        "Industrial_source": pa.Column(
            str,
            nullable=False,
            checks=pa.Check.isin(sorted(PROVENANCE_ALLOWED["Industrial_source"])),
        ),
        "Storage_source": pa.Column(
            str,
            nullable=False,
            checks=pa.Check.isin(sorted(PROVENANCE_ALLOWED["Storage_source"])),
        ),
    },
    checks=[
        pa.Check(
            _no_dead_columns,
            name="no_dead_columns",
            ignore_na=False,
            error=f"no_dead_columns: Dead columns present: {DEAD_BALANCE_COLUMNS}",
        ),
        pa.Check(
            _check_supply_total,
            name="supply_total_identity",
            ignore_na=False,
            error="supply_total_identity: Supply_Total != sum(7 supply columns) within 0.05 GWh/d",
        ),
        pa.Check(
            _check_demand_total,
            name="demand_total_identity",
            ignore_na=False,
            error="demand_total_identity: Demand_Total != sum(6 demand columns) within 0.05 GWh/d",
        ),
        pa.Check(
            _check_storage_inj_split,
            name="storage_inj_nl_de_split",
            ignore_na=False,
            error=(
                "storage_inj_nl_de_split: Storage_Inj != Storage_Inj_NL_GTS + "
                "Storage_Inj_DE_Connected within 0.05 GWh/d"
            ),
        ),
        pa.Check(
            _check_storage_with_split,
            name="storage_with_nl_de_split",
            ignore_na=False,
            error=(
                "storage_with_nl_de_split: Storage_With != Storage_With_NL_GTS + "
                "Storage_With_DE_Connected within 0.05 GWh/d"
            ),
        ),
        pa.Check(
            _check_storage_net,
            name="storage_net_identity",
            ignore_na=False,
            error="storage_net_identity: Storage_Net != Storage_With - Storage_Inj within 0.05",
        ),
        pa.Check(
            _check_mass_balance,
            name="mass_balance_identity",
            ignore_na=False,
            error=(
                "mass_balance_identity: |(Supply_Total + Storage_Net) - "
                "(Demand_Total + UIG)| > 0.05 GWh/d"
            ),
        ),
    ],
    strict=False,
    coerce=False,
)


def _curve_dates_sorted(df: pd.DataFrame) -> bool:
    if df.empty:
        return True
    dates = pd.to_datetime(df["trade_date"])
    return bool(dates.is_monotonic_increasing and dates.is_unique)


CURVE_SCHEMA = pa.DataFrameSchema(
    columns={
        "trade_date": pa.Column(
            "datetime64[ns]",
            nullable=False,
            coerce=True,
            unique=True,
        ),
        "is_frozen_holiday": pa.Column(bool, nullable=False, coerce=True),
        "is_bad_quarter_end": pa.Column(bool, nullable=False, coerce=True),
    },
    checks=[
        pa.Check(
            _curve_dates_sorted,
            name="trade_date_sorted_unique",
            ignore_na=False,
            error="trade_date_sorted_unique: trade_date must be unique and sorted ascending",
        ),
    ],
    strict=False,
    coerce=False,
)


def _outlier_raw_value_non_null(df: pd.DataFrame) -> bool:
    if df.empty:
        return True
    reason_str = df["Reason"].astype(str).str.lower()
    is_outlier = reason_str.str.contains("outlier", na=False)
    if not is_outlier.any():
        return True
    raw_vals = pd.to_numeric(df.loc[is_outlier, "Raw_Value"], errors="coerce")
    return bool(raw_vals.notna().all() and np.isfinite(raw_vals).all())


CLEANING_LOG_SCHEMA = pa.DataFrameSchema(
    columns={
        "Date": pa.Column("datetime64[ns]", nullable=False, coerce=True),
        "Column_Name": pa.Column(str, nullable=False),
        "Reason": pa.Column(str, nullable=False),
        "Raw_Value": pa.Column(float, nullable=True, coerce=True),
    },
    checks=[
        pa.Check(
            _outlier_raw_value_non_null,
            name="outlier_raw_value_non_null",
            ignore_na=False,
            error=(
                "outlier_raw_value_non_null: Cleaning log contains NULL/non-finite "
                "Raw_Value on outlier row(s)"
            ),
        ),
    ],
    strict=False,
    coerce=False,
)


# ---------------------------------------------------------------------------
# Normalization helpers
# ---------------------------------------------------------------------------


def _prepare_date_column(df: pd.DataFrame, date_col: str) -> pd.DataFrame:
    """Return a shallow copy with `date_col` promoted from index if needed."""
    out = df.copy()
    if date_col not in out.columns and (
        out.index.name == date_col or isinstance(out.index, pd.DatetimeIndex)
    ):
        out = out.reset_index()
        if date_col not in out.columns and "index" in out.columns:
            out = out.rename(columns={"index": date_col})
    if date_col in out.columns:
        out[date_col] = pd.to_datetime(out[date_col])
    return out


def _format_pandera_errors(exc: pa.errors.SchemaErrors | pa.errors.SchemaError) -> list[str]:
    if isinstance(exc, pa.errors.SchemaErrors):
        cases = exc.failure_cases
        if cases is not None and not cases.empty:
            msgs: list[str] = []
            for _, row in cases.head(20).iterrows():
                col = row.get("column", "<dataframe>")
                chk = row.get("check", "schema")
                fc = row.get("failure_case", "")
                msgs.append(f"column={col} check={chk} case={fc}")
            if len(cases) > 20:
                msgs.append(f"... ({len(cases) - 20} additional failure cases truncated)")
            return msgs
    return [str(exc)]


# ---------------------------------------------------------------------------
# Public validation functions
# ---------------------------------------------------------------------------


def validate_balance_df(
    df: pd.DataFrame,
    *,
    check_freshness: bool = True,
    max_stale_hours: int = 48,
    require_start_date: str | None = "2016-01-01",
) -> ValidationReport:
    """Validate Silver `ttf_balance_daily` DataFrame against all hard-fail gates."""
    report = ValidationReport()
    work = _prepare_date_column(df, "Date")
    report.row_count = len(work)

    if work.empty:
        report.add_check("non_empty", False, "Balance DataFrame is empty")
        return report

    if "Date" in work.columns and work["Date"].notna().any():
        last_ts = pd.Timestamp(work["Date"].max())
        report.last_date = last_ts.strftime("%Y-%m-%d")

    # 1. Explicit dead-column check (surface clearly even if other columns fail)
    present_dead = [c for c in DEAD_BALANCE_COLUMNS if c in work.columns]
    if present_dead:
        report.add_check(
            "no_dead_columns",
            False,
            f"Dead columns must be removed: {present_dead}",
        )
    else:
        report.add_check("no_dead_columns", True, "No dead columns (Shrinkage, Linepack_Change)")

    # 2. Compute mass-balance residual early so report always carries it
    req_residual_cols = {"Supply_Total", "Storage_Net", "Demand_Total", "UIG"}
    if req_residual_cols.issubset(work.columns):
        residual = (
            pd.to_numeric(work["Supply_Total"], errors="coerce")
            + pd.to_numeric(work["Storage_Net"], errors="coerce")
            - pd.to_numeric(work["Demand_Total"], errors="coerce")
            - pd.to_numeric(work["UIG"], errors="coerce")
        )
        max_res = float(residual.abs().max()) if residual.notna().any() else float("inf")
        report.max_balance_residual_gwh = max_res
        if np.isfinite(max_res) and max_res <= MASS_BALANCE_TOLERANCE_GWH:
            report.add_check(
                "mass_balance_residual",
                True,
                f"max |residual| = {max_res:.6f} <= {MASS_BALANCE_TOLERANCE_GWH} GWh/d",
            )
        else:
            report.add_check(
                "mass_balance_residual",
                False,
                f"max |residual| = {max_res:.6f} > {MASS_BALANCE_TOLERANCE_GWH} GWh/d",
            )
    else:
        missing_rc = sorted(req_residual_cols - set(work.columns))
        report.max_balance_residual_gwh = float("inf")
        report.add_check("mass_balance_residual", False, f"Missing columns: {missing_rc}")

    # 3. Full Pandera BALANCE_SCHEMA check (lazy so all violations are reported)
    try:
        BALANCE_SCHEMA.validate(work, lazy=True)
        report.add_check("pandera_balance_schema", True, f"All {len(work)} rows passed schema")
    except (pa.errors.SchemaErrors, pa.errors.SchemaError) as exc:
        details = "; ".join(_format_pandera_errors(exc))
        report.add_check("pandera_balance_schema", False, details)

    # 4. Contiguous daily Date index check (zero gaps, zero duplicates, optional start date)
    if "Date" in work.columns:
        dates = pd.to_datetime(work["Date"])
        has_nulls = bool(dates.isna().any())
        dup_count = int(dates.duplicated().sum())
        if has_nulls or dup_count > 0:
            report.add_check(
                "contiguous_gas_days",
                False,
                f"Date column has {int(dates.isna().sum())} nulls and {dup_count} duplicates",
            )
        else:
            sorted_dates = dates.sort_values()
            min_dt = pd.Timestamp(sorted_dates.iloc[0]).normalize()
            max_dt = pd.Timestamp(sorted_dates.iloc[-1]).normalize()
            expected_start = (
                pd.Timestamp(require_start_date).normalize()
                if require_start_date is not None
                else min_dt
            )
            expected_index = pd.date_range(expected_start, max_dt, freq="D")
            actual_set = set(sorted_dates.dt.normalize())
            missing_days = sorted(set(expected_index) - actual_set)
            if missing_days:
                sample_missing = [d.strftime("%Y-%m-%d") for d in missing_days[:5]]
                report.add_check(
                    "contiguous_gas_days",
                    False,
                    f"{len(missing_days)} missing gas day(s) from {expected_start:%Y-%m-%d} "
                    f"to {max_dt:%Y-%m-%d}: {sample_missing}",
                )
            elif require_start_date is not None and min_dt > expected_start:
                report.add_check(
                    "contiguous_gas_days",
                    False,
                    f"Earliest Date {min_dt:%Y-%m-%d} is after required start "
                    f"{expected_start:%Y-%m-%d}",
                )
            else:
                report.add_check(
                    "contiguous_gas_days",
                    True,
                    f"Contiguous daily series {min_dt:%Y-%m-%d}..{max_dt:%Y-%m-%d} "
                    f"({len(work)} days, 0 gaps)",
                )

            # 5. Freshness check (warning / flag only, does not fail offline runs when disabled)
            if check_freshness:
                now_cet = pd.Timestamp.now(tz="Europe/Amsterdam")
                yesterday_cet = (now_cet - pd.Timedelta(days=1)).normalize().tz_localize(None)
                age_hours = (yesterday_cet - max_dt).total_seconds() / 3600.0
                if age_hours > max_stale_hours:
                    msg = (
                        f"Data stale: latest Date {max_dt:%Y-%m-%d} is {age_hours:.1f}h "
                        f"behind yesterday CET ({yesterday_cet:%Y-%m-%d}), "
                        f"exceeding max_stale_hours={max_stale_hours}"
                    )
                    report.add_warning(msg)
                    report.checks.append({"name": "freshness", "passed": False, "details": msg})
                else:
                    report.add_check(
                        "freshness",
                        True,
                        f"Latest Date {max_dt:%Y-%m-%d} within {max_stale_hours}h of yesterday CET",
                    )
            else:
                report.add_check("freshness", True, "Freshness check skipped (offline/sample mode)")

    return report


def validate_curve_df(df: pd.DataFrame) -> ValidationReport:
    """Validate Silver `ttf_curve_clean` DataFrame."""
    report = ValidationReport()
    work = _prepare_date_column(df, "trade_date")
    report.row_count = len(work)

    if work.empty:
        report.add_check("non_empty", False, "Curve DataFrame is empty")
        return report

    if "trade_date" in work.columns and work["trade_date"].notna().any():
        report.last_date = pd.Timestamp(work["trade_date"].max()).strftime("%Y-%m-%d")

    # 1. Core Pandera schema check (trade_date unique/sorted + boolean hygiene flags)
    try:
        CURVE_SCHEMA.validate(work, lazy=True)
        report.add_check("pandera_curve_schema", True, f"All {len(work)} curve rows passed schema")
    except (pa.errors.SchemaErrors, pa.errors.SchemaError) as exc:
        report.add_check("pandera_curve_schema", False, "; ".join(_format_pandera_errors(exc)))

    # 2. Strictly positive, finite prices wherever non-null
    price_cols = [c for c in work.columns if c in CURVE_KNOWN_PRICE_COLUMNS]
    if not price_cols:
        report.add_check("price_columns_present", False, "No recognized TTF curve price columns")
    else:
        bad_cols: list[str] = []
        for col in price_cols:
            vals = pd.to_numeric(work[col], errors="coerce")
            non_null = vals.dropna()
            if not non_null.empty and (
                (non_null <= 0).any() or not np.isfinite(non_null).all()
            ):
                bad_cols.append(col)
        if bad_cols:
            report.add_check(
                "strictly_positive_prices",
                False,
                f"Non-positive or non-finite prices found in columns: {bad_cols}",
            )
        else:
            report.add_check(
                "strictly_positive_prices",
                True,
                f"All non-null prices strictly positive across {len(price_cols)} tenor columns",
            )

        if "M1" in work.columns:
            m1_valid = pd.to_numeric(work["M1"], errors="coerce").notna().any()
            report.add_check(
                "m1_populated",
                bool(m1_valid),
                "M1 front-month column populated" if m1_valid else "M1 column is entirely null",
            )

    return report


def validate_cleaning_log_df(df: pd.DataFrame) -> ValidationReport:
    """Validate Silver `ttf_cleaning_log` DataFrame (supports 0 rows gracefully)."""
    report = ValidationReport(row_count=len(df))

    if df.empty:
        required_cols = {"Date", "Column_Name", "Reason", "Raw_Value"}
        missing = sorted(required_cols - set(df.columns))
        if missing:
            report.add_check(
                "cleaning_log_columns",
                False,
                f"Empty cleaning log missing required columns: {missing}",
            )
        else:
            report.add_check("cleaning_log_empty", True, "Empty cleaning log has valid schema")
        return report

    work = _prepare_date_column(df, "Date")
    if "Date" in work.columns and work["Date"].notna().any():
        report.last_date = pd.Timestamp(work["Date"].max()).strftime("%Y-%m-%d")

    try:
        CLEANING_LOG_SCHEMA.validate(work, lazy=True)
        report.add_check(
            "pandera_cleaning_log_schema",
            True,
            f"All {len(work)} cleaning log rows passed schema",
        )
    except (pa.errors.SchemaErrors, pa.errors.SchemaError) as exc:
        report.add_check(
            "pandera_cleaning_log_schema",
            False,
            "; ".join(_format_pandera_errors(exc)),
        )

    if "Clean_Value" in work.columns:
        clean_vals = pd.to_numeric(work["Clean_Value"], errors="coerce")
        if clean_vals.isna().any() or not np.isfinite(clean_vals).all():
            report.add_check(
                "clean_value_finite",
                False,
                "Clean_Value contains NULL or non-finite entries",
            )
        else:
            report.add_check("clean_value_finite", True, "All Clean_Value entries finite")

    return report


# ---------------------------------------------------------------------------
# Unmapped ENTSO-G Physical Point Detector
# ---------------------------------------------------------------------------


def _extract_point_rules(
    point_groups_cfg: dict[str, Any],
) -> tuple[dict[str, list[str]], tuple[str, ...], tuple[str, ...]]:
    """Parse either a full entsog_points.yaml dict or a flat POINT_GROUPS mapping."""
    if "point_groups" in point_groups_cfg and isinstance(point_groups_cfg["point_groups"], dict):
        groups = point_groups_cfg["point_groups"]
    elif "POINT_GROUPS" in point_groups_cfg and isinstance(point_groups_cfg["POINT_GROUPS"], dict):
        groups = point_groups_cfg["POINT_GROUPS"]
    else:
        groups = {
            k: v
            for k, v in point_groups_cfg.items()
            if k not in _CONFIG_META_KEYS and isinstance(v, (list, tuple))
        }

    excluded_prefixes = tuple(
        point_groups_cfg.get("excluded_prefixes", DEFAULT_EXCLUDED_PREFIXES)
    )
    excluded_substrings = tuple(
        point_groups_cfg.get("excluded_substrings", DEFAULT_EXCLUDED_SUBSTRINGS)
    )
    return groups, excluded_prefixes, excluded_substrings


def _is_excluded_point(
    name: str,
    excluded_prefixes: tuple[str, ...],
    excluded_substrings: tuple[str, ...],
) -> bool:
    return any(name.startswith(pref) for pref in excluded_prefixes) or any(
        sub in name for sub in excluded_substrings
    )


def _match_point_group(name: str, groups: dict[str, list[str]]) -> str | None:
    for group, patterns in groups.items():
        if any(name.startswith(p) or p in name for p in patterns):
            return group
    return None


def detect_unmapped_entsog_points(
    flows_df: pd.DataFrame,
    point_groups_cfg: dict[str, Any],
    *,
    min_gwh_threshold: float = 0.01,
    fail_on_unmapped: bool = True,
) -> list[dict[str, Any]]:
    """Detect non-excluded ENTSO-G physical points with non-zero flow mapping to None.

    Args:
        flows_df: DataFrame with at least `point` and `gwh` columns.
        point_groups_cfg: Full `entsog_points.yaml` dict or flat `POINT_GROUPS` dict.
        min_gwh_threshold: Minimum total or max absolute GWh to trigger an alert.
        fail_on_unmapped: When True, raise `ValueError` if any unmapped point is found.

    Returns:
        List of dicts describing each unmapped point (`point`, `total_gwh`, `max_gwh`, `rows`).
    """
    if flows_df.empty:
        return []

    required = {"point", "gwh"}
    missing = required - set(flows_df.columns)
    if missing:
        raise ValueError(f"flows_df missing required column(s): {sorted(missing)}")

    groups, excluded_prefixes, excluded_substrings = _extract_point_rules(point_groups_cfg)

    work = flows_df[["point", "gwh"]].copy()
    work["point"] = work["point"].astype(str)
    work["gwh_abs"] = pd.to_numeric(work["gwh"], errors="coerce").fillna(0.0).abs()

    agg = (
        work.groupby("point", sort=True)["gwh_abs"]
        .agg(total_gwh="sum", max_gwh="max", rows="count")
        .reset_index()
    )

    unmapped: list[dict[str, Any]] = []
    for row in agg.itertuples(index=False):
        name = str(row.point)
        if _is_excluded_point(name, excluded_prefixes, excluded_substrings):
            continue
        if _match_point_group(name, groups) is not None:
            continue
        if float(row.total_gwh) > min_gwh_threshold or float(row.max_gwh) > min_gwh_threshold:
            unmapped.append(
                {
                    "point": name,
                    "total_gwh": round(float(row.total_gwh), 4),
                    "max_gwh": round(float(row.max_gwh), 4),
                    "rows": int(row.rows),
                }
            )

    if unmapped and fail_on_unmapped:
        summary = ", ".join(
            f"{u['point']} (max={u['max_gwh']:.2f} GWh/d, total={u['total_gwh']:.2f} GWh)"
            for u in unmapped
        )
        raise ValueError(f"Unmapped ENTSO-G physical point(s) detected: {summary}")

    return unmapped


# ---------------------------------------------------------------------------
# End-to-end directory validator
# ---------------------------------------------------------------------------


def _load_point_groups_config(data_dir: Path) -> dict[str, Any]:
    candidates = [
        data_dir.parent / "configs" / "entsog_points.yaml",
        data_dir.parent.parent / "configs" / "entsog_points.yaml",
        Path(__file__).resolve().parents[3] / "configs" / "entsog_points.yaml",
    ]
    for path in candidates:
        if path.exists():
            loaded = yaml.safe_load(path.read_text(encoding="utf-8"))
            if isinstance(loaded, dict):
                return loaded
    return {
        "point_groups": DEFAULT_POINT_GROUPS,
        "excluded_prefixes": list(DEFAULT_EXCLUDED_PREFIXES),
        "excluded_substrings": list(DEFAULT_EXCLUDED_SUBSTRINGS),
    }


def validate_all(
    data_dir: Path | str,
    *,
    check_freshness: bool = True,
    sample_mode: bool = False,
) -> ValidationReport:
    """Validate all available Parquet datasets under `data_dir`.

    In standard mode (`sample_mode=False`), expects medallion layout:
      - `data_dir / "silver" / "ttf_balance_daily.parquet"` (required)
      - `data_dir / "silver" / "ttf_curve_clean.parquet"` (optional)
      - `data_dir / "silver" / "ttf_cleaning_log.parquet"` (optional)
      - `data_dir / "bronze" / "entsog_physical_flows.parquet"` (optional)

    In sample mode (`sample_mode=True`), loads Parquet files directly from `data_dir`
    (falling back to `data_dir / "silver"`), relaxes `require_start_date` to `None`,
    and disables staleness checks.
    """
    base = Path(data_dir)
    combined = ValidationReport()

    if sample_mode:
        silver_dir = base if (base / "ttf_balance_daily.parquet").exists() else base / "silver"
        bronze_dir = base / "bronze" if (base / "bronze").exists() else base
        effective_freshness = False
        require_start: str | None = None
    else:
        silver_dir = base / "silver"
        bronze_dir = base / "bronze"
        effective_freshness = check_freshness
        require_start = "2016-01-01"

    balance_path = silver_dir / "ttf_balance_daily.parquet"
    if not balance_path.exists():
        combined.add_check(
            "balance_file_exists",
            False,
            f"Missing required balance Parquet: {balance_path}",
        )
        return combined

    balance_df = pd.read_parquet(balance_path)
    bal_report = validate_balance_df(
        balance_df,
        check_freshness=effective_freshness,
        require_start_date=require_start,
    )
    combined.merge(bal_report, prefix="balance")

    curve_path = silver_dir / "ttf_curve_clean.parquet"
    if curve_path.exists():
        curve_df = pd.read_parquet(curve_path)
        curve_report = validate_curve_df(curve_df)
        combined.merge(curve_report, prefix="curve")

    cleaning_log_path = silver_dir / "ttf_cleaning_log.parquet"
    if cleaning_log_path.exists():
        cleaning_df = pd.read_parquet(cleaning_log_path)
        clean_report = validate_cleaning_log_df(cleaning_df)
        combined.merge(clean_report, prefix="cleaning_log")

    flows_path = bronze_dir / "entsog_physical_flows.parquet"
    if flows_path.exists():
        flows_df = pd.read_parquet(flows_path)
        point_cfg = _load_point_groups_config(base)
        unmapped = detect_unmapped_entsog_points(
            flows_df,
            point_cfg,
            fail_on_unmapped=False,
        )
        if unmapped:
            names = [u["point"] for u in unmapped]
            combined.add_check(
                "entsog_unmapped_points",
                False,
                f"Detected {len(unmapped)} unmapped ENTSO-G physical point(s): {names}",
            )
        else:
            combined.add_check(
                "entsog_unmapped_points",
                True,
                f"All physical points in {flows_path.name} mapped cleanly",
            )

    return combined
