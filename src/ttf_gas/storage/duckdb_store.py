"""Transactional DuckDB analytical warehouse loader (``data/gold/ttf_desk.duckdb``).

Fix #5:
- All table replacements, ``CREATE OR REPLACE VIEW`` DDL statements, and ``etl_load_log``
  inserts execute inside a single atomic DuckDB transaction.
- Gracefully handles 0-row ``ttf_cleaning_log`` tables without crashing on empty min/max dates.
"""

from __future__ import annotations

import contextlib
from datetime import UTC, datetime
from pathlib import Path

import duckdb
import pandas as pd

from ttf_gas.transform.cleaning import CLEANING_LOG_COLUMNS, empty_cleaning_log


def _date_bounds(df: pd.DataFrame, date_col: str) -> tuple[object, object]:
    """Return ``(first_date, last_date)`` as ``datetime.date`` or ``(None, None)`` if empty."""
    if df.empty or date_col not in df.columns:
        return None, None
    s = pd.to_datetime(df[date_col], errors="coerce").dropna()
    if s.empty:
        return None, None
    return s.min().date(), s.max().date()


def load_duckdb_warehouse(
    db_path: Path,
    *,
    balance_df: pd.DataFrame,
    cleaning_log_df: pd.DataFrame | None = None,
    curve_clean_df: pd.DataFrame | None = None,
    spreads_fixed_df: pd.DataFrame | None = None,
    source: str = "silver",
) -> dict[str, int]:
    """Atomically replace core tables and views in DuckDB and record ``etl_load_log``.

    Parameters
    ----------
    db_path:
        Path to the DuckDB file (e.g. ``data/gold/ttf_desk.duckdb``).
    balance_df:
        Silver daily physical balance DataFrame.
    cleaning_log_df:
        Silver cleaning log DataFrame (may be empty or ``None``).
    curve_clean_df:
        Optional cleaned TTF forward curve DataFrame.
    spreads_fixed_df:
        Optional fixed-delivery seasonal spreads DataFrame.
    source:
        Lineage label written to ``etl_load_log.source``.

    Returns
    -------
    dict[str, int]
        Mapping of loaded table name -> row count.
    """
    target = Path(db_path)
    target.parent.mkdir(parents=True, exist_ok=True)

    clean_log = cleaning_log_df.copy() if cleaning_log_df is not None else empty_cleaning_log()
    if clean_log.empty:
        clean_log = empty_cleaning_log()
    else:
        clean_log = clean_log[CLEANING_LOG_COLUMNS].copy()
        clean_log["Date"] = pd.to_datetime(clean_log["Date"])

    bal = balance_df.copy()
    if "Date" not in bal.columns:
        bal = bal.reset_index()
    bal["Date"] = pd.to_datetime(bal["Date"])

    loaded_at = datetime.now(UTC).replace(tzinfo=None)
    counts: dict[str, int] = {}
    log_rows: list[tuple[object, ...]] = []

    con = duckdb.connect(str(target))
    try:
        con.execute("BEGIN TRANSACTION")

        con.execute(
            """
            CREATE SEQUENCE IF NOT EXISTS seq_etl_load_log START 1;
            CREATE TABLE IF NOT EXISTS etl_load_log (
                id BIGINT DEFAULT nextval('seq_etl_load_log'),
                loaded_at_utc TIMESTAMP NOT NULL,
                table_name VARCHAR NOT NULL,
                row_count BIGINT NOT NULL,
                first_date DATE,
                last_date DATE,
                source VARCHAR NOT NULL
            );
            """
        )

        # 1. ttf_balance_daily + v_ttf_gas_balance_daily
        con.register("_bal_df", bal)
        con.execute("CREATE OR REPLACE TABLE ttf_balance_daily AS SELECT * FROM _bal_df")
        con.unregister("_bal_df")
        con.execute(
            """
            CREATE OR REPLACE VIEW v_ttf_gas_balance_daily AS
            SELECT *
            FROM ttf_balance_daily
            ORDER BY Date
            """
        )
        b_first, b_last = _date_bounds(bal, "Date")
        counts["ttf_balance_daily"] = len(bal)
        log_rows.append((loaded_at, "ttf_balance_daily", len(bal), b_first, b_last, source))

        # 2. ttf_cleaning_log (safe even with 0 rows)
        con.register("_clean_df", clean_log)
        con.execute("CREATE OR REPLACE TABLE ttf_cleaning_log AS SELECT * FROM _clean_df")
        con.unregister("_clean_df")
        c_first, c_last = _date_bounds(clean_log, "Date")
        counts["ttf_cleaning_log"] = len(clean_log)
        log_rows.append((loaded_at, "ttf_cleaning_log", len(clean_log), c_first, c_last, source))

        # 3. Optional ttf_curve_clean + v_ttf_curve_clean
        if curve_clean_df is not None:
            curve = curve_clean_df.copy()
            curve["trade_date"] = pd.to_datetime(curve["trade_date"])
            con.register("_curve_df", curve)
            con.execute("CREATE OR REPLACE TABLE ttf_curve_clean AS SELECT * FROM _curve_df")
            con.unregister("_curve_df")
            con.execute(
                """
                CREATE OR REPLACE VIEW v_ttf_curve_clean AS
                SELECT *
                FROM ttf_curve_clean
                ORDER BY trade_date
                """
            )
            cv_first, cv_last = _date_bounds(curve, "trade_date")
            counts["ttf_curve_clean"] = len(curve)
            log_rows.append((loaded_at, "ttf_curve_clean", len(curve), cv_first, cv_last, source))

        # 4. Optional ttf_spreads_fixed + v_ttf_spreads_fixed
        if spreads_fixed_df is not None:
            spreads = spreads_fixed_df.copy()
            spreads["trade_date"] = pd.to_datetime(spreads["trade_date"])
            con.register("_spreads_df", spreads)
            con.execute("CREATE OR REPLACE TABLE ttf_spreads_fixed AS SELECT * FROM _spreads_df")
            con.unregister("_spreads_df")
            con.execute(
                """
                CREATE OR REPLACE VIEW v_ttf_spreads_fixed AS
                SELECT *
                FROM ttf_spreads_fixed
                ORDER BY trade_date
                """
            )
            sp_first, sp_last = _date_bounds(spreads, "trade_date")
            counts["ttf_spreads_fixed"] = len(spreads)
            log_rows.append(
                (loaded_at, "ttf_spreads_fixed", len(spreads), sp_first, sp_last, source)
            )

        con.executemany(
            """
            INSERT INTO etl_load_log
                (loaded_at_utc, table_name, row_count, first_date, last_date, source)
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            log_rows,
        )

        con.execute("COMMIT")
    except Exception:
        with contextlib.suppress(Exception):
            con.execute("ROLLBACK")
        raise
    finally:
        con.close()

    return counts


def query_duckdb(db_path: Path, sql: str) -> pd.DataFrame:
    """Execute a read-only SQL query against the DuckDB warehouse and return a DataFrame."""
    con = duckdb.connect(str(db_path), read_only=True)
    try:
        return con.execute(sql).df()
    finally:
        con.close()
