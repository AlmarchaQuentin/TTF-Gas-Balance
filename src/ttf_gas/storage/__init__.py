"""Medallion Zstd Parquet storage and DuckDB analytical warehouse."""

from __future__ import annotations

from ttf_gas.storage.duckdb_store import load_duckdb_warehouse, query_duckdb
from ttf_gas.storage.medallion import MedallionStore, read_parquet, write_parquet_zstd

__all__ = [
    "MedallionStore",
    "load_duckdb_warehouse",
    "query_duckdb",
    "read_parquet",
    "write_parquet_zstd",
]
