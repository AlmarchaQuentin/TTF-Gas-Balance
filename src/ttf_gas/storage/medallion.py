"""Medallion (Bronze / Silver / Gold / Sample) Zstd-compressed Parquet I/O utilities."""

from __future__ import annotations

from pathlib import Path

import pandas as pd


def write_parquet_zstd(
    df: pd.DataFrame,
    path: Path,
    *,
    compression_level: int = 3,
    index: bool = False,
) -> Path:
    """Write a DataFrame to Zstd-compressed Parquet atomically via a temporary file."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = target.with_suffix(target.suffix + ".tmp")
    try:
        df.to_parquet(
            tmp_path,
            engine="pyarrow",
            compression="zstd",
            compression_level=compression_level,
            index=index,
        )
        tmp_path.replace(target)
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise
    return target


def read_parquet(path: Path) -> pd.DataFrame:
    """Read a Parquet file using PyArrow."""
    return pd.read_parquet(Path(path), engine="pyarrow")


class MedallionStore:
    """Path resolver and Zstd Parquet reader/writer for Bronze, Silver, Gold, and Sample layers."""

    def __init__(self, data_dir: Path) -> None:
        self.data_dir = Path(data_dir)

    @property
    def bronze_dir(self) -> Path:
        return self.data_dir / "bronze"

    @property
    def silver_dir(self) -> Path:
        return self.data_dir / "silver"

    @property
    def gold_dir(self) -> Path:
        return self.data_dir / "gold"

    @property
    def sample_dir(self) -> Path:
        return self.data_dir / "sample"

    def layer_dir(self, layer: str) -> Path:
        if layer not in {"bronze", "silver", "gold", "sample"}:
            raise ValueError(f"Unknown medallion layer: {layer!r}")
        return self.data_dir / layer

    def path_for(self, layer: str, table_name: str) -> Path:
        filename = table_name if table_name.endswith(".parquet") else f"{table_name}.parquet"
        return self.layer_dir(layer) / filename

    def write(
        self,
        df: pd.DataFrame,
        layer: str,
        table_name: str,
        *,
        compression_level: int = 3,
    ) -> Path:
        """Persist ``df`` as Zstd Parquet in the requested medallion layer."""
        return write_parquet_zstd(
            df,
            self.path_for(layer, table_name),
            compression_level=compression_level,
            index=False,
        )

    def read(self, layer: str, table_name: str) -> pd.DataFrame:
        """Load a Parquet table from the requested medallion layer."""
        return read_parquet(self.path_for(layer, table_name))

    def exists(self, layer: str, table_name: str) -> bool:
        """Return True if the Parquet table exists in the requested layer."""
        return self.path_for(layer, table_name).is_file()
