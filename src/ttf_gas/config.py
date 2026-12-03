"""Application settings and YAML configuration loaders for TTF Gas Desk v2."""

from __future__ import annotations

import re
from functools import lru_cache
from pathlib import Path
from typing import Any

import yaml
from pydantic import Field, SecretStr, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

_INFO_KEY_RE = re.compile(r'^\s*(\w+)\s*=\s*"([^"]*)"', re.MULTILINE)


def find_project_root(start: Path | None = None) -> Path:
    """Locate the repository root by walking up to pyproject.toml or configs/."""
    origin = (start or Path(__file__)).resolve()
    candidates = [origin] if origin.is_dir() else list(origin.parents)
    for directory in candidates:
        if (directory / "pyproject.toml").exists() or (directory / "configs").is_dir():
            return directory
    return Path.cwd().resolve()


def _parse_legacy_info_txt(info_path: Path) -> dict[str, str]:
    """Read legacy info.txt key=value pairs without ever logging secrets."""
    if not info_path.is_file():
        return {}
    try:
        text = info_path.read_text(encoding="utf-8")
    except OSError:
        return {}
    return dict(_INFO_KEY_RE.findall(text))


class Settings(BaseSettings):
    """Runtime settings loaded from environment variables, .env, and optional legacy info.txt.

    Secrets are wrapped in ``SecretStr`` so they are never accidentally leaked into logs
    or ``repr()`` output.
    """

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        populate_by_name=True,
    )

    gie_api_key: SecretStr | None = Field(default=None, alias="GIE_API_KEY")
    entsoe_api_key: SecretStr | None = Field(default=None, alias="ENTSOE_API_KEY")
    eia_api_key: SecretStr | None = Field(default=None, alias="EIA_API_KEY")
    fred_api_key: SecretStr | None = Field(default=None, alias="FRED_API_KEY")

    project_root: Path = Field(default_factory=find_project_root)
    data_dir: Path | None = Field(default=None, alias="TTF_GAS_DATA_DIR")
    config_dir: Path | None = Field(default=None, alias="TTF_GAS_CONFIG_DIR")

    @model_validator(mode="after")
    def _apply_defaults_and_legacy_fallback(self) -> Settings:
        if self.data_dir is None:
            self.data_dir = self.project_root / "data"
        elif not self.data_dir.is_absolute():
            self.data_dir = (self.project_root / self.data_dir).resolve()

        if self.config_dir is None:
            self.config_dir = self.project_root / "configs"
        elif not self.config_dir.is_absolute():
            self.config_dir = (self.project_root / self.config_dir).resolve()

        # Backward-compatible local fallback: read info.txt ONLY when env var is unset
        if self.gie_api_key is None or self.entsoe_api_key is None:
            legacy = _parse_legacy_info_txt(self.project_root / "info.txt")
            if self.gie_api_key is None and legacy.get("API_KEY"):
                self.gie_api_key = SecretStr(legacy["API_KEY"])
            if self.entsoe_api_key is None and legacy.get("ENTSOE_API_KEY"):
                self.entsoe_api_key = SecretStr(legacy["ENTSOE_API_KEY"])

        return self

    @property
    def bronze_dir(self) -> Path:
        assert self.data_dir is not None
        return self.data_dir / "bronze"

    @property
    def silver_dir(self) -> Path:
        assert self.data_dir is not None
        return self.data_dir / "silver"

    @property
    def gold_dir(self) -> Path:
        assert self.data_dir is not None
        return self.data_dir / "gold"

    @property
    def sample_dir(self) -> Path:
        assert self.data_dir is not None
        return self.data_dir / "sample"

    @property
    def duckdb_path(self) -> Path:
        return self.gold_dir / "ttf_desk.duckdb"

    def get_gie_api_key(self) -> str:
        """Return GIE API key or raise a clear configuration error."""
        if self.gie_api_key is None or not self.gie_api_key.get_secret_value().strip():
            raise RuntimeError(
                "GIE_API_KEY is not configured. Set GIE_API_KEY in .env or environment."
            )
        return self.gie_api_key.get_secret_value().strip()

    def get_entsoe_api_key(self) -> str:
        """Return ENTSO-E API key or raise a clear configuration error."""
        if self.entsoe_api_key is None or not self.entsoe_api_key.get_secret_value().strip():
            raise RuntimeError(
                "ENTSOE_API_KEY is not configured. Set ENTSOE_API_KEY in .env or environment."
            )
        return self.entsoe_api_key.get_secret_value().strip()


def load_yaml_config(filename: str, config_dir: Path | None = None) -> dict[str, Any]:
    """Load a YAML configuration file from ``configs/``."""
    base = config_dir or (find_project_root() / "configs")
    path = base / filename
    if not path.is_file():
        raise FileNotFoundError(f"Configuration file not found: {path}")
    with path.open("r", encoding="utf-8") as fh:
        data = yaml.safe_load(fh)
    return data or {}


@lru_cache(maxsize=4)
def load_entsog_points_config(config_dir: Path | None = None) -> dict[str, Any]:
    """Load ``configs/entsog_points.yaml``."""
    return load_yaml_config("entsog_points.yaml", config_dir=config_dir)


@lru_cache(maxsize=4)
def load_sources_config(config_dir: Path | None = None) -> dict[str, Any]:
    """Load ``configs/sources.yaml``."""
    return load_yaml_config("sources.yaml", config_dir=config_dir)


def get_settings(**overrides: Any) -> Settings:
    """Instantiate a fresh Settings object with optional field overrides."""
    return Settings(**overrides)
