"""TTF Gas Desk v2 — Quantitative Fundamental & Curve Analytics Models (Wave 2)."""

from __future__ import annotations

from typing import Any

from ttf_gas.config import Settings
from ttf_gas.models.runner import execute_model_suite


def run_models(
    settings: Settings,
    models: list[str] | None = None,
    sample: bool = False,
) -> dict[str, Any]:
    """Run the 6-model quantitative desk suite and export Gold Parquets, figures, and brief JSON."""
    return execute_model_suite(settings=settings, models=models, sample=sample)


__all__ = ["run_models"]
