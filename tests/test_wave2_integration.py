"""Wave 3 integration tests verifying the full merged Wave 2 platform (offline-safe).

Covers:
1. Extract layer (`ttf_gas.extract`): optional US key-gating, yfinance M1 curve
   extension without overwriting Bloomberg history, and Gassco UMM Mcm/d -> GWh/d
   (x 10.8) parsing.
2. Models layer (`ttf_gas.models`): end-to-end `run_models(..., sample=True)` verifying
   all 6 Gold Parquets, all 6 Plotly figure JSONs, `desk_brief_latest.json` contract,
   Model 2 NL-GTS capacity & quantile ordering, Model 3 fuel-switching rung ordering,
   and Model 4 non-negative intrinsic/extrinsic storage option values.
3. Publish & CI layer (`ttf_gas.publish`, `site/`, `.github/workflows/`): portal build
   artifacts and YAML / zero-hardcoded-secret verification.
"""

from __future__ import annotations

import json
import math
import re
import shutil
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest
import yaml

from ttf_gas.config import Settings
from ttf_gas.extract import optional_us
from ttf_gas.extract.macro_prices import extend_ttf_curve_with_yfinance
from ttf_gas.extract.optional_us import extract_optional_us
from ttf_gas.extract.outages import (
    MCM_TO_GWH,
    OUTAGE_COLUMNS,
    parse_gassco_umm_json,
    parse_umm_rss,
)
from ttf_gas.models import run_models
from ttf_gas.publish import build_site
from ttf_gas.storage.medallion import MedallionStore

GOLD_MODEL_PARQUETS: tuple[str, ...] = (
    "model_weather_demand",
    "model_storage_mc",
    "model_fuel_switching",
    "model_curve_storage_opt",
    "model_outage_lng_arb",
    "model_signal_backtest",
)

GOLD_FIGURE_STEMS: tuple[str, ...] = (
    "model1_weather_demand",
    "model2_storage_mc",
    "model3_fuel_switching",
    "model4_curve_storage_opt",
    "model5_outage_lng_arb",
    "model6_signal_backtest",
)

CANONICAL_MODEL_KEYS: set[str] = {
    "weather_demand",
    "storage_mc",
    "fuel_switching",
    "curve_storage_opt",
    "outage_lng_arb",
    "signal_backtest",
}


# ---------------------------------------------------------------------------
# 1. Extract Layer Integration Tests (100% Offline)
# ---------------------------------------------------------------------------


def test_optional_us_skips_cleanly_when_keys_unset(
    tmp_path: Path,
    repo_root: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """`optional_us` must skip cleanly with zero crash and zero HTTP calls without API keys."""
    monkeypatch.delenv("EIA_API_KEY", raising=False)
    monkeypatch.delenv("FRED_API_KEY", raising=False)

    def _forbid_network(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("optional_us attempted an unexpected network call without API keys")

    monkeypatch.setattr(optional_us, "get_json", _forbid_network)

    settings = Settings(
        project_root=repo_root,
        data_dir=tmp_path / "data",
        _env_file=None,  # type: ignore[call-arg]
    )
    assert settings.eia_api_key is None
    assert settings.fred_api_key is None

    store = MedallionStore(settings.data_dir)  # type: ignore[arg-type]
    result = extract_optional_us(settings, store, incremental=True)

    assert result["status"] == "skipped_no_key"
    assert result["rows_fetched"] == 0
    assert result["tables_written"] == []
    assert not store.exists("silver", "cross_commodity_daily")


def test_macro_prices_yfinance_extension_never_overwrites_bloomberg(tmp_path: Path) -> None:
    """`extend_ttf_curve_with_yfinance` appends M1 strictly after Bloomberg without overwriting."""
    store = MedallionStore(tmp_path / "data")

    bbg_dates = pd.to_datetime(
        ["2026-10-01", "2026-10-02", "2026-10-03", "2026-10-04", "2026-10-05"]
    )
    bbg_df = pd.DataFrame(
        {
            "trade_date": bbg_dates,
            "M1": [38.10, 38.55, 39.00, 39.40, 40.25],
            "M2": [38.90, 39.20, 39.60, 40.05, 40.80],
            "price_source": ["bloomberg"] * 5,
        }
    )
    store.write(bbg_df, "bronze", "ttf_curve_raw")

    # Includes overlapping Bloomberg dates (must NOT overwrite) and strictly later live dates
    yf_live = pd.DataFrame(
        {
            "Date": pd.to_datetime(["2026-10-04", "2026-10-05", "2026-10-06", "2026-10-07"]),
            "ttf_front_eur_mwh": [999.99, 888.88, 41.2346, 42.5674],
        }
    )

    added = extend_ttf_curve_with_yfinance(store, yf_live)
    assert added == 2

    combined = (
        store.read("bronze", "ttf_curve_raw").sort_values("trade_date").reset_index(drop=True)
    )
    assert len(combined) == 7

    # Bloomberg rows must remain bit-for-bit intact
    bbg_out = combined[combined["trade_date"] <= pd.Timestamp("2026-10-05")].reset_index(drop=True)
    assert len(bbg_out) == 5
    assert (bbg_out["price_source"] == "bloomberg").all()
    assert bbg_out["M1"].tolist() == pytest.approx([38.10, 38.55, 39.00, 39.40, 40.25])
    assert bbg_out["M2"].tolist() == pytest.approx([38.90, 39.20, 39.60, 40.05, 40.80])

    # Appended yfinance rows strictly follow Bloomberg history
    yf_out = combined[combined["trade_date"] > pd.Timestamp("2026-10-05")].reset_index(drop=True)
    assert len(yf_out) == 2
    assert (yf_out["price_source"] == "yfinance").all()
    assert yf_out["trade_date"].tolist() == [
        pd.Timestamp("2026-10-06"),
        pd.Timestamp("2026-10-07"),
    ]
    assert yf_out["M1"].tolist() == pytest.approx([41.235, 42.567])

    # Second call refreshes yfinance date & appends new date without duplicating or touching BBG
    yf_refresh = pd.DataFrame(
        {
            "Date": pd.to_datetime(["2026-10-05", "2026-10-07", "2026-10-08"]),
            "ttf_front_eur_mwh": [777.77, 42.900, 43.125],
        }
    )
    added_2 = extend_ttf_curve_with_yfinance(store, yf_refresh)
    assert added_2 == 2

    combined_2 = (
        store.read("bronze", "ttf_curve_raw").sort_values("trade_date").reset_index(drop=True)
    )
    assert len(combined_2) == 8
    assert combined_2["trade_date"].is_unique
    assert combined_2.loc[combined_2["trade_date"] == pd.Timestamp("2026-10-05"), "M1"].iloc[0] == (
        pytest.approx(40.25)
    )
    assert combined_2.loc[combined_2["trade_date"] == pd.Timestamp("2026-10-07"), "M1"].iloc[0] == (
        pytest.approx(42.900)
    )
    assert combined_2.loc[combined_2["trade_date"] == pd.Timestamp("2026-10-08"), "M1"].iloc[0] == (
        pytest.approx(43.125)
    )


def test_outages_gassco_mcm_to_gwh_parser_synthetic_payload() -> None:
    """Gassco UMM JSON & RSS parsers convert Mcm/d -> GWh/d via x 10.8 accurately."""
    assert pytest.approx(10.8) == MCM_TO_GWH

    synthetic_json: dict[str, Any] = {
        "messages": [
            {
                "messageId": "GASSCO-2026-001",
                "affectedAsset": "Troll",
                "eventType": "unplanned",
                "unit": "Mcm/d",
                "periods": [
                    {
                        "eventStart": "2026-10-10T06:00:00Z",
                        "eventStop": "2026-10-12T06:00:00Z",
                        "unavailableVolume": 12.5,
                    }
                ],
            },
            {
                "messageId": "GASSCO-2026-002",
                "facility": "Nyhamna",
                "unavailabilityType": "planned",
                "volumeUnit": "Mcm/d",
                "eventStart": "2026-10-15T06:00:00Z",
                "eventStop": "2026-10-15T18:00:00Z",
                "unavailableCapacity": 25.0,
            },
        ]
    }

    parsed = parse_gassco_umm_json(synthetic_json)
    assert list(parsed.columns) == OUTAGE_COLUMNS
    assert len(parsed) == 4  # 3 days for Troll + 1 day for Nyhamna
    assert (parsed["source"] == "gassco_umm").all()
    assert (parsed["country"] == "NO").all()

    troll = parsed[parsed["asset"] == "Troll"].sort_values("Date").reset_index(drop=True)
    assert len(troll) == 3
    assert troll["Date"].tolist() == [
        pd.Timestamp("2026-10-10"),
        pd.Timestamp("2026-10-11"),
        pd.Timestamp("2026-10-12"),
    ]
    assert (troll["event_type"] == "unplanned").all()
    assert troll["unavailable_gwh_d"].tolist() == pytest.approx([135.0, 135.0, 135.0], abs=1e-3)

    nyhamna = parsed[parsed["asset"] == "Nyhamna"].reset_index(drop=True)
    assert len(nyhamna) == 1
    assert nyhamna["event_type"].iloc[0] == "planned"
    assert nyhamna["unavailable_gwh_d"].iloc[0] == pytest.approx(270.0, abs=1e-3)

    # Also verify RSS fallback parser applies the same x 10.8 conversion
    synthetic_rss = """<?xml version="1.0" encoding="UTF-8"?>
    <rss version="2.0">
      <channel>
        <title>Gassco UMM</title>
        <item>
          <title>Kollsnes Unplanned Outage</title>
          <description>Unplanned processing curtailment of 10.0 Mcm/d at Kollsnes.</description>
          <guid>gassco-rss-001</guid>
          <pubDate>Tue, 20 Oct 2026 08:00:00 GMT</pubDate>
        </item>
      </channel>
    </rss>"""
    rss_df = parse_umm_rss(synthetic_rss, source="gassco_umm", default_country="NO")
    assert list(rss_df.columns) == OUTAGE_COLUMNS
    assert len(rss_df) == 1
    assert rss_df["country"].iloc[0] == "NO"
    assert rss_df["event_type"].iloc[0] == "unplanned"
    assert rss_df["unavailable_gwh_d"].iloc[0] == pytest.approx(108.0, abs=1e-3)


# ---------------------------------------------------------------------------
# 2. Models Layer End-to-End Integration Tests (Sample Mode, Seeded tmp_path)
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def sample_models_run(
    tmp_path_factory: pytest.TempPathFactory,
    repo_root: Path,
) -> tuple[Settings, dict[str, Any]]:
    """Run the complete 6-model suite once on an isolated tmp_path seeded from data/sample/."""
    tmp_data_dir = tmp_path_factory.mktemp("wave2_sample_data")
    shutil.copytree(repo_root / "data" / "sample", tmp_data_dir / "sample")

    settings = Settings(
        project_root=repo_root,
        data_dir=tmp_data_dir,
        _env_file=None,  # type: ignore[call-arg]
    )
    suite_result = run_models(settings, sample=True)
    return settings, suite_result


def test_models_all_six_gold_parquets_exist_and_non_empty(
    sample_models_run: tuple[Settings, dict[str, Any]],
) -> None:
    """All 6 Gold model Parquets must exist, be non-empty, and contain no +/-inf values."""
    settings, _ = sample_models_run
    store = MedallionStore(settings.data_dir)  # type: ignore[arg-type]

    for table_name in GOLD_MODEL_PARQUETS:
        assert store.exists("gold", table_name), f"Missing Gold Parquet: {table_name}"
        df = store.read("gold", table_name)
        assert not df.empty, f"Gold Parquet is empty: {table_name}"
        num_cols = df.select_dtypes(include=[np.number]).columns
        for col in num_cols:
            vals = df[col].to_numpy(dtype=float)
            assert not np.isinf(vals).any(), f"Found +/-inf in {table_name}.{col}"


def test_models_all_six_plotly_figures_valid_json(
    sample_models_run: tuple[Settings, dict[str, Any]],
) -> None:
    """All 6 Plotly figure JSONs must exist and parse cleanly with `data` & `layout` keys."""
    settings, _ = sample_models_run
    figures_dir = settings.gold_dir / "figures"

    for stem in GOLD_FIGURE_STEMS:
        json_path = figures_dir / f"{stem}.json"
        assert json_path.is_file(), f"Missing Plotly figure JSON: {json_path.name}"
        payload = json.loads(json_path.read_text(encoding="utf-8"))
        assert isinstance(payload, dict)
        assert "data" in payload and "layout" in payload
        assert isinstance(payload["data"], list) and len(payload["data"]) > 0
        assert isinstance(payload["layout"], dict)


def test_desk_brief_latest_json_contract(
    sample_models_run: tuple[Settings, dict[str, Any]],
) -> None:
    """`desk_brief_latest.json` must satisfy the full Morning Brief schema & Pandera gate."""
    settings, _ = sample_models_run
    brief_path = settings.gold_dir / "desk_brief_latest.json"
    assert brief_path.is_file(), "Missing data/gold/desk_brief_latest.json"

    brief = json.loads(brief_path.read_text(encoding="utf-8"))
    assert isinstance(brief, dict)

    # Market strip
    assert isinstance(brief.get("market_strip"), dict)
    assert "M1" in brief["market_strip"]
    assert "Win_Sum_Fixed" in brief["market_strip"]

    # Top movers: strictly 3 items
    top_movers = brief.get("top_movers")
    assert isinstance(top_movers, list)
    assert len(top_movers) == 3

    # All 6 model keys
    models_section = brief.get("models")
    assert isinstance(models_section, dict)
    assert CANONICAL_MODEL_KEYS.issubset(models_section.keys())

    # Trade pitch
    trade_pitch = brief.get("trade_pitch")
    assert isinstance(trade_pitch, dict)
    for key in ("title", "direction", "instrument", "entry", "target", "stop", "thesis"):
        assert trade_pitch.get(key), f"Missing or empty trade_pitch.{key}"

    # Pandera mass-balance audit metadata
    assert brief["pandera_verified"] is True
    assert isinstance(brief["max_balance_residual_gwh"], (int, float))
    assert brief["max_balance_residual_gwh"] <= 0.05


def test_model2_storage_mc_capacity_and_ordered_quantiles(
    sample_models_run: tuple[Settings, dict[str, Any]],
) -> None:
    """Model 2 enforces NL-GTS capacity (~144.04 TWh) and ordered quantiles in [0, 105]."""
    settings, suite_result = sample_models_run
    m2 = suite_result["models"]["storage_mc"]

    assert m2["nl_wgv_twh"] == pytest.approx(144.043, abs=0.5)
    assert 0.0 <= m2["nl_eow_p10_pct"] <= m2["nl_eow_p50_pct"] <= m2["nl_eow_p90_pct"] <= 105.0
    assert 0.0 <= m2["nl_eos_p10_pct"] <= m2["nl_eos_p50_pct"] <= m2["nl_eos_p90_pct"] <= 105.0

    store = MedallionStore(settings.data_dir)  # type: ignore[arg-type]
    df = store.read("gold", "model_storage_mc")
    nl = df[df["region"] == "NL_GTS"]
    assert not nl.empty
    assert (nl["wgv_twh"].sub(144.043).abs() <= 0.5).all()

    assert (nl["p10_pct"] <= nl["p50_pct"] + 1e-9).all()
    assert (nl["p50_pct"] <= nl["p90_pct"] + 1e-9).all()
    assert (nl["p10_twh"] <= nl["p50_twh"] + 1e-9).all()
    assert (nl["p50_twh"] <= nl["p90_twh"] + 1e-9).all()

    for pct_col in ("p10_pct", "p25_pct", "p50_pct", "p75_pct", "p90_pct"):
        assert (nl[pct_col] >= 0.0).all(), f"{pct_col} below 0"
        assert (nl[pct_col] <= 105.0).all(), f"{pct_col} above 105"


def test_model3_fuel_switching_ordered_rungs(
    sample_models_run: tuple[Settings, dict[str, Any]],
) -> None:
    """Model 3 must produce strictly ordered switching rungs: floor < mid_low < mid_high < ceil."""
    settings, suite_result = sample_models_run
    m3 = suite_result["models"]["fuel_switching"]

    assert (
        m3["switch_soft_floor_eur_mwh"]
        < m3["switch_mid_low_eur_mwh"]
        < m3["switch_mid_high_eur_mwh"]
        < m3["switch_soft_ceiling_eur_mwh"]
    )

    store = MedallionStore(settings.data_dir)  # type: ignore[arg-type]
    df = store.read("gold", "model_fuel_switching")
    assert (df["switch_soft_floor"] < df["switch_mid_low"]).all()
    assert (df["switch_mid_low"] < df["switch_mid_high"]).all()
    assert (df["switch_mid_high"] < df["switch_soft_ceiling"]).all()


def test_model4_storage_option_non_negative_intrinsic_and_extrinsic(
    sample_models_run: tuple[Settings, dict[str, Any]],
) -> None:
    """Model 4 storage option valuation must have intrinsic >= 0 and extrinsic >= 0."""
    _, suite_result = sample_models_run
    opt = suite_result["models"]["curve_storage_opt"]["storage_option"]

    intrinsic_12m = float(opt["intrinsic_12m_eur_mwh"])
    intrinsic_24m = float(opt["intrinsic_24m_eur_mwh"])
    extrinsic_12m = float(opt["extrinsic_12m_eur_mwh"])
    total_12m = float(opt["total_option_12m_eur_mwh"])

    assert math.isfinite(intrinsic_12m) and intrinsic_12m >= 0.0
    assert math.isfinite(intrinsic_24m) and intrinsic_24m >= 0.0
    assert math.isfinite(extrinsic_12m) and extrinsic_12m >= 0.0
    assert math.isfinite(total_12m) and total_12m >= intrinsic_12m - 1e-9


# ---------------------------------------------------------------------------
# 3. Publish & CI Layer Integration Tests
# ---------------------------------------------------------------------------


def test_publish_build_site_sample_generates_required_portal_artifacts(
    sample_models_run: tuple[Settings, dict[str, Any]],
    tmp_path: Path,
) -> None:
    """`ttf_gas.publish.build_site(..., sample=True)` emits all required portal artifacts."""
    settings, _ = sample_models_run
    site_out = build_site(settings, output_dir=tmp_path / "site", sample=True)

    required_files = [
        "index.html",
        "balance/index.html",
        "balance/balance.json",
        "models/index.html",
        "brief/index.html",
        "methodology/index.html",
        "status.json",
    ]
    for rel_path in required_files:
        artifact = site_out / rel_path
        assert artifact.is_file(), f"Missing portal artifact: {rel_path}"
        assert artifact.stat().st_size > 0, f"Empty portal artifact: {rel_path}"

    # Verify JSON portal artifacts parse cleanly
    balance_json_text = (site_out / "balance" / "balance.json").read_text(encoding="utf-8")
    balance_payload = json.loads(balance_json_text)
    assert isinstance(balance_payload, dict)
    assert "dates" in balance_payload or "rows" in balance_payload or "meta" in balance_payload

    status_payload = json.loads((site_out / "status.json").read_text(encoding="utf-8"))
    assert isinstance(status_payload, dict)
    assert status_payload.get("sample_mode") is True or status_payload.get("sample") is True

    # Verify HTML pages contain valid HTML markup
    for html_rel in (
        "index.html",
        "balance/index.html",
        "models/index.html",
        "brief/index.html",
        "methodology/index.html",
    ):
        html_text = (site_out / html_rel).read_text(encoding="utf-8").lower()
        assert "<html" in html_text, f"Invalid HTML in {html_rel}"


def test_ci_workflows_and_quarto_config_valid_yaml_and_no_hardcoded_secrets(
    repo_root: Path,
) -> None:
    """CI/CD workflows and `site/_quarto.yml` must be valid YAML with zero hardcoded secrets."""
    yaml_targets = [
        repo_root / ".github" / "workflows" / "ci.yml",
        repo_root / ".github" / "workflows" / "daily-pipeline.yml",
        repo_root / "site" / "_quarto.yml",
    ]

    secret_token_patterns = [
        re.compile(r"gh[pousr]_[A-Za-z0-9_]{20,}"),
        re.compile(r"github_pat_[A-Za-z0-9_]{20,}"),
        re.compile(r"sk-[A-Za-z0-9]{20,}"),
        re.compile(r"AIza[0-9A-Za-z\-_]{35}"),
        re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----"),
    ]
    # Matches YAML env/key assignments like `GIE_API_KEY: literal_secret` (not `${{ secrets.* }}`)
    hardcoded_key_re = re.compile(
        r"^\s*[A-Z0-9_]*(?:API_KEY|SECRET|PASSWORD|TOKEN)\s*:\s*(.+?)\s*$",
        re.MULTILINE,
    )

    for path in yaml_targets:
        assert path.is_file(), f"Missing YAML file: {path}"
        raw_text = path.read_text(encoding="utf-8")
        parsed = yaml.safe_load(raw_text)
        assert isinstance(parsed, dict) and parsed, f"YAML did not parse to a mapping: {path}"

        if path.parent.name == "workflows":
            assert "jobs" in parsed and isinstance(parsed["jobs"], dict)
            # PyYAML 1.1 loads bare `on:` as boolean True
            assert "on" in parsed or True in parsed
        else:
            assert "project" in parsed and "website" in parsed

        for pat in secret_token_patterns:
            assert pat.search(raw_text) is None, f"Potential secret token found in {path.name}"

        for match in hardcoded_key_re.finditer(raw_text):
            val = match.group(1).strip().strip("\"'")
            assert val.startswith("${{ secrets.") or val == "", (
                f"Potential hardcoded credential in {path.name}: {match.group(0)!r}"
            )
