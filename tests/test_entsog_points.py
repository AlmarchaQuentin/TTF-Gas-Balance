"""Unit tests for ENTSO-G physical point classification and unmapped point detection."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from ttf_gas.validation.schemas import detect_unmapped_entsog_points


def test_vip_and_virtual_points_excluded(point_groups_config: dict) -> None:
    """Virtual points and Julianadorp must map to None to prevent double counting."""
    balance_mod = pytest.importorskip("ttf_gas.transform.balance")
    classify = balance_mod.classify_entsog_point

    assert classify("VIP TTF-THE-H", point_groups_config) is None
    assert classify("VIP-BENE", point_groups_config) is None
    assert classify("Zone Oude Statenzijl H", point_groups_config) is None
    assert classify("Julianadorp", point_groups_config) is None
    assert classify("Julianadorp (NL)", point_groups_config) is None


def test_storage_de_priority_over_de_border(point_groups_config: dict) -> None:
    """Storage_DE patterns MUST take priority over generic DE border patterns."""
    balance_mod = pytest.importorskip("ttf_gas.transform.balance")
    classify = balance_mod.classify_entsog_point

    # Critical priority case: contains 'Vlieghuis' (DE border) AND 'Kalle (DE)' (Storage_DE)
    assert classify("Vlieghuis (NL) / Kalle (DE)", point_groups_config) == "Storage_DE"
    assert classify("Vlieghuis", point_groups_config) == "DE"

    # All 5 GTS-connected German storages map to Storage_DE
    for pt in [
        "Epe (DE) / Enschede",
        "Etzel (DE)",
        "Jemgum (DE)",
        "Nüttermoor",
        "Vlieghuis (NL) / Kalle (DE)",
    ]:
        assert classify(pt, point_groups_config) == "Storage_DE"

    # Dutch storages and LNG terminals map to their respective groups
    assert classify("Bergermeer", point_groups_config) == "Storage_NL"
    assert classify("Gate Terminal", point_groups_config) == "LNG"
    assert classify("Eems Energy Terminal", point_groups_config) == "LNG"
    assert classify("Bacton (BBL)", point_groups_config) == "UK"


def test_unmapped_detector_passes_on_known_and_excluded_points(
    point_groups_config: dict,
) -> None:
    flows = pd.DataFrame(
        [
            {"point": "Gate Terminal", "gwh": 210.5},
            {"point": "Vlieghuis (NL) / Kalle (DE)", "gwh": 35.2},
            {"point": "VIP TTF-THE-H", "gwh": 950.0},
            {"point": "Zone Oude Statenzijl H", "gwh": 400.0},
            {"point": "Julianadorp", "gwh": 120.0},
            {"point": "Zero Noise Point", "gwh": 0.001},  # below 0.01 threshold
        ]
    )
    unmapped = detect_unmapped_entsog_points(
        flows,
        point_groups_config,
        min_gwh_threshold=0.01,
        fail_on_unmapped=True,
    )
    assert unmapped == []


def test_unmapped_detector_flags_new_physical_point(point_groups_config: dict) -> None:
    flows = pd.DataFrame(
        [
            {"point": "Gate Terminal", "gwh": 200.0},
            {"point": "New LNG Terminal Rotterdam", "gwh": 50.0},
            {"point": "New LNG Terminal Rotterdam", "gwh": 55.0},
        ]
    )

    with pytest.raises(ValueError, match="New LNG Terminal Rotterdam"):
        detect_unmapped_entsog_points(flows, point_groups_config, fail_on_unmapped=True)

    flagged = detect_unmapped_entsog_points(flows, point_groups_config, fail_on_unmapped=False)
    assert len(flagged) == 1
    assert flagged[0]["point"] == "New LNG Terminal Rotterdam"
    assert flagged[0]["total_gwh"] == pytest.approx(105.0)
    assert flagged[0]["max_gwh"] == pytest.approx(55.0)
    assert flagged[0]["rows"] == 2


def test_unmapped_detector_passes_on_real_entsog_flows(
    real_entsog_flows_csv: Path,
    point_groups_config: dict,
) -> None:
    """Every non-virtual physical point in the real 263k-row ENTSO-G dataset must be mapped."""
    if not real_entsog_flows_csv.exists():
        pytest.skip("Real ENTSO-G physical flows CSV not present")
    flows = pd.read_csv(real_entsog_flows_csv, usecols=["point", "gwh"])
    unmapped = detect_unmapped_entsog_points(
        flows,
        point_groups_config,
        min_gwh_threshold=0.01,
        fail_on_unmapped=True,
    )
    assert unmapped == []
