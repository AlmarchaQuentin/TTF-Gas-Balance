"""Unit tests for resilient HTTP retry behavior and incremental window calculation (Fix #6)."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import pandas as pd
import pytest

from ttf_gas.http import (
    AuthenticationError,
    compute_incremental_window,
    get_json,
    get_with_retry,
    parse_retry_after,
)


@dataclass
class _FakeResponse:
    status_code: int
    headers: dict[str, str] = field(default_factory=dict)
    _json_body: Any = None
    text: str = ""

    def json(self) -> Any:
        if self._json_body is None:
            raise ValueError("Empty response body")
        return self._json_body


class _SequenceClient:
    """Duck-typed HTTP client returning a scripted sequence of responses/exceptions."""

    def __init__(self, outcomes: list[Any]) -> None:
        self._outcomes = list(outcomes)
        self.calls: int = 0

    def get(
        self,
        url: str,
        *,
        params: dict[str, Any] | None = None,
        headers: dict[str, str] | None = None,
        timeout: float = 60.0,
    ) -> _FakeResponse:
        del url, params, headers, timeout
        outcome = self._outcomes[min(self.calls, len(self._outcomes) - 1)]
        self.calls += 1
        if isinstance(outcome, BaseException):
            raise outcome
        return outcome


@pytest.mark.parametrize("status_code", [401, 403])
def test_http_fails_fast_without_retry_on_auth_errors(status_code: int) -> None:
    """401/403 must raise AuthenticationError immediately with 0 retries and 0 sleeps."""
    client = _SequenceClient([_FakeResponse(status_code=status_code, text="Unauthorized")])
    sleeps: list[float] = []

    with pytest.raises(AuthenticationError) as exc_info:
        get_with_retry(
            "https://agsi.gie.eu/api",
            max_attempts=5,
            client=client,
            sleep=sleeps.append,
        )

    assert exc_info.value.status_code == status_code
    assert client.calls == 1
    assert sleeps == []


def test_http_respects_429_retry_after_header() -> None:
    """429 response with Retry-After header waits the requested seconds then succeeds."""
    client = _SequenceClient(
        [
            _FakeResponse(status_code=429, headers={"Retry-After": "7"}),
            _FakeResponse(status_code=200, _json_body={"data": [{"ok": True}]}, text='{"ok":true}'),
        ]
    )
    sleeps: list[float] = []

    resp = get_with_retry(
        "https://transparency.entsog.eu/api/v1/operationaldatas",
        max_attempts=4,
        base_wait=1.0,
        client=client,
        sleep=sleeps.append,
    )

    assert resp.status_code == 200
    assert client.calls == 2
    assert len(sleeps) == 1
    assert sleeps[0] >= 7.0
    assert parse_retry_after("12") == pytest.approx(12.0)
    assert parse_retry_after(None) is None


def test_http_retries_transient_502_and_succeeds() -> None:
    """Transient 502 Bad Gateway responses are retried until 200 OK."""
    client = _SequenceClient(
        [
            _FakeResponse(status_code=502, text="Bad Gateway"),
            _FakeResponse(status_code=502, text="Bad Gateway"),
            _FakeResponse(status_code=200, _json_body={"rows": 3}, text='{"rows":3}'),
        ]
    )
    sleeps: list[float] = []

    resp = get_with_retry(
        "https://transparency.entsog.eu/api/v1/operationaldatas",
        max_attempts=5,
        base_wait=0.5,
        client=client,
        sleep=sleeps.append,
    )

    assert resp.status_code == 200
    assert resp.json() == {"rows": 3}
    assert client.calls == 3
    assert len(sleeps) == 2


def test_get_json_handles_404_gracefully() -> None:
    """404 (no data for window) returns None without retrying."""
    client = _SequenceClient([_FakeResponse(status_code=404, text="")])
    sleeps: list[float] = []

    result = get_json(
        "https://transparency.entsog.eu/api/v1/operationaldatas",
        client=client,
        sleep=sleeps.append,
    )

    assert result is None
    assert client.calls == 1
    assert sleeps == []


def test_compute_incremental_window_returns_last_date_minus_7d_to_yesterday() -> None:
    """Incremental fetch window must be [max(existing) - lookback_days, yesterday]."""
    existing = pd.DataFrame(
        {"Date": pd.date_range("2026-10-01", "2026-10-20", freq="D")}
    )

    # Explicit end_date check
    start_str, end_str = compute_incremental_window(
        existing,
        date_col="Date",
        lookback_days=7,
        end_date="2026-11-02",
    )
    assert start_str == "2026-10-13"
    assert end_str == "2026-11-02"

    # Default end_date falls back to yesterday in Europe/Amsterdam
    expected_yesterday = (
        pd.Timestamp.now(tz="Europe/Amsterdam") - pd.Timedelta(days=1)
    ).strftime("%Y-%m-%d")
    start_auto, end_auto = compute_incremental_window(
        existing,
        date_col="Date",
        lookback_days=7,
    )
    assert start_auto == "2026-10-13"
    assert end_auto == expected_yesterday

    # Empty / None existing DataFrame falls back to default_start
    start_empty, end_empty = compute_incremental_window(
        None,
        date_col="Date",
        lookback_days=7,
        default_start="2021-01-01",
        end_date="2026-11-02",
    )
    assert start_empty == "2021-01-01"
    assert end_empty == "2026-11-02"
