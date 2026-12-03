"""Resilient HTTP client with tenacity retries and incremental extraction window helper."""

from __future__ import annotations

import email.utils
import logging
import time
from collections.abc import Callable
from datetime import UTC, datetime
from typing import Any

import httpx
import pandas as pd
from tenacity import (
    RetryCallState,
    Retrying,
    retry_if_exception_type,
    stop_after_attempt,
)

logger = logging.getLogger(__name__)


class AuthenticationError(RuntimeError):
    """Raised immediately on HTTP 401/403 without retrying."""

    def __init__(self, message: str, status_code: int = 401) -> None:
        super().__init__(message)
        self.status_code = status_code


class RetryableHTTPError(RuntimeError):
    """Raised on transient HTTP errors (429, 5xx) that should be retried."""

    def __init__(
        self,
        message: str,
        status_code: int,
        retry_after: float | None = None,
    ) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.retry_after = retry_after


def parse_retry_after(header_value: str | None) -> float | None:
    """Parse an HTTP Retry-After header (seconds or HTTP-date) into seconds to sleep."""
    if not header_value:
        return None
    val = header_value.strip()
    try:
        seconds = float(val)
        return max(0.0, seconds)
    except ValueError:
        pass
    try:
        dt = email.utils.parsedate_to_datetime(val)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=UTC)
        delta = (dt - datetime.now(UTC)).total_seconds()
        return max(0.0, delta)
    except (TypeError, ValueError):
        return None


def _retry_wait(base_wait: float, max_wait: float) -> Callable[[RetryCallState], float]:
    """Wait strategy honoring Retry-After on 429 and falling back to exponential backoff."""

    def _compute(retry_state: RetryCallState) -> float:
        exc = retry_state.outcome.exception() if retry_state.outcome else None
        if isinstance(exc, RetryableHTTPError) and exc.retry_after is not None:
            return min(exc.retry_after, max_wait)
        attempt = max(1, retry_state.attempt_number)
        return min(base_wait * (2 ** (attempt - 1)), max_wait)

    return _compute


def get_with_retry(
    url: str,
    *,
    params: dict[str, Any] | None = None,
    headers: dict[str, str] | None = None,
    timeout: float = 60.0,
    max_attempts: int = 5,
    base_wait: float = 1.5,
    max_wait: float = 60.0,
    client: Any | None = None,
    sleep: Callable[[float], None] = time.sleep,
) -> Any:
    """Perform an HTTP GET with structured retry policy.

    - ``200`` / ``404``: returned directly (404 indicates no data for the requested window).
    - ``401`` / ``403``: fails fast with :class:`AuthenticationError` (zero retries).
    - ``429``: retries respecting the ``Retry-After`` header.
    - ``5xx`` and transport/timeout errors: retries with exponential backoff.
    """
    owns_client = client is None
    http_client = client if client is not None else httpx.Client(timeout=timeout)

    def _single_request() -> Any:
        response = http_client.get(url, params=params, headers=headers, timeout=timeout)
        status = response.status_code

        if status in (200, 404):
            return response

        if status in (401, 403):
            raise AuthenticationError(
                f"HTTP {status} authentication/authorization failure for {url}",
                status_code=status,
            )

        if status == 429:
            retry_after = parse_retry_after(response.headers.get("Retry-After"))
            raise RetryableHTTPError(
                f"HTTP 429 rate limited for {url}",
                status_code=status,
                retry_after=retry_after,
            )

        if 500 <= status < 600:
            raise RetryableHTTPError(
                f"HTTP {status} server error for {url}",
                status_code=status,
            )

        response.raise_for_status()
        return response

    retryable_exceptions = (
        RetryableHTTPError,
        httpx.TimeoutException,
        httpx.TransportError,
        TimeoutError,
        ConnectionError,
    )

    try:
        retrying = Retrying(
            stop=stop_after_attempt(max_attempts),
            wait=_retry_wait(base_wait=base_wait, max_wait=max_wait),
            retry=retry_if_exception_type(retryable_exceptions),
            sleep=sleep,
            reraise=True,
        )
        return retrying(_single_request)
    finally:
        if owns_client and hasattr(http_client, "close"):
            http_client.close()


def get_json(
    url: str,
    *,
    params: dict[str, Any] | None = None,
    headers: dict[str, str] | None = None,
    timeout: float = 60.0,
    max_attempts: int = 5,
    base_wait: float = 1.5,
    max_wait: float = 60.0,
    client: Any | None = None,
    sleep: Callable[[float], None] = time.sleep,
) -> dict[str, Any] | list[Any] | None:
    """GET JSON payload safely, returning ``None`` on HTTP 404 or empty response body."""
    response = get_with_retry(
        url,
        params=params,
        headers=headers,
        timeout=timeout,
        max_attempts=max_attempts,
        base_wait=base_wait,
        max_wait=max_wait,
        client=client,
        sleep=sleep,
    )
    if response.status_code == 404:
        return None
    if not getattr(response, "content", b"") and not getattr(response, "text", ""):
        return None
    try:
        return response.json()
    except ValueError:
        logger.warning("Empty or non-JSON response from %s (status=%s)", url, response.status_code)
        return None


def compute_incremental_window(
    existing_df: pd.DataFrame | None,
    date_col: str = "Date",
    lookback_days: int = 7,
    default_start: str | None = "2016-01-01",
    end_date: str | None = None,
    tz: str = "Europe/Amsterdam",
) -> tuple[str, str]:
    """Compute an incremental extraction ``(start_date, end_date)`` window as ISO strings.

    When ``existing_df`` has valid dates, returns ``[max_date - lookback_days, end_date]``
    so revised recent days (e.g. T+1..T+7 ENTSO-G/AGSI updates) are refreshed without
    re-downloading multi-year history. When ``existing_df`` is ``None`` or empty, falls
    back to ``default_start``.
    """
    if end_date is None:
        end_ts = (pd.Timestamp.now(tz=tz) - pd.Timedelta(days=1)).normalize().tz_localize(None)
    else:
        end_ts = pd.Timestamp(end_date).normalize()
        if end_ts.tzinfo is not None:
            end_ts = end_ts.tz_localize(None)

    start_ts: pd.Timestamp | None = None
    if existing_df is not None and not existing_df.empty:
        if date_col in existing_df.columns:
            dates = pd.to_datetime(existing_df[date_col], errors="coerce").dropna()
        elif existing_df.index.name == date_col or isinstance(existing_df.index, pd.DatetimeIndex):
            dates = pd.to_datetime(existing_df.index, errors="coerce").dropna()
        else:
            raise KeyError(f"Column or index '{date_col}' not found in existing_df")

        if len(dates) > 0:
            max_date = pd.Timestamp(dates.max()).normalize()
            if max_date.tzinfo is not None:
                max_date = max_date.tz_localize(None)
            start_ts = max_date - pd.Timedelta(days=lookback_days)

    if start_ts is None:
        if default_start is None:
            start_ts = end_ts - pd.Timedelta(days=lookback_days)
        else:
            start_ts = pd.Timestamp(default_start).normalize()

    if start_ts > end_ts:
        start_ts = end_ts

    return start_ts.strftime("%Y-%m-%d"), end_ts.strftime("%Y-%m-%d")
