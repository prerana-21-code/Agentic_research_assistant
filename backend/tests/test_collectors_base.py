"""Unit tests for collector base abstractions, normalization, rate limiting, and retries."""

import asyncio

import httpx
import pytest

from app.collectors.base import (
    AsyncRateLimiter,
    NormalizedPaper,
    parse_retry_after,
    request_with_retry,
)
from app.core.exceptions import ExternalAPIError


def test_normalized_paper_from_raw_normalizes_doi_and_title() -> None:
    """NormalizedPaper.from_raw should normalize DOI/title and isolate source provenance."""
    paper = NormalizedPaper.from_raw(
        title="  Hybrid Retrieval: BM25 + Dense! ",
        source="OpenAlex",
        source_paper_id="W12345",
        authors=["Alice", "Bob"],
        abstract="  Structured abstract text.  ",
        doi="https://doi.org/10.1145/1571941.1572114",
        publication_year=2024,
        citation_count=42,
    )

    assert paper.title == "Hybrid Retrieval: BM25 + Dense!"
    assert paper.normalized_title == "hybrid retrieval bm25 dense"
    assert paper.doi == "10.1145/1571941.1572114"
    assert paper.primary_source == "openalex"
    assert paper.primary_source_paper_id == "W12345"
    assert len(paper.sources) == 1
    assert paper.sources[0].citation_count == 42


def test_parse_retry_after_bounds() -> None:
    """parse_retry_after should clamp numeric delays and ignore invalid values."""
    assert parse_retry_after("2") == 2.0
    assert parse_retry_after("25", max_delay=10.0) == 10.0
    assert parse_retry_after("-3") == 0.0
    assert parse_retry_after(None) is None
    assert parse_retry_after("not-a-date") is None


def test_async_rate_limiter_enforces_spacing() -> None:
    """AsyncRateLimiter should sleep only for remaining interval between calls."""
    now = [100.0]
    sleeps: list[float] = []

    async def fake_sleep(seconds: float) -> None:
        sleeps.append(round(seconds, 3))
        now[0] += seconds

    limiter = AsyncRateLimiter(
        1.0,
        sleep_fn=fake_sleep,
        clock_fn=lambda: now[0],
    )

    async def run() -> None:
        await limiter.acquire()
        now[0] += 0.25
        await limiter.acquire()
        now[0] += 1.5
        await limiter.acquire()

    asyncio.run(run())
    assert sleeps == [0.75]


def test_request_with_retry_handles_429_and_exhaustion() -> None:
    """request_with_retry should honor Retry-After on 429 and raise ExternalAPIError on exhaustion."""
    attempts = {"count": 0}
    sleeps: list[float] = []

    async def fake_sleep(seconds: float) -> None:
        sleeps.append(seconds)

    def handler(_request: httpx.Request) -> httpx.Response:
        attempts["count"] += 1
        if attempts["count"] == 1:
            return httpx.Response(429, headers={"Retry-After": "1.5"})
        return httpx.Response(200, json={"ok": True})

    async def run_success() -> dict:
        transport = httpx.MockTransport(handler)
        async with httpx.AsyncClient(transport=transport) as client:
            resp = await request_with_retry(
                client,
                source_name="test_api",
                method="GET",
                url="https://example.test/works",
                max_retries=2,
                sleep_fn=fake_sleep,
            )
            return resp.json()

    assert asyncio.run(run_success()) == {"ok": True}
    assert attempts["count"] == 2
    assert sleeps == [1.5]

    def timeout_handler(_request: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("timed out")

    async def run_timeout() -> None:
        transport = httpx.MockTransport(timeout_handler)
        async with httpx.AsyncClient(transport=transport) as client:
            await request_with_retry(
                client,
                source_name="test_api",
                method="GET",
                url="https://example.test/works",
                max_retries=1,
                base_backoff=0.01,
                sleep_fn=fake_sleep,
            )

    with pytest.raises(ExternalAPIError):
        asyncio.run(run_timeout())



def test_request_with_retry_does_not_retry_non_retryable_4xx() -> None:
    """Non-retryable 4xx responses (e.g. 403) should fail immediately without retries."""
    attempts = {"count": 0}
    sleeps: list[float] = []

    async def fake_sleep(seconds: float) -> None:
        sleeps.append(seconds)

    def handler(_request: httpx.Request) -> httpx.Response:
        attempts["count"] += 1
        return httpx.Response(403, json={"message": "forbidden"})

    async def run() -> None:
        transport = httpx.MockTransport(handler)
        async with httpx.AsyncClient(transport=transport) as client:
            await request_with_retry(
                client,
                source_name="test_api",
                method="GET",
                url="https://example.test/works",
                max_retries=3,
                sleep_fn=fake_sleep,
            )

    with pytest.raises(ExternalAPIError, match="HTTP 403"):
        asyncio.run(run())

    assert attempts["count"] == 1
    assert sleeps == []


def test_setup_logging_suppresses_httpx_info_url_logging() -> None:
    """setup_logging must silence httpx/httpcore INFO logs so query-param API keys never log."""
    import logging

    from app.core.logging import setup_logging

    setup_logging("INFO")
    assert logging.getLogger("httpx").level >= logging.WARNING
    assert logging.getLogger("httpcore").level >= logging.WARNING
