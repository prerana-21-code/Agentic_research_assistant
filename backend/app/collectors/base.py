"""Shared collector interfaces, normalized DTOs, rate limiting, and HTTP retry utilities."""

from abc import ABC, abstractmethod
import asyncio
from collections.abc import Awaitable, Callable
from email.utils import parsedate_to_datetime
import random
import time
from typing import Any

import httpx
from pydantic import BaseModel, Field, field_validator

from app.core.exceptions import ExternalAPIError
from app.core.logging import get_logger
from app.database.repositories.paper_repo import normalize_doi, normalize_title

logger = get_logger(__name__)

RETRYABLE_STATUS_CODES = {429, 500, 502, 503, 504}


class SourceMetadataRecord(BaseModel):
    """Source-specific identifier, links, and independent citation count."""

    source: str
    source_paper_id: str
    source_url: str | None = None
    source_pdf_url: str | None = None
    citation_count: int | None = None
    raw_metadata: dict[str, Any] | None = None


class NormalizedPaper(BaseModel):
    """Common canonical representation produced by all academic paper collectors.

    Citation counts remain stored independently inside ``sources`` rather than
    being merged into a single number on the canonical record.
    """

    title: str
    normalized_title: str
    authors: list[str] = Field(default_factory=list)
    abstract: str | None = None
    doi: str | None = None
    publication_year: int | None = None
    venue: str | None = None
    primary_source: str
    primary_source_paper_id: str | None = None
    url: str | None = None
    pdf_url: str | None = None
    is_open_access: bool = False
    sources: list[SourceMetadataRecord] = Field(default_factory=list)

    @classmethod
    def from_raw(
        cls,
        *,
        title: str,
        source: str,
        source_paper_id: str,
        authors: list[str] | None = None,
        abstract: str | None = None,
        doi: str | None = None,
        publication_year: int | None = None,
        venue: str | None = None,
        url: str | None = None,
        pdf_url: str | None = None,
        is_open_access: bool = False,
        citation_count: int | None = None,
        raw_metadata: dict[str, Any] | None = None,
    ) -> "NormalizedPaper":
        """Build a NormalizedPaper with normalized DOI, title, and initial source record."""
        clean_title = title.strip()
        clean_source = source.strip().lower()
        clean_external_id = source_paper_id.strip()
        clean_doi = normalize_doi(doi)

        source_record = SourceMetadataRecord(
            source=clean_source,
            source_paper_id=clean_external_id,
            source_url=url,
            source_pdf_url=pdf_url,
            citation_count=citation_count,
            raw_metadata=raw_metadata,
        )
        return cls(
            title=clean_title,
            normalized_title=normalize_title(clean_title),
            authors=authors or [],
            abstract=abstract.strip() if abstract and abstract.strip() else None,
            doi=clean_doi,
            publication_year=publication_year,
            venue=venue.strip() if venue and venue.strip() else None,
            primary_source=clean_source,
            primary_source_paper_id=clean_external_id,
            url=url,
            pdf_url=pdf_url,
            is_open_access=is_open_access,
            sources=[source_record],
        )


class CollectorSearchParams(BaseModel):
    """Input query and pagination parameters passed to a collector."""

    query: str = Field(..., min_length=1, max_length=500)
    year_from: int | None = Field(default=None, ge=1800, le=2100)
    year_to: int | None = Field(default=None, ge=1800, le=2100)
    page: int = Field(default=1, ge=1)
    per_page: int = Field(default=25, ge=1, le=100)
    offset: int | None = Field(default=None, ge=0)
    cursor: str | None = None

    @field_validator("query")
    @classmethod
    def clean_query(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("Search query cannot be blank.")
        return cleaned


class CollectorPageResult(BaseModel):
    """Standardized single-page response returned by a collector."""

    source: str
    items: list[NormalizedPaper] = Field(default_factory=list)
    total_available: int | None = None
    page: int = 1
    per_page: int = 25
    next_page: int | None = None
    next_offset: int | None = None
    next_cursor: str | None = None
    has_more: bool = False


class AsyncRateLimiter:
    """Async interval rate limiter enforcing minimum spacing between API requests."""

    def __init__(
        self,
        min_interval_seconds: float,
        *,
        sleep_fn: Callable[[float], Awaitable[None]] = asyncio.sleep,
        clock_fn: Callable[[], float] = time.monotonic,
    ) -> None:
        self.min_interval_seconds = max(0.0, min_interval_seconds)
        self._sleep_fn = sleep_fn
        self._clock_fn = clock_fn
        self._lock = asyncio.Lock()
        self._last_request_at: float | None = None

    async def acquire(self) -> None:
        """Wait if necessary so consecutive requests respect min_interval_seconds."""
        if self.min_interval_seconds <= 0:
            return
        async with self._lock:
            now = self._clock_fn()
            if self._last_request_at is not None:
                elapsed = now - self._last_request_at
                remaining = self.min_interval_seconds - elapsed
                if remaining > 0:
                    await self._sleep_fn(remaining)
            self._last_request_at = self._clock_fn()


def parse_retry_after(header_value: str | None, *, max_delay: float = 10.0) -> float | None:
    """Parse HTTP Retry-After header (seconds or HTTP-date) bounded by max_delay."""
    if not header_value:
        return None
    stripped = header_value.strip()
    if not stripped:
        return None
    try:
        seconds = float(stripped)
        return max(0.0, min(seconds, max_delay))
    except ValueError:
        pass

    try:
        target_dt = parsedate_to_datetime(stripped)
        delay = target_dt.timestamp() - time.time()
        return max(0.0, min(delay, max_delay))
    except (TypeError, ValueError):
        return None


async def request_with_retry(
    client: httpx.AsyncClient,
    *,
    source_name: str,
    method: str,
    url: str,
    params: dict[str, Any] | None = None,
    headers: dict[str, str] | None = None,
    max_retries: int = 3,
    rate_limiter: AsyncRateLimiter | None = None,
    base_backoff: float = 0.5,
    max_retry_delay: float = 10.0,
    sleep_fn: Callable[[float], Awaitable[None]] = asyncio.sleep,
) -> httpx.Response:
    """Execute an HTTP request with rate limiting, Retry-After, and bounded retries."""
    attempt = 0
    while True:
        if rate_limiter is not None:
            await rate_limiter.acquire()

        try:
            response = await client.request(method, url, params=params, headers=headers)
        except (httpx.TimeoutException, httpx.TransportError) as exc:
            if attempt >= max_retries:
                raise ExternalAPIError(
                    f"{source_name} request failed after {attempt + 1} attempts: {type(exc).__name__}"
                ) from exc
            delay = min(base_backoff * (2**attempt) + random.uniform(0.0, 0.2), max_retry_delay)
            logger.warning(
                "%s transport error (%s), retrying in %.2fs (attempt %d/%d)",
                source_name,
                type(exc).__name__,
                delay,
                attempt + 1,
                max_retries,
            )
            await sleep_fn(delay)
            attempt += 1
            continue

        if response.status_code in RETRYABLE_STATUS_CODES and attempt < max_retries:
            retry_after = parse_retry_after(
                response.headers.get("Retry-After"),
                max_delay=max_retry_delay,
            )
            delay = (
                retry_after
                if retry_after is not None
                else min(base_backoff * (2**attempt) + random.uniform(0.0, 0.2), max_retry_delay)
            )
            logger.warning(
                "%s returned HTTP %d, retrying in %.2fs (attempt %d/%d)",
                source_name,
                response.status_code,
                delay,
                attempt + 1,
                max_retries,
            )
            await sleep_fn(delay)
            attempt += 1
            continue

        if response.status_code >= 400:
            raise ExternalAPIError(
                f"{source_name} returned HTTP {response.status_code}.",
                status_code=502,
            )

        return response


class BaseCollector(ABC):
    """Abstract base class for academic paper API adapters."""

    source_name: str

    @abstractmethod
    async def fetch_page(self, params: CollectorSearchParams) -> CollectorPageResult:
        """Fetch a single page of academic works and normalize them."""
