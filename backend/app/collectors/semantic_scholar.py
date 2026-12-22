"""Semantic Scholar Academic Graph API collector."""

import asyncio
from collections.abc import Awaitable, Callable
from typing import Any

import httpx

from app.collectors.base import (
    AsyncRateLimiter,
    BaseCollector,
    CollectorPageResult,
    CollectorSearchParams,
    NormalizedPaper,
    request_with_retry,
)
from app.core.config import Settings, get_settings
from app.core.exceptions import ExternalAPIError
from app.core.logging import get_logger

logger = get_logger(__name__)

SEMANTIC_SCHOLAR_SEARCH_URL = "https://api.semanticscholar.org/graph/v1/paper/search"
SEMANTIC_SCHOLAR_FIELDS = (
    "paperId,externalIds,title,abstract,year,venue,authors,"
    "citationCount,url,isOpenAccess,openAccessPdf"
)
SEMANTIC_SCHOLAR_MAX_LIMIT = 100


class SemanticScholarCollector(BaseCollector):
    """Collector adapter for the Semantic Scholar Graph API."""

    source_name = "semantic_scholar"

    def __init__(
        self,
        settings: Settings | None = None,
        *,
        transport: httpx.AsyncBaseTransport | None = None,
        sleep_fn: Callable[[float], Awaitable[None]] = asyncio.sleep,
        base_url: str = SEMANTIC_SCHOLAR_SEARCH_URL,
    ) -> None:
        self.settings = settings or get_settings()
        self._transport = transport
        self._sleep_fn = sleep_fn
        self._base_url = base_url
        self._rate_limiter = AsyncRateLimiter(
            self.settings.semantic_scholar_min_interval_seconds,
            sleep_fn=sleep_fn,
        )

    def _build_request(
        self, params: CollectorSearchParams
    ) -> tuple[dict[str, Any], dict[str, str], int, int]:
        """Build Semantic Scholar query params, headers, effective limit, and offset."""
        limit = min(params.per_page, self.settings.semantic_scholar_page_max, SEMANTIC_SCHOLAR_MAX_LIMIT)
        offset = params.offset if params.offset is not None else (params.page - 1) * limit

        query_params: dict[str, Any] = {
            "query": params.query,
            "offset": offset,
            "limit": limit,
            "fields": SEMANTIC_SCHOLAR_FIELDS,
        }

        if params.year_from is not None and params.year_to is not None:
            query_params["year"] = f"{params.year_from}-{params.year_to}"
        elif params.year_from is not None:
            query_params["year"] = f"{params.year_from}-"
        elif params.year_to is not None:
            query_params["year"] = f"-{params.year_to}"

        headers: dict[str, str] = {}
        if self.settings.semantic_scholar_api_key:
            headers["x-api-key"] = self.settings.semantic_scholar_api_key

        return query_params, headers, limit, offset

    def _parse_paper(self, item: dict[str, Any]) -> NormalizedPaper | None:
        """Convert one Semantic Scholar paper JSON payload into a NormalizedPaper."""
        paper_id = item.get("paperId")
        title = item.get("title")
        if not isinstance(paper_id, str) or not paper_id.strip():
            return None
        if not isinstance(title, str) or not title.strip():
            return None

        external_ids = item.get("externalIds")
        doi = external_ids.get("DOI") if isinstance(external_ids, dict) else None

        authors: list[str] = []
        for author in item.get("authors") or []:
            if isinstance(author, dict):
                name = author.get("name")
                if isinstance(name, str) and name.strip():
                    authors.append(name.strip())

        open_access_pdf = item.get("openAccessPdf")
        pdf_url = (
            open_access_pdf.get("url")
            if isinstance(open_access_pdf, dict)
            else None
        )
        is_open_access = bool(item.get("isOpenAccess", False) or pdf_url)

        citation_count = item.get("citationCount")
        if not isinstance(citation_count, int):
            citation_count = None

        year = item.get("year")
        if not isinstance(year, int):
            year = None

        return NormalizedPaper.from_raw(
            title=title,
            source=self.source_name,
            source_paper_id=paper_id,
            authors=authors,
            abstract=item.get("abstract") if isinstance(item.get("abstract"), str) else None,
            doi=doi if isinstance(doi, str) else None,
            publication_year=year,
            venue=item.get("venue") if isinstance(item.get("venue"), str) else None,
            url=item.get("url") if isinstance(item.get("url"), str) else None,
            pdf_url=pdf_url if isinstance(pdf_url, str) else None,
            is_open_access=is_open_access,
            citation_count=citation_count,
            raw_metadata={
                "paperId": paper_id,
                "externalIds": external_ids if isinstance(external_ids, dict) else None,
                "citationCount": citation_count,
            },
        )

    async def fetch_page(self, params: CollectorSearchParams) -> CollectorPageResult:
        """Fetch one offset-paginated page of Semantic Scholar papers."""
        query_params, headers, limit, offset = self._build_request(params)

        async with httpx.AsyncClient(
            timeout=self.settings.collector_timeout_seconds,
            transport=self._transport,
        ) as client:
            response = await request_with_retry(
                client,
                source_name=self.source_name,
                method="GET",
                url=self._base_url,
                params=query_params,
                headers=headers or None,
                max_retries=self.settings.collector_max_retries,
                rate_limiter=self._rate_limiter,
                sleep_fn=self._sleep_fn,
            )

        try:
            payload = response.json()
        except ValueError as exc:
            raise ExternalAPIError("Semantic Scholar returned invalid JSON.") from exc

        raw_items = payload.get("data") if isinstance(payload.get("data"), list) else []
        items: list[NormalizedPaper] = []
        for raw_item in raw_items:
            if not isinstance(raw_item, dict):
                continue
            parsed = self._parse_paper(raw_item)
            if parsed is None:
                logger.warning("Skipping malformed Semantic Scholar paper missing paperId or title.")
                continue
            items.append(parsed)

        total_available = payload.get("total") if isinstance(payload.get("total"), int) else None
        raw_next = payload.get("next")
        next_offset: int | None = raw_next if isinstance(raw_next, int) else None

        if next_offset is None and total_available is not None and len(items) > 0:
            candidate = offset + len(raw_items)
            if candidate < total_available:
                next_offset = candidate

        has_more = next_offset is not None and len(items) > 0
        next_page = params.page + 1 if has_more else None

        return CollectorPageResult(
            source=self.source_name,
            items=items,
            total_available=total_available,
            page=params.page,
            per_page=limit,
            next_page=next_page,
            next_offset=next_offset if has_more else None,
            has_more=has_more,
        )
