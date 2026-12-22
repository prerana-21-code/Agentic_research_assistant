"""OpenAlex academic paper collector with abstract reconstruction and pagination."""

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
from app.core.exceptions import CollectorConfigurationError, ExternalAPIError
from app.core.logging import get_logger

logger = get_logger(__name__)

OPENALEX_WORKS_URL = "https://api.openalex.org/works"
OPENALEX_MAX_PAGE_RESULTS = 10_000
OPENALEX_MAX_PER_PAGE = 100


def reconstruct_abstract(inverted_index: dict[str, list[int]] | None) -> str | None:
    """Reconstruct plain text from an OpenAlex abstract_inverted_index mapping."""
    if not inverted_index or not isinstance(inverted_index, dict):
        return None

    positioned_tokens: list[tuple[int, str]] = []
    for token, positions in inverted_index.items():
        if not isinstance(token, str) or not isinstance(positions, list):
            continue
        for pos in positions:
            if isinstance(pos, int) and pos >= 0:
                positioned_tokens.append((pos, token))

    if not positioned_tokens:
        return None

    positioned_tokens.sort(key=lambda pair: pair[0])
    reconstructed = " ".join(token for _, token in positioned_tokens).strip()
    return reconstructed or None


class OpenAlexCollector(BaseCollector):
    """Collector adapter for the OpenAlex Works REST API."""

    source_name = "openalex"

    def __init__(
        self,
        settings: Settings | None = None,
        *,
        transport: httpx.AsyncBaseTransport | None = None,
        sleep_fn: Callable[[float], Awaitable[None]] = asyncio.sleep,
        base_url: str = OPENALEX_WORKS_URL,
    ) -> None:
        self.settings = settings or get_settings()
        self._transport = transport
        self._sleep_fn = sleep_fn
        self._base_url = base_url
        self._rate_limiter = AsyncRateLimiter(
            self.settings.openalex_min_interval_seconds,
            sleep_fn=sleep_fn,
        )

    def _build_query_params(self, params: CollectorSearchParams) -> tuple[dict[str, Any], int]:
        """Build OpenAlex query parameters, enforcing per_page<=100 and cursor auth rules."""
        per_page = min(params.per_page, self.settings.openalex_per_page_max, OPENALEX_MAX_PER_PAGE)

        if params.cursor is not None and not self.settings.openalex_api_key:
            raise CollectorConfigurationError(
                "OpenAlex cursor pagination requires OPENALEX_API_KEY. "
                "Omit cursor to use standard page pagination within the 10,000-result limit."
            )

        if params.cursor is None and params.page * per_page > OPENALEX_MAX_PAGE_RESULTS:
            raise CollectorConfigurationError(
                f"OpenAlex page pagination is limited to {OPENALEX_MAX_PAGE_RESULTS} results "
                f"(requested page {params.page} * per_page {per_page} = {params.page * per_page}). "
                "Configure OPENALEX_API_KEY to use cursor pagination beyond 10,000 results."
            )

        query_params: dict[str, Any] = {
            "search": params.query,
            "per_page": per_page,
        }
        if params.cursor is not None:
            query_params["cursor"] = params.cursor
        else:
            query_params["page"] = params.page

        filters: list[str] = []
        if params.year_from is not None and params.year_to is not None:
            filters.append(f"publication_year:{params.year_from}-{params.year_to}")
        elif params.year_from is not None:
            filters.append(f"from_publication_date:{params.year_from}-01-01")
        elif params.year_to is not None:
            filters.append(f"to_publication_date:{params.year_to}-12-31")
        if filters:
            query_params["filter"] = ",".join(filters)

        if self.settings.openalex_email:
            query_params["mailto"] = self.settings.openalex_email
        if self.settings.openalex_api_key:
            query_params["api_key"] = self.settings.openalex_api_key

        return query_params, per_page

    def _parse_work(self, work: dict[str, Any]) -> NormalizedPaper | None:
        """Convert one raw OpenAlex work JSON object into a NormalizedPaper."""
        raw_title = work.get("title") or work.get("display_name")
        raw_id = work.get("id")
        if not isinstance(raw_title, str) or not raw_title.strip():
            return None
        if not isinstance(raw_id, str) or not raw_id.strip():
            return None

        short_id = raw_id.strip().rstrip("/").rsplit("/", 1)[-1]

        authors: list[str] = []
        for authorship in work.get("authorships") or []:
            if not isinstance(authorship, dict):
                continue
            author_obj = authorship.get("author") or {}
            name = author_obj.get("display_name") if isinstance(author_obj, dict) else None
            if isinstance(name, str) and name.strip():
                authors.append(name.strip())

        primary_location = work.get("primary_location") or {}
        if not isinstance(primary_location, dict):
            primary_location = {}
        source_obj = primary_location.get("source") or {}
        venue = (
            source_obj.get("display_name")
            if isinstance(source_obj, dict)
            else None
        )

        best_oa_location = work.get("best_oa_location") or {}
        if not isinstance(best_oa_location, dict):
            best_oa_location = {}
        open_access_obj = work.get("open_access") or {}
        if not isinstance(open_access_obj, dict):
            open_access_obj = {}

        is_open_access = bool(open_access_obj.get("is_oa", False))
        pdf_url = (
            best_oa_location.get("pdf_url")
            or primary_location.get("pdf_url")
            or (open_access_obj.get("oa_url") if is_open_access else None)
        )
        landing_url = primary_location.get("landing_page_url") or raw_id

        abstract = reconstruct_abstract(work.get("abstract_inverted_index"))
        if abstract is None and isinstance(work.get("abstract"), str):
            abstract = work.get("abstract")

        citation_count = work.get("cited_by_count")
        if not isinstance(citation_count, int):
            citation_count = None

        publication_year = work.get("publication_year")
        if not isinstance(publication_year, int):
            publication_year = None

        return NormalizedPaper.from_raw(
            title=raw_title,
            source=self.source_name,
            source_paper_id=short_id,
            authors=authors,
            abstract=abstract,
            doi=work.get("doi"),
            publication_year=publication_year,
            venue=venue,
            url=landing_url,
            pdf_url=pdf_url,
            is_open_access=is_open_access,
            citation_count=citation_count,
            raw_metadata={
                "openalex_id": raw_id,
                "type": work.get("type"),
                "cited_by_count": citation_count,
            },
        )

    async def fetch_page(self, params: CollectorSearchParams) -> CollectorPageResult:
        """Fetch one page of OpenAlex works using page or authenticated cursor mode."""
        query_params, per_page = self._build_query_params(params)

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
                max_retries=self.settings.collector_max_retries,
                rate_limiter=self._rate_limiter,
                sleep_fn=self._sleep_fn,
            )

        try:
            payload = response.json()
        except ValueError as exc:
            raise ExternalAPIError("OpenAlex returned invalid JSON.") from exc

        meta = payload.get("meta") if isinstance(payload.get("meta"), dict) else {}
        raw_results = payload.get("results") if isinstance(payload.get("results"), list) else []

        items: list[NormalizedPaper] = []
        for raw_work in raw_results:
            if not isinstance(raw_work, dict):
                continue
            parsed = self._parse_work(raw_work)
            if parsed is None:
                logger.warning("Skipping malformed OpenAlex work missing id or title.")
                continue
            items.append(parsed)

        total_available = meta.get("count") if isinstance(meta.get("count"), int) else None

        if params.cursor is not None:
            next_cursor = meta.get("next_cursor")
            has_more = bool(next_cursor and len(items) > 0)
            return CollectorPageResult(
                source=self.source_name,
                items=items,
                total_available=total_available,
                page=params.page,
                per_page=per_page,
                next_cursor=next_cursor if has_more else None,
                has_more=has_more,
            )

        if total_available is not None:
            effective_cap = min(total_available, OPENALEX_MAX_PAGE_RESULTS)
            has_more = (params.page * per_page) < effective_cap and len(items) > 0
        else:
            has_more = len(raw_results) == per_page and ((params.page + 1) * per_page) <= OPENALEX_MAX_PAGE_RESULTS

        next_page = params.page + 1 if has_more else None
        return CollectorPageResult(
            source=self.source_name,
            items=items,
            total_available=total_available,
            page=params.page,
            per_page=per_page,
            next_page=next_page,
            has_more=has_more,
        )
