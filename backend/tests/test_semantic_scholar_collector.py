"""Offline unit tests for the Semantic Scholar collector using httpx.MockTransport."""

import asyncio

import httpx

from app.collectors.base import CollectorSearchParams
from app.collectors.semantic_scholar import SemanticScholarCollector
from app.core.config import Settings


async def _no_sleep(_seconds: float) -> None:
    return None


def test_semantic_scholar_offset_pagination_and_metadata() -> None:
    """SemanticScholarCollector should extract requested fields and offset pagination."""
    captured_params: dict[str, str] = {}
    captured_headers: dict[str, str] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured_params.update(dict(request.url.params))
        captured_headers.update(dict(request.headers))
        return httpx.Response(
            200,
            json={
                "total": 50,
                "offset": 10,
                "next": 20,
                "data": [
                    {
                        "paperId": "s2-abc-123",
                        "externalIds": {"DOI": "10.5555/S2.2024"},
                        "title": "Agentic RAG Workflows",
                        "abstract": "Multi-agent retrieval survey.",
                        "year": 2024,
                        "venue": "NeurIPS",
                        "authors": [{"name": "Jane Doe"}],
                        "citationCount": 19,
                        "url": "https://www.semanticscholar.org/paper/s2-abc-123",
                        "isOpenAccess": True,
                        "openAccessPdf": {"url": "https://arxiv.org/pdf/2401.00001.pdf"},
                    }
                ],
            },
        )

    collector = SemanticScholarCollector(
        settings=Settings(semantic_scholar_api_key=None, semantic_scholar_min_interval_seconds=0.0),
        transport=httpx.MockTransport(handler),
        sleep_fn=_no_sleep,
    )
    result = asyncio.run(
        collector.fetch_page(
            CollectorSearchParams(
                query="agentic rag",
                year_from=2022,
                year_to=2025,
                page=2,
                per_page=10,
            )
        )
    )

    assert captured_params["offset"] == "10"
    assert captured_params["limit"] == "10"
    assert captured_params["year"] == "2022-2025"
    assert "citationCount" in captured_params["fields"]
    assert "x-api-key" not in captured_headers

    assert len(result.items) == 1
    paper = result.items[0]
    assert paper.doi == "10.5555/s2.2024"
    assert paper.pdf_url == "https://arxiv.org/pdf/2401.00001.pdf"
    assert paper.is_open_access is True
    assert paper.sources[0].source == "semantic_scholar"
    assert paper.sources[0].source_paper_id == "s2-abc-123"
    assert paper.sources[0].citation_count == 19
    assert result.next_offset == 20
    assert result.has_more is True


def test_semantic_scholar_rate_limit_retry_after() -> None:
    """SemanticScholarCollector should retry HTTP 429 using Retry-After without real keys."""
    calls = {"count": 0}
    sleeps: list[float] = []

    async def record_sleep(seconds: float) -> None:
        sleeps.append(seconds)

    def handler(request: httpx.Request) -> httpx.Response:
        calls["count"] += 1
        if calls["count"] == 1:
            return httpx.Response(429, headers={"Retry-After": "2"})
        assert request.headers.get("x-api-key") == "optional-test-key"
        return httpx.Response(
            200,
            json={
                "total": 1,
                "offset": 0,
                "data": [
                    {
                        "paperId": "s2-retry-1",
                        "title": "Rate Limited Paper",
                        "citationCount": 4,
                    }
                ],
            },
        )

    collector = SemanticScholarCollector(
        settings=Settings(
            semantic_scholar_api_key="optional-test-key",
            semantic_scholar_min_interval_seconds=0.0,
            collector_max_retries=2,
        ),
        transport=httpx.MockTransport(handler),
        sleep_fn=record_sleep,
    )
    result = asyncio.run(
        collector.fetch_page(CollectorSearchParams(query="rate limit", per_page=5))
    )

    assert calls["count"] == 2
    assert sleeps == [2.0]
    assert len(result.items) == 1
    assert result.items[0].sources[0].citation_count == 4
    assert result.has_more is False



def test_semantic_scholar_year_bounds_total_fallback_malformed_items_and_bad_json() -> None:
    """SemanticScholarCollector should format single-bound years, skip bad items, and fallback on total."""
    import pytest

    from app.core.exceptions import ExternalAPIError

    seen_years: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen_years.append(request.url.params.get("year", ""))
        return httpx.Response(
            200,
            json={
                "total": 10,
                "offset": 0,
                "data": [
                    {"paperId": "valid-1", "title": "Valid Paper", "citationCount": 2},
                    {"paperId": "", "title": "Missing ID"},
                    {"paperId": "no-title", "title": "   "},
                ],
            },
        )

    collector = SemanticScholarCollector(
        settings=Settings(semantic_scholar_min_interval_seconds=0.0),
        transport=httpx.MockTransport(handler),
        sleep_fn=_no_sleep,
    )

    res_from = asyncio.run(
        collector.fetch_page(CollectorSearchParams(query="rag", year_from=2021, per_page=3))
    )
    res_to = asyncio.run(
        collector.fetch_page(CollectorSearchParams(query="rag", year_to=2025, per_page=3))
    )

    assert seen_years == ["2021-", "-2025"]
    assert len(res_from.items) == 1
    assert res_from.next_offset == 3
    assert res_from.has_more is True
    assert res_to.has_more is True

    bad_json = SemanticScholarCollector(
        settings=Settings(semantic_scholar_min_interval_seconds=0.0),
        transport=httpx.MockTransport(lambda _r: httpx.Response(200, text="{broken")),
        sleep_fn=_no_sleep,
    )
    with pytest.raises(ExternalAPIError, match="invalid JSON"):
        asyncio.run(bad_json.fetch_page(CollectorSearchParams(query="rag")))
