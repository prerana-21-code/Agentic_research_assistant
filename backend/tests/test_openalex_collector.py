"""Offline unit tests for the OpenAlex collector using httpx.MockTransport."""

import asyncio

import httpx
import pytest

from app.collectors.base import CollectorSearchParams
from app.collectors.openalex import OpenAlexCollector, reconstruct_abstract
from app.core.config import Settings
from app.core.exceptions import CollectorConfigurationError


async def _no_sleep(_seconds: float) -> None:
    return None


def test_reconstruct_abstract_from_inverted_index() -> None:
    """OpenAlex abstract_inverted_index should reconstruct tokens in positional order."""
    inverted = {
        "Retrieval": [0],
        "augmented": [1],
        "generation": [2, 6],
        "improves": [3],
        "grounded": [4],
        "text": [5],
        "quality.": [7],
    }
    assert (
        reconstruct_abstract(inverted)
        == "Retrieval augmented generation improves grounded text generation quality."
    )
    assert reconstruct_abstract({}) is None
    assert reconstruct_abstract(None) is None


def test_openalex_page_pagination_and_metadata_extraction() -> None:
    """OpenAlexCollector should use per_page<=100, page pagination, and normalize works."""
    captured_params: dict[str, str] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured_params.update(dict(request.url.params))
        return httpx.Response(
            200,
            json={
                "meta": {"count": 150, "page": 1, "per_page": 2},
                "results": [
                    {
                        "id": "https://openalex.org/W2741809807",
                        "title": "Hybrid Retrieval in NLP",
                        "doi": "https://doi.org/10.1000/HYBRID.1",
                        "publication_year": 2023,
                        "cited_by_count": 37,
                        "authorships": [
                            {"author": {"display_name": "Alice Researcher"}},
                            {"author": {"display_name": "Bob Scholar"}},
                        ],
                        "primary_location": {
                            "landing_page_url": "https://example.org/paper1",
                            "source": {"display_name": "ACL"},
                        },
                        "open_access": {
                            "is_oa": True,
                            "oa_url": "https://example.org/paper1.pdf",
                        },
                        "best_oa_location": {
                            "pdf_url": "https://example.org/best-paper1.pdf",
                        },
                        "abstract_inverted_index": {
                            "We": [0],
                            "study": [1],
                            "hybrid": [2],
                            "search.": [3],
                        },
                    },
                    {
                        "id": "https://openalex.org/W999",
                        # Missing title should be skipped safely
                    },
                ],
            },
        )

    settings = Settings(openalex_email="research@example.org", openalex_api_key=None)
    collector = OpenAlexCollector(
        settings=settings,
        transport=httpx.MockTransport(handler),
        sleep_fn=_no_sleep,
    )
    result = asyncio.run(
        collector.fetch_page(
            CollectorSearchParams(
                query="hybrid retrieval",
                year_from=2020,
                year_to=2025,
                page=1,
                per_page=2,
            )
        )
    )

    assert captured_params["per_page"] == "2"
    assert captured_params["page"] == "1"
    assert captured_params["filter"] == "publication_year:2020-2025"
    assert captured_params["mailto"] == "research@example.org"
    assert "api_key" not in captured_params
    assert "cursor" not in captured_params

    assert len(result.items) == 1
    item = result.items[0]
    assert item.title == "Hybrid Retrieval in NLP"
    assert item.doi == "10.1000/hybrid.1"
    assert item.authors == ["Alice Researcher", "Bob Scholar"]
    assert item.venue == "ACL"
    assert item.pdf_url == "https://example.org/best-paper1.pdf"
    assert item.abstract == "We study hybrid search."
    assert item.sources[0].source == "openalex"
    assert item.sources[0].source_paper_id == "W2741809807"
    assert item.sources[0].citation_count == 37
    assert result.has_more is True
    assert result.next_page == 2


def test_openalex_cursor_requires_api_key_and_respects_10k_page_limit() -> None:
    """Cursor pagination without an API key and >10k page depth must raise actionable errors."""
    collector = OpenAlexCollector(
        settings=Settings(openalex_api_key=None),
        transport=httpx.MockTransport(lambda _r: httpx.Response(200, json={})),
        sleep_fn=_no_sleep,
    )

    with pytest.raises(CollectorConfigurationError, match="OPENALEX_API_KEY"):
        asyncio.run(
            collector.fetch_page(
                CollectorSearchParams(query="rag", cursor="*", per_page=25)
            )
        )

    with pytest.raises(CollectorConfigurationError, match="10,000"):
        asyncio.run(
            collector.fetch_page(
                CollectorSearchParams(query="rag", page=101, per_page=100)
            )
        )


def test_openalex_cursor_pagination_works_with_api_key() -> None:
    """When OPENALEX_API_KEY is configured, cursor pagination passes cursor and reads next_cursor."""
    captured_params: dict[str, str] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured_params.update(dict(request.url.params))
        return httpx.Response(
            200,
            json={
                "meta": {"count": 500, "next_cursor": "IlsxLCAyXQ=="},
                "results": [
                    {
                        "id": "https://openalex.org/W100",
                        "title": "Cursor Paginated Paper",
                        "publication_year": 2024,
                    }
                ],
            },
        )

    collector = OpenAlexCollector(
        settings=Settings(openalex_api_key="test-key-not-real"),
        transport=httpx.MockTransport(handler),
        sleep_fn=_no_sleep,
    )
    result = asyncio.run(
        collector.fetch_page(
            CollectorSearchParams(query="rag", cursor="*", per_page=100)
        )
    )

    assert captured_params["cursor"] == "*"
    assert captured_params["api_key"] == "test-key-not-real"
    assert captured_params["per_page"] == "100"
    assert result.has_more is True
    assert result.next_cursor == "IlsxLCAyXQ=="



def test_openalex_single_bound_year_filters_per_page_cap_and_invalid_json() -> None:
    """OpenAlexCollector should handle single-bound year filters, cap per_page, and reject bad JSON."""
    from app.core.exceptions import ExternalAPIError

    seen_filters: list[str] = []
    seen_per_page: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen_filters.append(request.url.params.get("filter", ""))
        seen_per_page.append(request.url.params.get("per_page", ""))
        return httpx.Response(200, json={"meta": {}, "results": []})

    collector = OpenAlexCollector(
        settings=Settings(openalex_per_page_max=20, openalex_min_interval_seconds=0.0),
        transport=httpx.MockTransport(handler),
        sleep_fn=_no_sleep,
    )

    res_from = asyncio.run(
        collector.fetch_page(CollectorSearchParams(query="rag", year_from=2022, per_page=100))
    )
    res_to = asyncio.run(
        collector.fetch_page(CollectorSearchParams(query="rag", year_to=2024, per_page=15))
    )

    assert seen_filters == [
        "from_publication_date:2022-01-01",
        "to_publication_date:2024-12-31",
    ]
    assert seen_per_page == ["20", "15"]
    assert res_from.has_more is False
    assert res_to.has_more is False

    bad_json_collector = OpenAlexCollector(
        settings=Settings(openalex_min_interval_seconds=0.0),
        transport=httpx.MockTransport(lambda _r: httpx.Response(200, text="not-json")),
        sleep_fn=_no_sleep,
    )
    with pytest.raises(ExternalAPIError, match="invalid JSON"):
        asyncio.run(bad_json_collector.fetch_page(CollectorSearchParams(query="rag")))


def test_reconstruct_abstract_ignores_invalid_positions() -> None:
    """Malformed negative or non-integer positions in inverted index should be ignored safely."""
    inverted = {
        "ignored": [-1, "bad"],
        "world": [1],
        "Hello": [0],
    }
    assert reconstruct_abstract(inverted) == "Hello world"
