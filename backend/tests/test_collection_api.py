"""Integration tests for Phase 3 PaperCollectionService and search/collect API endpoints."""

from collections.abc import Generator
from pathlib import Path

from fastapi.testclient import TestClient
import httpx
import pytest

from app.api.deps import get_paper_collection_service
from app.collectors.openalex import OpenAlexCollector
from app.collectors.semantic_scholar import SemanticScholarCollector
from app.collectors.service import PaperCollectionService
from app.core.config import Settings, get_settings
from app.main import create_app


async def _no_sleep(_seconds: float) -> None:
    return None


def _make_oa_work(work_id: str, title: str, doi: str | None, citations: int) -> dict:
    return {
        "id": f"https://openalex.org/{work_id}",
        "title": title,
        "doi": f"https://doi.org/{doi}" if doi else None,
        "publication_year": 2024,
        "cited_by_count": citations,
        "authorships": [{"author": {"display_name": "OpenAlex Author"}}],
        "open_access": {"is_oa": True, "oa_url": f"https://oa.test/{work_id}.pdf"},
        "abstract_inverted_index": {"Abstract": [0], "for": [1], title.split()[0]: [2]},
    }


def _make_s2_paper(paper_id: str, title: str, doi: str | None, citations: int) -> dict:
    return {
        "paperId": paper_id,
        "externalIds": {"DOI": doi} if doi else {},
        "title": title,
        "abstract": f"S2 abstract for {title}",
        "year": 2024,
        "venue": "ACL",
        "authors": [{"name": "S2 Author"}],
        "citationCount": citations,
        "url": f"https://s2.test/{paper_id}",
        "isOpenAccess": True,
        "openAccessPdf": {"url": f"https://s2.test/{paper_id}.pdf"},
    }


@pytest.fixture()
def build_mocked_client(tmp_path: Path):
    """Factory fixture returning a TestClient wired with custom MockTransport handlers."""
    created_clients: list[TestClient] = []

    def _factory(
        oa_handler,
        s2_handler,
        *,
        settings_override: Settings | None = None,
    ) -> TestClient:
        settings = settings_override or Settings(
            data_dir=tmp_path / "data",
            openalex_min_interval_seconds=0.0,
            semantic_scholar_min_interval_seconds=0.0,
            collector_max_retries=0,
            openalex_per_page_max=2,
            semantic_scholar_page_max=2,
        )
        oa_collector = OpenAlexCollector(
            settings=settings,
            transport=httpx.MockTransport(oa_handler),
            sleep_fn=_no_sleep,
        )
        s2_collector = SemanticScholarCollector(
            settings=settings,
            transport=httpx.MockTransport(s2_handler),
            sleep_fn=_no_sleep,
        )
        service = PaperCollectionService(
            settings=settings,
            collectors={"openalex": oa_collector, "semantic_scholar": s2_collector},
        )

        app = create_app(settings_override=settings)
        app.dependency_overrides[get_settings] = lambda: settings
        app.dependency_overrides[get_paper_collection_service] = lambda: service

        test_client = TestClient(app)
        test_client.__enter__()
        created_clients.append(test_client)
        return test_client

    yield _factory

    for c in created_clients:
        c.__exit__(None, None, None)


def test_preview_search_makes_no_database_changes(build_mocked_client) -> None:
    """POST /api/v1/papers/search should deduplicate preview items without writing to SQLite."""
    oa_handler = lambda _req: httpx.Response(
        200,
        json={
            "meta": {"count": 1},
            "results": [_make_oa_work("W1", "Shared RAG Paper", "10.1000/rag", 40)],
        },
    )
    s2_handler = lambda _req: httpx.Response(
        200,
        json={
            "total": 2,
            "offset": 0,
            "data": [
                _make_s2_paper("S1", "Shared RAG Paper", "10.1000/rag", 65),
                _make_s2_paper("S2", "Unique S2 Paper", None, 12),
            ],
        },
    )

    client = build_mocked_client(oa_handler, s2_handler)
    project_id = client.post(
        "/api/v1/projects",
        json={"name": "Preview Test", "research_topic": "RAG"},
    ).json()["id"]

    resp = client.post(
        "/api/v1/papers/search",
        json={"query": "rag", "page": 1, "per_page": 2},
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["total_raw"] == 3
    assert body["total_deduplicated"] == 2
    assert body["duplicates_merged"] == 1
    assert body["partial_failure"] is False

    merged_citations = {s["source"]: s["citation_count"] for s in body["papers"][0]["sources"]}
    assert merged_citations == {"openalex": 40, "semantic_scholar": 65}

    # Confirm zero DB changes in catalog or project search history.
    assert client.get("/api/v1/papers").json()["total"] == 0
    assert client.get(f"/api/v1/projects/{project_id}/search-history").json() == []


def test_project_collect_auto_pagination_defaults_is_selected_false_and_preserves_selections(
    build_mocked_client,
) -> None:
    """Collection auto-paginates, saves PaperSources, defaults is_selected=False, and keeps choices."""
    oa_pages_seen: list[str] = []
    s2_offsets_seen: list[str] = []

    def oa_handler(request: httpx.Request) -> httpx.Response:
        page = request.url.params.get("page", "1")
        oa_pages_seen.append(page)
        if page == "1":
            return httpx.Response(
                200,
                json={
                    "meta": {"count": 5},
                    "results": [
                        _make_oa_work("W1", "Paper One", "10.1000/one", 10),
                        _make_oa_work("W2", "Paper Two", "10.1000/two", 20),
                    ],
                },
            )
        return httpx.Response(
            200,
            json={
                "meta": {"count": 5},
                "results": [
                    _make_oa_work("W3", "Paper Three", "10.1000/three", 30),
                ],
            },
        )

    def s2_handler(request: httpx.Request) -> httpx.Response:
        offset = request.url.params.get("offset", "0")
        s2_offsets_seen.append(offset)
        if offset == "0":
            return httpx.Response(
                200,
                json={
                    "total": 4,
                    "offset": 0,
                    "next": 2,
                    "data": [
                        _make_s2_paper("S1", "Paper One", "10.1000/one", 18),
                        _make_s2_paper("S2", "Paper Four", "10.1000/four", 22),
                    ],
                },
            )
        return httpx.Response(
            200,
            json={
                "total": 4,
                "offset": 2,
                "data": [
                    _make_s2_paper("S3", "Paper Five", "10.1000/five", 5),
                ],
            },
        )

    client = build_mocked_client(oa_handler, s2_handler)
    project_id = client.post(
        "/api/v1/projects",
        json={
            "name": "Auto Pagination Project",
            "research_topic": "Hybrid RAG",
            "max_papers": 3,
        },
    ).json()["id"]

    collect_resp = client.post(f"/api/v1/projects/{project_id}/collect", json={})
    assert collect_resp.status_code == 200
    data = collect_resp.json()

    assert oa_pages_seen == ["1", "2"]
    assert s2_offsets_seen == ["0", "2"]
    assert data["max_papers_per_source"] == 3
    assert data["total_fetched"] == 6
    assert data["unique_papers_count"] == 5  # Paper One merged across OA + S2
    assert data["duplicates_merged"] == 1
    assert data["newly_created_papers"] == 5
    assert data["newly_linked_to_project"] == 5
    assert data["partial_failure"] is False

    # Newly associated papers must default to is_selected=False.
    assert all(
        item["project_paper"]["is_selected"] is False
        for item in data["collected_papers"]
    )

    # Paper One should hold both OpenAlex and Semantic Scholar PaperSources independently.
    paper_one = next(
        item["project_paper"]["paper"]
        for item in data["collected_papers"]
        if item["project_paper"]["paper"]["doi"] == "10.1000/one"
    )
    assert {s["source"]: s["citation_count"] for s in paper_one["sources"]} == {
        "openalex": 10,
        "semantic_scholar": 18,
    }

    # SearchHistory was persisted.
    history = client.get(f"/api/v1/projects/{project_id}/search-history").json()
    assert len(history) == 1
    assert history[0]["results_count"] == 5

    # User selects Paper One -> re-running collection must preserve is_selected=True.
    client.patch(
        f"/api/v1/projects/{project_id}/papers/{paper_one['id']}",
        json={"is_selected": True},
    )
    repeat_resp = client.post(f"/api/v1/projects/{project_id}/collect", json={})
    assert repeat_resp.status_code == 200
    repeat_data = repeat_resp.json()
    assert repeat_data["newly_linked_to_project"] == 0

    project_papers = client.get(f"/api/v1/projects/{project_id}/papers").json()
    by_id = {p["paper_id"]: p["is_selected"] for p in project_papers}
    assert by_id[paper_one["id"]] is True
    assert sum(1 for val in by_id.values() if val is True) == 1


def test_partial_and_total_source_failures_and_error_sanitization(
    build_mocked_client, tmp_path: Path
) -> None:
    """Partial failures preserve healthy results; total failure returns 502 without leaking keys."""
    oa_ok = lambda _req: httpx.Response(
        200,
        json={
            "meta": {"count": 1},
            "results": [_make_oa_work("W10", "Resilient Paper", "10.1000/resilient", 9)],
        },
    )
    s2_fail = lambda _req: httpx.Response(503, json={"error": "unavailable"})

    partial_client = build_mocked_client(oa_ok, s2_fail)
    project_id = partial_client.post(
        "/api/v1/projects",
        json={"name": "Partial Failure Project", "research_topic": "RAG"},
    ).json()["id"]

    partial_resp = partial_client.post(f"/api/v1/projects/{project_id}/collect", json={})
    assert partial_resp.status_code == 200
    partial_data = partial_resp.json()
    assert partial_data["partial_failure"] is True
    assert partial_data["unique_papers_count"] == 1
    statuses = {s["source"]: s for s in partial_data["source_statuses"]}
    assert statuses["openalex"]["ok"] is True
    assert statuses["semantic_scholar"]["ok"] is False
    assert statuses["semantic_scholar"]["error"] is not None

    # Total failure + secret redaction check
    secret_settings = Settings(
        data_dir=tmp_path / "data_secret",
        openalex_api_key="super-secret-oa-key",
        semantic_scholar_api_key="super-secret-s2-key",
        collector_max_retries=0,
        openalex_min_interval_seconds=0.0,
        semantic_scholar_min_interval_seconds=0.0,
    )

    def leaky_error_handler(_req: httpx.Request) -> httpx.Response:
        return httpx.Response(500)

    total_fail_client = build_mocked_client(
        leaky_error_handler,
        leaky_error_handler,
        settings_override=secret_settings,
    )
    fail_project_id = total_fail_client.post(
        "/api/v1/projects",
        json={"name": "Total Failure", "research_topic": "RAG"},
    ).json()["id"]

    fail_resp = total_fail_client.post(f"/api/v1/projects/{fail_project_id}/collect", json={})
    assert fail_resp.status_code == 502
    assert "super-secret-oa-key" not in fail_resp.text
    assert "super-secret-s2-key" not in fail_resp.text


def test_invalid_project_and_cursor_without_key_errors(build_mocked_client) -> None:
    """Missing project returns 404; cursor search without OPENALEX_API_KEY returns 400."""
    ok_empty = lambda _req: httpx.Response(200, json={"meta": {"count": 0}, "results": [], "data": []})
    client = build_mocked_client(ok_empty, ok_empty)

    missing_proj = client.post("/api/v1/projects/99999/collect", json={})
    assert missing_proj.status_code == 404

    cursor_err = client.post(
        "/api/v1/papers/search",
        json={"query": "rag", "sources": ["openalex"], "cursor": "*"},
    )
    assert cursor_err.status_code == 400
    assert "OPENALEX_API_KEY" in cursor_err.json()["detail"]



def test_pagination_max_pages_cap_and_mid_pagination_partial_failure(
    build_mocked_client, tmp_path: Path
) -> None:
    """Collection must stop at collector_max_pages_per_source and preserve page 1 if page 2 fails."""
    oa_calls = {"count": 0}
    s2_calls = {"count": 0}

    def oa_handler(request: httpx.Request) -> httpx.Response:
        oa_calls["count"] += 1
        page = request.url.params.get("page", "1")
        return httpx.Response(
            200,
            json={
                "meta": {"count": 50},
                "results": [_make_oa_work(f"W-{page}", f"OA Paper {page}", f"10.1000/oa.{page}", 3)],
            },
        )

    def s2_handler(request: httpx.Request) -> httpx.Response:
        s2_calls["count"] += 1
        offset = request.url.params.get("offset", "0")
        if offset == "0":
            return httpx.Response(
                200,
                json={
                    "total": 10,
                    "offset": 0,
                    "next": 1,
                    "data": [_make_s2_paper("S-0", "S2 Page 1", "10.1000/s2.1", 7)],
                },
            )
        return httpx.Response(503)

    capped_settings = Settings(
        data_dir=tmp_path / "data_capped",
        openalex_per_page_max=1,
        semantic_scholar_page_max=1,
        collector_max_pages_per_source=2,
        collector_max_retries=0,
        openalex_min_interval_seconds=0.0,
        semantic_scholar_min_interval_seconds=0.0,
    )
    client = build_mocked_client(oa_handler, s2_handler, settings_override=capped_settings)
    project_id = client.post(
        "/api/v1/projects",
        json={"name": "Capped Pagination", "research_topic": "RAG", "max_papers": 10},
    ).json()["id"]

    resp = client.post(f"/api/v1/projects/{project_id}/collect", json={})
    assert resp.status_code == 200
    body = resp.json()

    assert oa_calls["count"] == 2
    assert s2_calls["count"] == 2
    assert body["partial_failure"] is True
    assert body["unique_papers_count"] == 3  # 2 from OA + 1 from S2 page 1
    statuses = {s["source"]: s for s in body["source_statuses"]}
    assert statuses["openalex"]["pages_fetched"] == 2
    assert statuses["semantic_scholar"]["ok"] is True
    assert statuses["semantic_scholar"]["fetched_count"] == 1
    assert statuses["semantic_scholar"]["error"] is not None


def test_cross_project_paper_sharing_and_validation_edges(build_mocked_client) -> None:
    """Shared papers reuse canonical Paper IDs across projects without altering other projects' selections."""
    oa_handler = lambda _req: httpx.Response(
        200,
        json={
            "meta": {"count": 1},
            "results": [_make_oa_work("W-SHARED", "Shared Study", "10.1000/shared-study", 11)],
        },
    )
    s2_empty = lambda _req: httpx.Response(200, json={"total": 0, "offset": 0, "data": []})

    client = build_mocked_client(oa_handler, s2_empty)
    proj_a = client.post(
        "/api/v1/projects",
        json={"name": "Proj A", "research_topic": "RAG", "year_to": 2022},
    ).json()["id"]
    proj_b = client.post(
        "/api/v1/projects",
        json={"name": "Proj B", "research_topic": "RAG"},
    ).json()["id"]

    res_a = client.post(
        f"/api/v1/projects/{proj_a}/collect",
        json={"sources": ["openalex"]},
    ).json()
    paper_id = res_a["collected_papers"][0]["project_paper"]["paper_id"]
    client.patch(f"/api/v1/projects/{proj_a}/papers/{paper_id}", json={"is_selected": True})

    res_b = client.post(
        f"/api/v1/projects/{proj_b}/collect",
        json={"sources": ["openalex"]},
    ).json()
    assert res_b["newly_created_papers"] == 0
    assert res_b["newly_linked_to_project"] == 1
    assert res_b["collected_papers"][0]["project_paper"]["paper_id"] == paper_id
    assert res_b["collected_papers"][0]["project_paper"]["is_selected"] is False

    # Proj A selection remained True.
    proj_a_papers = client.get(f"/api/v1/projects/{proj_a}/papers").json()
    assert proj_a_papers[0]["is_selected"] is True

    # Combined year_from override > project year_to must return 422.
    bad_range = client.post(
        f"/api/v1/projects/{proj_a}/collect",
        json={"year_from": 2024},
    )
    assert bad_range.status_code == 422


def test_collection_transaction_rollback_and_url_encoded_secret_sanitization(
    build_mocked_client, monkeypatch, tmp_path: Path
) -> None:
    """DB failures during batch persistence must roll back atomically; encoded secrets stay redacted."""
    from sqlalchemy.exc import SQLAlchemyError

    from app.database.repositories.project_repo import ProjectRepository

    oa_handler = lambda _req: httpx.Response(
        200,
        json={
            "meta": {"count": 1},
            "results": [_make_oa_work("W-RB", "Rollback Paper", "10.1000/rollback", 5)],
        },
    )
    s2_empty = lambda _req: httpx.Response(200, json={"total": 0, "offset": 0, "data": []})

    secret_settings = Settings(
        data_dir=tmp_path / "data_rb",
        openalex_api_key="secret/key+test",
        openalex_email="researcher@example.org",
        collector_max_retries=0,
        openalex_min_interval_seconds=0.0,
        semantic_scholar_min_interval_seconds=0.0,
    )
    service = PaperCollectionService(settings=secret_settings)
    sanitized = service._sanitize_error(
        Exception("never-shown")
    )
    assert "Unexpected collector failure" in sanitized

    from app.core.exceptions import ExternalAPIError

    redacted = service._sanitize_error(
        ExternalAPIError("Failed url key=secret%2Fkey%2Btest mailto=researcher%40example.org")
    )
    assert "secret/key+test" not in redacted
    assert "secret%2Fkey%2Btest" not in redacted
    assert "researcher%40example.org" not in redacted

    client = build_mocked_client(oa_handler, s2_empty, settings_override=secret_settings)
    project_id = client.post(
        "/api/v1/projects",
        json={"name": "Rollback Test", "research_topic": "RAG"},
    ).json()["id"]

    def fail_history(*_args, **_kwargs):
        raise SQLAlchemyError("simulated db failure")

    monkeypatch.setattr(ProjectRepository, "add_search_history", fail_history)

    with pytest.raises(SQLAlchemyError):
        client.post(f"/api/v1/projects/{project_id}/collect", json={"sources": ["openalex"]})

    # Verify atomic rollback left zero papers, zero project links, and zero search history.
    assert client.get("/api/v1/papers").json()["total"] == 0
    assert client.get(f"/api/v1/projects/{project_id}/papers").json() == []
    assert client.get(f"/api/v1/projects/{project_id}/search-history").json() == []
