"""API tests for ResearchProject CRUD and SearchHistory endpoints."""

from fastapi.testclient import TestClient


def test_project_crud_and_optional_author(client: TestClient) -> None:
    """Create, list, retrieve, update, and delete a ResearchProject."""
    create_resp = client.post(
        "/api/v1/projects",
        json={
            "name": "Agentic Literature Review",
            "research_topic": "Hybrid RAG for Scientific Discovery",
            "description": "Evaluating BM25 + Dense retrieval with RRF",
            "subject_area": "Computer Science",
            "year_from": 2020,
            "year_to": 2026,
        },
    )
    assert create_resp.status_code == 201
    created = create_resp.json()
    assert created["author_name"] is None
    assert created["preferred_sources"] == ["openalex", "semantic_scholar"]
    project_id = created["id"]

    list_resp = client.get("/api/v1/projects")
    assert list_resp.status_code == 200
    assert list_resp.json()["total"] == 1

    detail_resp = client.get(f"/api/v1/projects/{project_id}")
    assert detail_resp.status_code == 200
    detail = detail_resp.json()
    assert detail["total_papers"] == 0
    assert detail["selected_papers"] == 0

    patch_resp = client.patch(
        f"/api/v1/projects/{project_id}",
        json={"author_name": "Dr. A. Researcher", "max_papers": 40},
    )
    assert patch_resp.status_code == 200
    assert patch_resp.json()["author_name"] == "Dr. A. Researcher"
    assert patch_resp.json()["max_papers"] == 40

    delete_resp = client.delete(f"/api/v1/projects/{project_id}")
    assert delete_resp.status_code == 204
    assert client.get(f"/api/v1/projects/{project_id}").status_code == 404


def test_project_year_range_validation(client: TestClient) -> None:
    """Invalid year ranges must return HTTP 422 on create and partial update."""
    bad_create = client.post(
        "/api/v1/projects",
        json={
            "name": "Bad Range",
            "research_topic": "NLP",
            "year_from": 2025,
            "year_to": 2020,
        },
    )
    assert bad_create.status_code == 422

    ok_create = client.post(
        "/api/v1/projects",
        json={"name": "Valid Range", "research_topic": "NLP", "year_from": 2022},
    )
    project_id = ok_create.json()["id"]

    bad_patch = client.patch(
        f"/api/v1/projects/{project_id}",
        json={"year_to": 2019},
    )
    assert bad_patch.status_code == 422


def test_search_history_recording_and_listing(client: TestClient) -> None:
    """Search history entries can be recorded and listed per project."""
    project_id = client.post(
        "/api/v1/projects",
        json={"name": "Query Log", "research_topic": "RRF"},
    ).json()["id"]

    post_resp = client.post(
        f"/api/v1/projects/{project_id}/search-history",
        json={
            "query": "reciprocal rank fusion retrieval",
            "source": "openalex",
            "filters": {"year_from": 2021},
            "results_count": 15,
        },
    )
    assert post_resp.status_code == 201
    assert post_resp.json()["results_count"] == 15

    list_resp = client.get(f"/api/v1/projects/{project_id}/search-history")
    assert list_resp.status_code == 200
    entries = list_resp.json()
    assert len(entries) == 1
    assert entries[0]["query"] == "reciprocal rank fusion retrieval"
