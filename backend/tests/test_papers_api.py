"""API tests for Paper catalog and project-scoped selection/deselection."""

from fastapi.testclient import TestClient


def test_paper_catalog_and_selection_workflow(client: TestClient) -> None:
    """Register papers, link to project, deselect/reselect, and unlink safely."""
    project_id = client.post(
        "/api/v1/projects",
        json={"name": "RAG Survey", "research_topic": "Agentic RAG"},
    ).json()["id"]

    paper_a = client.post(
        "/api/v1/papers",
        json={
            "title": "Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks",
            "authors": ["Patrick Lewis", "Ethan Perez"],
            "doi": "https://doi.org/10.5555/3495724.3496517",
            "publication_year": 2020,
            "source": "semantic_scholar",
            "source_paper_id": "s2-rag-2020",
            "is_open_access": True,
        },
    )
    assert paper_a.status_code == 201
    paper_a_id = paper_a.json()["id"]
    assert paper_a.json()["doi"] == "10.5555/3495724.3496517"

    paper_b = client.post(
        "/api/v1/papers",
        json={"title": "Paper Without DOI", "authors": ["Jane Doe"], "source": "manual"},
    )
    assert paper_b.status_code == 201
    paper_b_id = paper_b.json()["id"]

    attach_a = client.post(
        f"/api/v1/projects/{project_id}/papers",
        json={"paper_id": paper_a_id, "is_selected": True},
    )
    assert attach_a.status_code == 201
    assert attach_a.json()["is_selected"] is True

    duplicate_attach = client.post(
        f"/api/v1/projects/{project_id}/papers",
        json={"paper_id": paper_a_id},
    )
    assert duplicate_attach.status_code == 409

    client.post(
        f"/api/v1/projects/{project_id}/papers",
        json={"paper_id": paper_b_id, "is_selected": True},
    )

    # Deselect paper B -> sets is_selected=False without deleting the link
    deselect_resp = client.patch(
        f"/api/v1/projects/{project_id}/papers/{paper_b_id}",
        json={"is_selected": False, "notes": "Off-topic"},
    )
    assert deselect_resp.status_code == 200
    assert deselect_resp.json()["is_selected"] is False
    assert deselect_resp.json()["notes"] == "Off-topic"

    all_links = client.get(f"/api/v1/projects/{project_id}/papers").json()
    selected_links = client.get(
        f"/api/v1/projects/{project_id}/papers",
        params={"selected_only": True},
    ).json()
    assert len(all_links) == 2
    assert len(selected_links) == 1
    assert selected_links[0]["paper_id"] == paper_a_id

    # DELETE unlinks only the association, leaving the global Paper record intact
    unlink_resp = client.delete(f"/api/v1/projects/{project_id}/papers/{paper_b_id}")
    assert unlink_resp.status_code == 204
    assert len(client.get(f"/api/v1/projects/{project_id}/papers").json()) == 1
    assert client.get(f"/api/v1/papers/{paper_b_id}").status_code == 200
