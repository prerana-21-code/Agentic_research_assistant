"""API tests for Report metadata persistence and DB-only deletion."""

from pathlib import Path

from fastapi.testclient import TestClient


def test_report_metadata_crud_and_db_only_delete(
    client: TestClient, tmp_path: Path
) -> None:
    """Create, list, update, and delete a Report DB record without deleting files."""
    project_id = client.post(
        "/api/v1/projects",
        json={"name": "Report Metadata Test", "research_topic": "AI Research"},
    ).json()["id"]

    dummy_pdf = tmp_path / "dummy_report.pdf"
    dummy_pdf.write_text("placeholder", encoding="utf-8")

    create_resp = client.post(
        f"/api/v1/projects/{project_id}/reports",
        json={
            "title": "Literature Review Draft",
            "author_name": "Prof. Researcher",
            "file_path": str(dummy_pdf),
            "paper_count": 5,
        },
    )
    assert create_resp.status_code == 201
    report = create_resp.json()
    report_id = report["id"]
    assert report["status"] == "pending"

    list_resp = client.get(f"/api/v1/projects/{project_id}/reports")
    assert list_resp.status_code == 200
    assert len(list_resp.json()) == 1

    patch_resp = client.patch(
        f"/api/v1/reports/{report_id}",
        json={"status": "generated", "paper_count": 6},
    )
    assert patch_resp.status_code == 200
    assert patch_resp.json()["status"] == "generated"
    assert patch_resp.json()["paper_count"] == 6

    delete_resp = client.delete(f"/api/v1/reports/{report_id}")
    assert delete_resp.status_code == 204
    assert client.get(f"/api/v1/reports/{report_id}").status_code == 404
    # Physical file deletion is explicitly out of scope for Module 2.
    assert dummy_pdf.exists() is True
