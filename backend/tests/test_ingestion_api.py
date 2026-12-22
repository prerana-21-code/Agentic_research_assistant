"""End-to-end integration tests for Module 4 Phase 4 ingestion service and APIs."""

from pathlib import Path

from fastapi.testclient import TestClient
import fitz
import httpx
import pytest
from sqlalchemy.exc import SQLAlchemyError

from app.api.deps import get_paper_ingestion_service
from app.core.config import Settings, get_settings
from app.core.exceptions import IngestionError
from app.database.repositories import DocumentRepository
from app.database.session import get_session_factory
from app.ingestion.chunker import SentenceChunker
from app.ingestion.pdf_downloader import PDFDownloader
from app.ingestion.service import PaperIngestionService
from app.ingestion.text_cleaner import TextCleaner, TextCleaningResult
from app.main import create_app


async def _no_sleep(_seconds: float) -> None:
    return None


def _make_multipage_pdf_bytes() -> bytes:
    doc = fitz.open()
    p1 = doc.new_page()
    p1.insert_text(
        (72, 72),
        "Page 1 introduces hybrid retrieval combining BM25.\n"
        "Sentence two explains dense vector embeddings.\n"
        "Sentence three describes Reciprocal Rank Fusion.\n"
        "Sentence four completes the introductory overview.",
    )
    p2 = doc.new_page()
    p2.insert_text(
        (72, 72),
        "Page 2 evaluates RAG grounding across benchmarks.\n"
        "F1 reached 94.2% with TF-IDF and SVM domain filtering.\n"
        "Citation verification checks all generated claims.\n"
        "Structured reports preserve exact source references.",
    )
    data = doc.tobytes()
    doc.close()
    return data


def _make_image_only_pdf_bytes() -> bytes:
    pix = fitz.Pixmap(fitz.csRGB, fitz.IRect(0, 0, 40, 40), False)
    pix.set_rect(pix.irect, (180, 180, 180))
    doc = fitz.open()
    page = doc.new_page()
    page.insert_image(fitz.Rect(50, 50, 200, 200), stream=pix.tobytes("png"))
    data = doc.tobytes()
    doc.close()
    return data


@pytest.fixture()
def ingestion_client_factory(tmp_path: Path):
    """Build an isolated TestClient wired to a mocked PDFDownloader and tmp_path DB."""
    clients: list[TestClient] = []

    def _build(pdf_handler, *, settings_override: Settings | None = None):
        settings = settings_override or Settings(
            data_dir=tmp_path / "data",
            pdf_max_retries=0,
            chunk_max_chars=220,
            chunk_overlap_sentences=1,
            chunk_min_chars=30,
        )
        downloader = PDFDownloader(
            settings=settings,
            transport=httpx.MockTransport(pdf_handler),
            dns_resolver=lambda _h, _p: ["93.184.216.34"],
            sleep_fn=_no_sleep,
        )
        service = PaperIngestionService(settings=settings, downloader=downloader)

        app = create_app(settings_override=settings)
        app.dependency_overrides[get_settings] = lambda: settings
        app.dependency_overrides[get_paper_ingestion_service] = lambda: service

        client = TestClient(app)
        client.__enter__()
        clients.append(client)
        return client, settings, service

    yield _build

    for c in clients:
        c.__exit__(None, None, None)


def _create_project_and_paper(
    client: TestClient,
    *,
    title: str = "Hybrid RAG Study",
    pdf_url: str | None = "https://oa.example.org/paper.pdf?api_key=secret-token",
    is_open_access: bool = True,
    attach: bool = True,
    is_selected: bool = True,
) -> tuple[int, int]:
    project_id = client.post(
        "/api/v1/projects",
        json={"name": "Ingestion Project", "research_topic": "Hybrid RAG"},
    ).json()["id"]
    paper_id = client.post(
        "/api/v1/papers",
        json={
            "title": title,
            "authors": ["A. Researcher"],
            "doi": f"10.1000/{title.lower().replace(' ', '-')}",
            "publication_year": 2025,
            "source": "openalex",
            "pdf_url": pdf_url,
            "is_open_access": is_open_access,
        },
    ).json()["id"]
    if attach:
        client.post(
            f"/api/v1/projects/{project_id}/papers",
            json={"paper_id": paper_id, "is_selected": is_selected},
        )
    return project_id, paper_id


def test_complete_ingestion_document_status_chunk_pagination_and_idempotency(
    ingestion_client_factory,
) -> None:
    """Full pipeline ingests PDF, exposes portable status & paginated chunks, and reuses idempotently."""
    pdf_bytes = _make_multipage_pdf_bytes()
    http_calls = {"count": 0}

    def handler(_req: httpx.Request) -> httpx.Response:
        http_calls["count"] += 1
        return httpx.Response(200, content=pdf_bytes)

    client, settings, _ = ingestion_client_factory(handler)
    project_id, paper_id = _create_project_and_paper(client)

    ingest_resp = client.post(
        f"/api/v1/projects/{project_id}/papers/{paper_id}/ingest",
        json={},
    )
    assert ingest_resp.status_code == 200
    body = ingest_resp.json()
    assert body["status"] == "completed"
    assert body["reused_existing_chunks"] is False
    doc = body["document"]
    assert doc["download_status"] == "downloaded"
    assert doc["extraction_status"] == "extracted"
    assert doc["cleaning_status"] == "cleaned"
    assert doc["chunking_status"] == "chunked"
    assert doc["needs_ocr"] is False
    assert doc["page_count"] == 2
    assert doc["chunk_count"] >= 2
    assert doc["local_pdf_path"] == f"raw/pdfs/paper_{paper_id}.pdf"
    assert doc["chunks_file_path"] == f"processed/chunks/paper_{paper_id}.jsonl"
    assert "api_key=secret-token" not in (doc["pdf_source_url"] or "")
    assert str(settings.data_dir) not in str(doc)

    # Document status GET
    status_resp = client.get(
        f"/api/v1/projects/{project_id}/papers/{paper_id}/document"
    )
    assert status_resp.status_code == 200
    assert status_resp.json()["chunk_count"] == doc["chunk_count"]

    # Chunk pagination GET
    page1 = client.get(
        f"/api/v1/projects/{project_id}/papers/{paper_id}/chunks",
        params={"skip": 0, "limit": 1},
    )
    assert page1.status_code == 200
    p1_data = page1.json()
    assert p1_data["total"] == doc["chunk_count"]
    assert len(p1_data["items"]) == 1
    assert p1_data["items"][0]["chunk_index"] == 0
    assert p1_data["items"][0]["page_start"] >= 1
    assert p1_data["items"][0]["page_end"] >= p1_data["items"][0]["page_start"]
    assert p1_data["items"][0]["title"] == "Hybrid RAG Study"

    # Repeated ingestion reuses chunks with zero HTTP calls.
    repeat_resp = client.post(
        f"/api/v1/projects/{project_id}/papers/{paper_id}/ingest",
        json={},
    )
    assert repeat_resp.status_code == 200
    assert repeat_resp.json()["reused_existing_chunks"] is True
    assert repeat_resp.json()["reused_existing_pdf"] is True
    assert http_calls["count"] == 1


def test_missing_unlinked_and_unselected_paper_validation(
    ingestion_client_factory,
) -> None:
    """Missing paper -> 404, unlinked paper -> 404, unselected paper -> 409."""
    client, _, _ = ingestion_client_factory(lambda _r: httpx.Response(200))
    project_id, unlinked_paper_id = _create_project_and_paper(
        client, title="Unlinked Paper", attach=False
    )

    assert (
        client.post(f"/api/v1/projects/{project_id}/papers/99999/ingest", json={}).status_code
        == 404
    )
    assert (
        client.post(
            f"/api/v1/projects/{project_id}/papers/{unlinked_paper_id}/ingest", json={}
        ).status_code
        == 404
    )
    assert (
        client.get(
            f"/api/v1/projects/{project_id}/papers/{unlinked_paper_id}/document"
        ).status_code
        == 404
    )
    assert (
        client.get(
            f"/api/v1/projects/{project_id}/papers/{unlinked_paper_id}/chunks"
        ).status_code
        == 404
    )

    # Link with is_selected=False -> 409 Conflict
    client.post(
        f"/api/v1/projects/{project_id}/papers",
        json={"paper_id": unlinked_paper_id, "is_selected": False},
    )
    unselected_resp = client.post(
        f"/api/v1/projects/{project_id}/papers/{unlinked_paper_id}/ingest",
        json={},
    )
    assert unselected_resp.status_code == 409


def test_closed_access_unavailable_corrupt_and_needs_ocr_outcomes(
    ingestion_client_factory,
) -> None:
    """Handles closed-access, missing URL, corrupt PDF, and image-only needs_ocr cleanly."""
    scanned_bytes = _make_image_only_pdf_bytes()

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/paywall.pdf":
            return httpx.Response(403)
        if request.url.path == "/corrupt.pdf":
            return httpx.Response(200, content=b"<html>Not a PDF</html>")
        return httpx.Response(200, content=scanned_bytes)

    client, _, _ = ingestion_client_factory(handler)

    # 1. Closed access (is_open_access=False -> no URL attempted)
    p_closed, paper_closed = _create_project_and_paper(
        client,
        title="Closed Paper",
        pdf_url="https://oa.example.org/paywall.pdf",
        is_open_access=False,
    )
    r_closed = client.post(
        f"/api/v1/projects/{p_closed}/papers/{paper_closed}/ingest", json={}
    ).json()
    assert r_closed["status"] == "unavailable"
    assert r_closed["document"]["download_status"] == "unavailable"
    assert r_closed["document"]["failed_stage"] == "download"

    # 2. HTTP 403 on open-access flagged mirror -> skipped_closed_access
    p_403, paper_403 = _create_project_and_paper(
        client, title="Forbidden Mirror", pdf_url="https://oa.example.org/paywall.pdf"
    )
    r_403 = client.post(
        f"/api/v1/projects/{p_403}/papers/{paper_403}/ingest", json={}
    ).json()
    assert r_403["status"] == "skipped_closed_access"
    assert r_403["document"]["download_status"] == "skipped_closed_access"

    # 3. Corrupt / HTML response
    p_bad, paper_bad = _create_project_and_paper(
        client, title="Corrupt Paper", pdf_url="https://oa.example.org/corrupt.pdf"
    )
    r_bad = client.post(
        f"/api/v1/projects/{p_bad}/papers/{paper_bad}/ingest", json={}
    ).json()
    assert r_bad["status"] == "failed"
    assert r_bad["document"]["download_status"] == "failed"
    assert r_bad["document"]["failed_stage"] == "download"

    # 4. Scanned image-only PDF -> needs_ocr
    p_ocr, paper_ocr = _create_project_and_paper(
        client, title="Scanned Paper", pdf_url="https://oa.example.org/scanned.pdf"
    )
    r_ocr = client.post(
        f"/api/v1/projects/{p_ocr}/papers/{paper_ocr}/ingest", json={}
    ).json()
    assert r_ocr["status"] == "needs_ocr"
    assert r_ocr["document"]["needs_ocr"] is True
    assert r_ocr["document"]["extraction_status"] == "needs_ocr"
    assert r_ocr["document"]["cleaning_status"] == "skipped"
    assert r_ocr["document"]["chunking_status"] == "skipped"


def test_cleaning_chunking_jsonl_failures_and_preserve_existing_chunks(
    ingestion_client_factory, monkeypatch
) -> None:
    """Cleaning/chunking/JSONL failures record failed_stage and preserve existing chunks."""
    pdf_bytes = _make_multipage_pdf_bytes()
    client, settings, _ = ingestion_client_factory(
        lambda _r: httpx.Response(200, content=pdf_bytes)
    )
    project_id, paper_id = _create_project_and_paper(client, title="Preserve Chunks")

    # Initial successful ingestion
    ok_res = client.post(
        f"/api/v1/projects/{project_id}/papers/{paper_id}/ingest", json={}
    ).json()
    assert ok_res["status"] == "completed"
    chunks_path = settings.resolve_data_path(ok_res["document"]["chunks_file_path"])
    original_chunks_bytes = chunks_path.read_bytes()

    # Forced re-run fails during cleaning -> preserves existing JSONL & chunking_status="chunked"
    monkeypatch.setattr(
        TextCleaner,
        "clean_extraction",
        lambda _self, _ext: TextCleaningResult(
            status="failed", error_message=f"error in {settings.data_dir}"
        ),
    )
    clean_fail = client.post(
        f"/api/v1/projects/{project_id}/papers/{paper_id}/ingest",
        json={"force_reprocess": True},
    ).json()
    assert clean_fail["status"] == "failed"
    assert clean_fail["document"]["failed_stage"] == "cleaning"
    assert clean_fail["document"]["cleaning_status"] == "failed"
    assert clean_fail["document"]["chunking_status"] == "chunked"
    assert str(settings.data_dir) not in (clean_fail["document"]["error_message"] or "")
    assert chunks_path.read_bytes() == original_chunks_bytes

    # Restore cleaner, then simulate JSONL persistence failure -> preserves original chunks
    monkeypatch.undo()
    monkeypatch.setattr(
        SentenceChunker,
        "write_chunks_jsonl",
        lambda _self, _pid, _chunks: (_ for _ in ()).throw(
            IngestionError(f"Disk error at {settings.data_dir}/tmp")
        ),
    )
    jsonl_fail = client.post(
        f"/api/v1/projects/{project_id}/papers/{paper_id}/ingest",
        json={"force_reprocess": True},
    ).json()
    assert jsonl_fail["status"] == "failed"
    assert jsonl_fail["document"]["failed_stage"] == "chunking"
    assert str(settings.data_dir) not in (jsonl_fail["document"]["error_message"] or "")
    assert chunks_path.read_bytes() == original_chunks_bytes


def test_db_failure_rolls_back_new_jsonl_and_sanitizes_secrets(
    ingestion_client_factory, monkeypatch, tmp_path: Path
) -> None:
    """SQLite update failure rolls back newly written JSONL and never leaks paths or secrets."""
    pdf_bytes = _make_multipage_pdf_bytes()
    secret_settings = Settings(
        data_dir=tmp_path / "data_secret",
        openalex_api_key="super-secret-ingest-key",
        pdf_max_retries=0,
        chunk_max_chars=220,
    )
    client, settings, _ = ingestion_client_factory(
        lambda _r: httpx.Response(200, content=pdf_bytes),
        settings_override=secret_settings,
    )
    project_id, paper_id = _create_project_and_paper(client, title="DB Rollback Paper")

    original_update = DocumentRepository.update_stage_states

    def fail_on_chunk_finalize(self, pid: int, **kwargs):
        if kwargs.get("chunking_status") == "chunked":
            raise SQLAlchemyError(
                f"sqlite write failed at {settings.data_dir} with key={secret_settings.openalex_api_key}"
            )
        return original_update(self, pid, **kwargs)

    monkeypatch.setattr(DocumentRepository, "update_stage_states", fail_on_chunk_finalize)

    resp = client.post(
        f"/api/v1/projects/{project_id}/papers/{paper_id}/ingest", json={}
    )
    assert resp.status_code == 200
    data = resp.json()
    assert data["status"] == "failed"
    assert data["document"]["failed_stage"] == "chunking"
    assert str(settings.data_dir) not in (data["document"]["error_message"] or "")
    assert "super-secret-ingest-key" not in resp.text
    assert not (settings.processed_chunks_dir / f"paper_{paper_id}.jsonl").exists()


def test_no_db_transaction_open_during_download_and_batch_isolation(
    ingestion_client_factory,
) -> None:
    """SQLite remains writable during HTTP download; batch isolates per-paper failures."""
    valid_pdf = _make_multipage_pdf_bytes()
    scanned_pdf = _make_image_only_pdf_bytes()
    concurrent_db_write_ok = {"ok": False}

    def handler(request: httpx.Request) -> httpx.Response:
        # While HTTP streaming handler is executing, verify SQLite is NOT locked by an open TX.
        with get_session_factory()() as db:
            from app.database.repositories import ProjectRepository

            ProjectRepository(db).create(name="Concurrent Write", research_topic="Lock Check")
            concurrent_db_write_ok["ok"] = True

        if request.url.path == "/valid.pdf":
            return httpx.Response(200, content=valid_pdf)
        if request.url.path == "/scanned.pdf":
            return httpx.Response(200, content=scanned_pdf)
        return httpx.Response(503)

    client, _, _ = ingestion_client_factory(handler)
    project_id = client.post(
        "/api/v1/projects",
        json={"name": "Batch Isolation", "research_topic": "RAG"},
    ).json()["id"]

    papers_spec = [
        ("Valid Batch Paper", "https://oa.example.org/valid.pdf", True),
        ("Scanned Batch Paper", "https://oa.example.org/scanned.pdf", True),
        ("Failing Batch Paper", "https://oa.example.org/fail.pdf", True),
        ("Unselected Batch Paper", "https://oa.example.org/valid.pdf", False),
    ]
    for title, url, selected in papers_spec:
        pid = client.post(
            "/api/v1/papers",
            json={
                "title": title,
                "doi": f"10.1000/{title.lower().replace(' ', '-')}",
                "source": "openalex",
                "pdf_url": url,
                "is_open_access": True,
            },
        ).json()["id"]
        client.post(
            f"/api/v1/projects/{project_id}/papers",
            json={"paper_id": pid, "is_selected": selected},
        )

    batch_resp = client.post(f"/api/v1/projects/{project_id}/ingest", json={})
    assert batch_resp.status_code == 200
    batch = batch_resp.json()

    assert concurrent_db_write_ok["ok"] is True
    assert batch["total_selected"] == 3
    assert batch["succeeded_count"] == 1
    assert batch["needs_ocr_count"] == 1
    assert batch["failed_count"] == 1
    assert batch["skipped_or_unavailable_count"] == 0
