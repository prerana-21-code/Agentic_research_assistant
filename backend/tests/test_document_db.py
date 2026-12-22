"""Tests for Module 4 Phase 1: PaperDocument model, DocumentRepository, and config."""

from pathlib import Path

import fitz
import pytest
from pydantic import ValidationError
from sqlalchemy import inspect, text
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from app.core.config import Settings
from app.core.exceptions import NotFoundError
from app.database.models import Paper, PaperDocument, ResearchProject
from app.database.repositories import DocumentRepository, PaperRepository, ProjectRepository
from app.database.session import get_session_factory, init_db


def test_pymupdf_available_and_module4_config_defaults(tmp_path: Path) -> None:
    """PyMuPDF must be importable and Settings must provide portable paths & char limits."""
    assert fitz.__doc__ is not None

    settings = Settings(data_dir=tmp_path / "data")
    assert settings.raw_pdfs_dir == tmp_path / "data" / "raw" / "pdfs"
    assert settings.processed_chunks_dir == tmp_path / "data" / "processed" / "chunks"
    assert settings.pdf_max_size_bytes == 50 * 1024 * 1024
    assert settings.chunk_max_chars == 1000
    assert settings.chunk_overlap_sentences == 1
    assert settings.chunk_min_chars == 100

    target = settings.raw_pdfs_dir / "paper_7.pdf"
    rel = settings.to_relative_data_path(target)
    assert rel == "raw/pdfs/paper_7.pdf"
    assert settings.resolve_data_path(rel) == target.resolve()

    with pytest.raises(ValueError, match="escapes data_dir"):
        settings.resolve_data_path("../../outside.pdf")

    with pytest.raises(ValidationError):
        Settings(chunk_max_chars=50)


def test_paper_document_stages_relationships_and_cascade(db_session: Session) -> None:
    """PaperDocument tracks 4 stage statuses, enforces 1-to-1 Paper FK, and survives project deletion."""
    project_repo = ProjectRepository(db_session)
    paper_repo = PaperRepository(db_session)
    doc_repo = DocumentRepository(db_session)

    project = project_repo.create(name="Ingestion Study", research_topic="PDF Extraction")
    paper, _ = paper_repo.create_or_get_paper(
        title="Open Access Study",
        doi="10.1000/oa-study",
        source="openalex",
        source_paper_id="W555",
        pdf_url="https://oa.example.org/paper.pdf",
        is_open_access=True,
    )
    paper_repo.attach_to_project(project_id=project.id, paper_id=paper.id, is_selected=True)

    doc, created = doc_repo.get_or_create_for_paper(paper.id)
    assert created is True
    assert doc.download_status == "pending"
    assert doc.extraction_status == "pending"
    assert doc.cleaning_status == "pending"
    assert doc.chunking_status == "pending"
    assert doc.needs_ocr is False

    # Unique 1-to-1 constraint prevents duplicate PaperDocument rows for one Paper.
    db_session.add(PaperDocument(paper_id=paper.id))
    with pytest.raises(IntegrityError):
        db_session.commit()
    db_session.rollback()

    updated = doc_repo.update_stage_states(
        paper.id,
        download_status="downloaded",
        pdf_source_url="https://oa.example.org/paper.pdf",
        local_pdf_path="raw/pdfs/paper_1.pdf",
        pdf_sha256="a" * 64,
        file_size_bytes=1024,
        extraction_status="needs_ocr",
        page_count=5,
        extracted_char_count=20,
        needs_ocr=True,
        cleaning_status="skipped",
        chunking_status="skipped",
        failed_stage=None,
        mark_processed=True,
    )
    assert updated.download_status == "downloaded"
    assert updated.extraction_status == "needs_ocr"
    assert updated.cleaning_status == "skipped"
    assert updated.chunking_status == "skipped"
    assert updated.needs_ocr is True
    assert updated.processed_at is not None
    assert doc_repo.count_file_references("raw/pdfs/paper_1.pdf") == 1

    # Project deletion keeps Paper and PaperDocument intact.
    project_repo.delete(project.id)
    db_session.expire_all()
    assert db_session.get(ResearchProject, project.id) is None
    assert db_session.get(Paper, paper.id) is not None
    assert doc_repo.get_by_paper_id(paper.id) is not None

    # Deleting the canonical Paper cascades to PaperDocument.
    persisted_paper = db_session.get(Paper, paper.id)
    db_session.delete(persisted_paper)
    db_session.commit()
    assert doc_repo.get_by_paper_id(paper.id) is None
    assert doc_repo.count_file_references("raw/pdfs/paper_1.pdf") == 0


def test_candidate_pdf_urls_priority_and_access_restriction(db_session: Session) -> None:
    """Candidate URLs prefer Paper.pdf_url then PaperSources, and block closed-access papers."""
    paper_repo = PaperRepository(db_session)
    doc_repo = DocumentRepository(db_session)

    oa_paper, _ = paper_repo.create_or_get_paper(
        title="Multi-Source OA Paper",
        doi="10.1000/multi-oa",
        source="openalex",
        source_paper_id="W-OA-1",
        pdf_url="https://oa.example.org/primary.pdf",
        is_open_access=True,
    )
    paper_repo.create_or_get_paper(
        title="Multi-Source OA Paper",
        doi="10.1000/multi-oa",
        source="semantic_scholar",
        source_paper_id="S-OA-1",
        pdf_url="https://s2.example.org/fallback.pdf",
        is_open_access=True,
    )
    paper_repo.create_or_get_paper(
        title="Multi-Source OA Paper",
        doi="10.1000/multi-oa",
        source="openalex",
        source_paper_id="W-OA-DUP",
        pdf_url="https://oa.example.org/primary.pdf",
        is_open_access=True,
    )

    urls = doc_repo.get_candidate_pdf_urls(oa_paper.id)
    assert urls == [
        "https://oa.example.org/primary.pdf",
        "https://s2.example.org/fallback.pdf",
    ]

    closed_paper, _ = paper_repo.create_or_get_paper(
        title="Paywalled Paper",
        source="manual",
        pdf_url="https://publisher.example.org/paywall.pdf",
        is_open_access=False,
    )
    assert doc_repo.get_candidate_pdf_urls(closed_paper.id) == []

    with pytest.raises(NotFoundError):
        doc_repo.get_or_create_for_paper(99999)


def test_init_db_preserves_existing_records_when_adding_paper_documents(
    tmp_path: Path,
) -> None:
    """Running init_db() on an existing Modules 1-3 DB creates paper_documents without losing rows."""
    db_path = tmp_path / "existing_mod3.db"
    db_url = f"sqlite:///{db_path.as_posix()}"
    engine = init_db(database_url=db_url)

    # Simulate an existing Module 3 database before paper_documents existed.
    with engine.begin() as conn:
        conn.execute(text("DROP TABLE paper_documents"))
        conn.execute(
            text(
                "INSERT INTO research_projects "
                "(name, research_topic, preferred_sources, max_papers, created_at, updated_at) "
                "VALUES ('Existing Project', 'RAG', '[\"openalex\"]', 25, CURRENT_TIMESTAMP, CURRENT_TIMESTAMP)"
            )
        )
        conn.execute(
            text(
                "INSERT INTO papers "
                "(title, normalized_title, authors, source, is_open_access, created_at, updated_at) "
                "VALUES ('Existing Paper', 'existing paper', '[]', 'openalex', 1, CURRENT_TIMESTAMP, CURRENT_TIMESTAMP)"
            )
        )

    assert "paper_documents" not in set(inspect(engine).get_table_names())

    reinit_engine = init_db(database_url=db_url)
    assert "paper_documents" in set(inspect(reinit_engine).get_table_names())

    with get_session_factory()() as db:
        assert db.query(ResearchProject).count() == 1
        assert db.query(Paper).count() == 1
