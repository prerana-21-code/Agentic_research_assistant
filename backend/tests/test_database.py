"""Tests for SQLite ORM schema, constraints, normalization, and cascade behavior."""

from pathlib import Path

import pytest
from pydantic import ValidationError
from sqlalchemy import inspect
from sqlalchemy.orm import Session

from app.core.config import Settings
from app.core.exceptions import ConflictError
from app.database.config import verify_foreign_keys_enabled
from app.database.models import (
    Paper,
    PaperSource,
    Report,
    ResearchProject,
    SearchHistory,
    SelectedPaper,
)
from app.database.repositories import PaperRepository, ProjectRepository, ReportRepository
from app.database.session import backfill_paper_sources, get_session_factory, init_db


def test_all_tables_created_and_foreign_keys_enabled(db_session: Session) -> None:
    """Database initialization must create all tables (including paper_sources) and enforce foreign keys."""
    inspector = inspect(db_session.bind)
    tables = set(inspector.get_table_names())
    assert tables == {
        "research_projects",
        "papers",
        "paper_sources",
        "paper_documents",
        "paper_vector_indexes",
        "selected_papers",
        "search_history",
        "reports",
        "workflow_runs",
        "research_analyses",
    }

    connection = db_session.connection()
    assert verify_foreign_keys_enabled(connection) is True


def test_missing_and_normalized_doi_handling(db_session: Session) -> None:
    """Multiple papers without DOIs must coexist; equivalent DOIs must deduplicate."""
    repo = PaperRepository(db_session)

    p1, created1 = repo.create_or_get_paper(
        title="Paper Without DOI One",
        authors=["Alice Smith"],
        doi=None,
        source="manual",
    )
    p2, created2 = repo.create_or_get_paper(
        title="Paper Without DOI Two",
        authors=["Bob Jones"],
        doi="   ",
        source="manual",
    )
    assert created1 is True
    assert created2 is True
    assert p1.id != p2.id
    assert p1.doi is None
    assert p2.doi is None

    p3, created3 = repo.create_or_get_paper(
        title="Attention Is All You Need",
        doi="https://doi.org/10.48550/ARXIV.1706.03762 ",
        source="openalex",
        source_paper_id="W123",
    )
    p4, created4 = repo.create_or_get_paper(
        title="Attention Is All You Need",
        doi="doi:10.48550/arxiv.1706.03762",
        source="semantic_scholar",
        source_paper_id="S456",
    )
    assert created3 is True
    assert created4 is False
    assert p3.id == p4.id
    assert p3.doi == "10.48550/arxiv.1706.03762"


def test_normalized_title_is_signal_not_unique_constraint(db_session: Session) -> None:
    """Two distinct papers without DOIs may share a normalized title and be queried as signals."""
    repo = PaperRepository(db_session)

    p1, _ = repo.create_or_get_paper(
        title="Hybrid Retrieval Methods",
        source="openalex",
        source_paper_id="W1",
    )
    p2, _ = repo.create_or_get_paper(
        title="Hybrid Retrieval: Methods!",
        source="semantic_scholar",
        source_paper_id="S2",
    )
    assert p1.id != p2.id
    matches = repo.find_potential_duplicates_by_title("hybrid retrieval methods")
    assert {m.id for m in matches} == {p1.id, p2.id}


def test_selected_paper_prevents_duplicates(db_session: Session) -> None:
    """Attaching the same Paper twice to one project must raise ConflictError."""
    project_repo = ProjectRepository(db_session)
    paper_repo = PaperRepository(db_session)

    project = project_repo.create(name="RAG Study", research_topic="Hybrid RAG")
    paper, _ = paper_repo.create_or_get_paper(title="BM25 + Dense Retrieval")

    paper_repo.attach_to_project(project_id=project.id, paper_id=paper.id)
    with pytest.raises(ConflictError):
        paper_repo.attach_to_project(project_id=project.id, paper_id=paper.id)


def test_project_deletion_cascades_but_preserves_shared_papers(
    db_session: Session,
) -> None:
    """Deleting a project removes its links, search history, and reports, keeping Papers."""
    project_repo = ProjectRepository(db_session)
    paper_repo = PaperRepository(db_session)
    report_repo = ReportRepository(db_session)

    project_a = project_repo.create(name="Project A", research_topic="Topic A")
    project_b = project_repo.create(name="Project B", research_topic="Topic B")

    shared_paper, _ = paper_repo.create_or_get_paper(
        title="Shared Foundational Paper",
        doi="10.1234/shared",
    )
    paper_repo.attach_to_project(project_id=project_a.id, paper_id=shared_paper.id)
    paper_repo.attach_to_project(project_id=project_b.id, paper_id=shared_paper.id)

    project_repo.add_search_history(project_id=project_a.id, query="rag", results_count=5)
    report_repo.create(project_id=project_a.id, title="Project A Report")

    project_repo.delete(project_a.id)
    db_session.expire_all()

    assert db_session.get(ResearchProject, project_a.id) is None
    assert db_session.get(Paper, shared_paper.id) is not None
    assert len(paper_repo.list_project_papers(project_b.id)) == 1
    assert db_session.query(SearchHistory).filter_by(project_id=project_a.id).count() == 0
    assert db_session.query(Report).filter_by(project_id=project_a.id).count() == 0
    assert db_session.query(SelectedPaper).filter_by(project_id=project_a.id).count() == 0


def test_paper_sources_allow_multiple_ids_per_provider_and_independent_citations(
    db_session: Session,
) -> None:
    """One canonical Paper can hold multiple IDs per source and independent citation counts."""
    repo = PaperRepository(db_session)

    paper1, created1 = repo.create_or_get_paper(
        title="Attention Is All You Need",
        doi="10.48550/arXiv.1706.03762",
        source="openalex",
        source_paper_id="W2626778328",
        citation_count=100,
    )
    paper2, created2 = repo.create_or_get_paper(
        title="Attention Is All You Need",
        doi="10.48550/arXiv.1706.03762",
        source="openalex",
        source_paper_id="W9999999999",
        citation_count=12,
    )
    paper3, created3 = repo.create_or_get_paper(
        title="Attention Is All You Need",
        doi="10.48550/arXiv.1706.03762",
        source="semantic_scholar",
        source_paper_id="204e3073870fae3d05bcbc2f6a8e263d9b72e776",
        citation_count=145,
    )

    assert created1 is True
    assert created2 is False
    assert created3 is False
    assert paper1.id == paper2.id == paper3.id

    # Canonical Paper.citation_count is not overwritten by max(100, 145).
    assert paper3.citation_count == 100
    assert len(paper3.sources) == 3

    by_external_id = {s.source_paper_id: s for s in paper3.sources}
    assert by_external_id["W2626778328"].citation_count == 100
    assert by_external_id["W9999999999"].citation_count == 12
    assert by_external_id["204e3073870fae3d05bcbc2f6a8e263d9b72e776"].citation_count == 145

    found = repo.find_by_source_id("semantic_scholar", "204e3073870fae3d05bcbc2f6a8e263d9b72e776")
    assert found is not None
    assert found.id == paper1.id


def test_idempotent_paper_source_backfill_preserves_existing_records(
    tmp_path: Path,
) -> None:
    """Running init_db() repeatedly backfills PaperSource safely without duplicates."""
    db_url = f"sqlite:///{(tmp_path / 'legacy.db').as_posix()}"
    init_db(database_url=db_url)
    session_factory = get_session_factory()

    # Simulate pre-existing Module 2 Paper without a PaperSource row.
    with session_factory() as db:
        legacy_paper = Paper(
            title="Legacy Module 2 Paper",
            normalized_title="legacy module 2 paper",
            authors=["A. Author"],
            doi="10.1000/legacy",
            source="openalex",
            source_paper_id="W-LEGACY-1",
            url="https://openalex.org/W-LEGACY-1",
            citation_count=25,
        )
        db.add(legacy_paper)
        db.commit()
        legacy_id = legacy_paper.id

    first_count = backfill_paper_sources(session_factory)
    second_count = backfill_paper_sources(session_factory)
    init_db(database_url=db_url)

    assert first_count == 1
    assert second_count == 0

    with session_factory() as db:
        persisted_paper = db.get(Paper, legacy_id)
        sources = db.query(PaperSource).filter_by(paper_id=legacy_id).all()
        assert persisted_paper is not None
        assert persisted_paper.title == "Legacy Module 2 Paper"
        assert len(sources) == 1
        assert sources[0].source == "openalex"
        assert sources[0].source_paper_id == "W-LEGACY-1"
        assert sources[0].citation_count == 25


def test_collector_settings_caps_and_optional_keys(monkeypatch) -> None:
    """OpenAlex per_page_max must cap at 100 and blank optional keys normalize to None."""
    monkeypatch.setenv("OPENALEX_API_KEY", "   ")
    monkeypatch.setenv("SEMANTIC_SCHOLAR_API_KEY", "")

    settings = Settings()
    assert settings.openalex_per_page_max == 100
    assert settings.semantic_scholar_page_max == 100
    assert settings.openalex_api_key is None
    assert settings.semantic_scholar_api_key is None

    with pytest.raises(ValidationError):
        Settings(openalex_per_page_max=200)
