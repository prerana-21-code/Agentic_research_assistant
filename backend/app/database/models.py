"""Normalized SQLAlchemy ORM models for Module 2 persistence."""

from datetime import datetime, timezone

from sqlalchemy import (
    JSON,
    Boolean,
    DateTime,
    ForeignKey,
    Integer,
    String,
    Text,
    UniqueConstraint,
)
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.database.session import Base


def utc_now() -> datetime:
    """Return timezone-aware UTC timestamp."""
    return datetime.now(timezone.utc)


class ResearchProject(Base):
    """General-purpose research project workspace (no mandatory auth)."""

    __tablename__ = "research_projects"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    name: Mapped[str] = mapped_column(String(200), nullable=False)
    research_topic: Mapped[str] = mapped_column(String(500), nullable=False)
    description: Mapped[str | None] = mapped_column(Text, nullable=True)
    subject_area: Mapped[str | None] = mapped_column(String(150), nullable=True, index=True)
    author_name: Mapped[str | None] = mapped_column(String(150), nullable=True)
    year_from: Mapped[int | None] = mapped_column(Integer, nullable=True)
    year_to: Mapped[int | None] = mapped_column(Integer, nullable=True)
    preferred_sources: Mapped[list[str]] = mapped_column(
        JSON,
        nullable=False,
        default=lambda: ["openalex", "semantic_scholar"],
    )
    max_papers: Mapped[int] = mapped_column(Integer, nullable=False, default=25)
    # Optional hook for future multi-user authentication; unused in v1.
    owner_id: Mapped[str | None] = mapped_column(String(100), nullable=True, index=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        default=utc_now,
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        default=utc_now,
        onupdate=utc_now,
    )

    selected_papers: Mapped[list["SelectedPaper"]] = relationship(
        back_populates="project",
        cascade="all, delete-orphan",
        passive_deletes=True,
    )
    search_history: Mapped[list["SearchHistory"]] = relationship(
        back_populates="project",
        cascade="all, delete-orphan",
        passive_deletes=True,
    )
    reports: Mapped[list["Report"]] = relationship(
        back_populates="project",
        cascade="all, delete-orphan",
        passive_deletes=True,
    )
    workflow_runs: Mapped[list["WorkflowRun"]] = relationship(
        back_populates="project",
        cascade="all, delete-orphan",
        passive_deletes=True,
    )
    research_analyses: Mapped[list["ResearchAnalysisRun"]] = relationship(
        back_populates="project",
        cascade="all, delete-orphan",
        passive_deletes=True,
    )


class Paper(Base):
    """Globally shared academic paper catalog across research projects."""

    __tablename__ = "papers"
    __table_args__ = (
        # SQLite treats NULL DOIs as distinct, so multiple papers without DOIs are permitted.
        UniqueConstraint("doi", name="uq_papers_doi"),
        # Deduplicate external API records by (source, source_paper_id) even when DOI is absent.
        UniqueConstraint("source", "source_paper_id", name="uq_papers_source_external_id"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    title: Mapped[str] = mapped_column(String(500), nullable=False)
    # Non-unique signal used to detect potential duplicates when DOI/external ID are absent.
    normalized_title: Mapped[str] = mapped_column(String(500), nullable=False, index=True)
    authors: Mapped[list[str]] = mapped_column(JSON, nullable=False, default=list)
    abstract: Mapped[str | None] = mapped_column(Text, nullable=True)
    doi: Mapped[str | None] = mapped_column(String(255), nullable=True)
    publication_year: Mapped[int | None] = mapped_column(Integer, nullable=True, index=True)
    venue: Mapped[str | None] = mapped_column(String(255), nullable=True)
    source: Mapped[str] = mapped_column(String(50), nullable=False, default="manual")
    source_paper_id: Mapped[str | None] = mapped_column(String(255), nullable=True)
    url: Mapped[str | None] = mapped_column(String(1000), nullable=True)
    pdf_url: Mapped[str | None] = mapped_column(String(1000), nullable=True)
    is_open_access: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    citation_count: Mapped[int | None] = mapped_column(Integer, nullable=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        default=utc_now,
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        default=utc_now,
        onupdate=utc_now,
    )

    project_links: Mapped[list["SelectedPaper"]] = relationship(
        back_populates="paper",
        passive_deletes=True,
    )
    sources: Mapped[list["PaperSource"]] = relationship(
        back_populates="paper",
        cascade="all, delete-orphan",
        passive_deletes=True,
    )
    document: Mapped["PaperDocument | None"] = relationship(
        back_populates="paper",
        uselist=False,
        cascade="all, delete-orphan",
        passive_deletes=True,
    )
    vector_index: Mapped["PaperVectorIndex | None"] = relationship(
        back_populates="paper",
        uselist=False,
        cascade="all, delete-orphan",
        passive_deletes=True,
    )


class PaperDocument(Base):
    """Tracks per-stage PDF ingestion, cleaning, and chunking state for a canonical Paper."""

    __tablename__ = "paper_documents"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    # unique=True provides the SQLite index; no redundant index=True needed.
    paper_id: Mapped[int] = mapped_column(
        Integer,
        ForeignKey("papers.id", ondelete="CASCADE"),
        nullable=False,
        unique=True,
    )

    # Stage 1: Open-access PDF download
    download_status: Mapped[str] = mapped_column(String(40), nullable=False, default="pending")
    pdf_source_url: Mapped[str | None] = mapped_column(String(1000), nullable=True)
    local_pdf_path: Mapped[str | None] = mapped_column(String(500), nullable=True)
    pdf_sha256: Mapped[str | None] = mapped_column(String(64), nullable=True)
    file_size_bytes: Mapped[int | None] = mapped_column(Integer, nullable=True)

    # Stage 2: PyMuPDF extraction & OCR-need detection
    extraction_status: Mapped[str] = mapped_column(String(40), nullable=False, default="pending")
    page_count: Mapped[int | None] = mapped_column(Integer, nullable=True)
    extracted_char_count: Mapped[int | None] = mapped_column(Integer, nullable=True)
    needs_ocr: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)

    # Stage 3 & 4: Conservative cleaning & sentence-aware chunking
    cleaning_status: Mapped[str] = mapped_column(String(40), nullable=False, default="pending")
    chunking_status: Mapped[str] = mapped_column(String(40), nullable=False, default="pending")
    chunks_file_path: Mapped[str | None] = mapped_column(String(500), nullable=True)
    chunk_count: Mapped[int] = mapped_column(Integer, nullable=False, default=0)

    # Failure diagnostics & timestamps
    failed_stage: Mapped[str | None] = mapped_column(String(40), nullable=True)
    error_message: Mapped[str | None] = mapped_column(Text, nullable=True)
    processed_at: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True),
        nullable=True,
    )
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        default=utc_now,
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        default=utc_now,
        onupdate=utc_now,
    )

    paper: Mapped["Paper"] = relationship(back_populates="document")


class PaperVectorIndex(Base):
    """Tracks ChromaDB vector indexing state and provenance for a canonical Paper."""

    __tablename__ = "paper_vector_indexes"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    # unique=True creates the SQLite index automatically; no redundant index=True needed.
    paper_id: Mapped[int] = mapped_column(
        Integer,
        ForeignKey("papers.id", ondelete="CASCADE"),
        nullable=False,
        unique=True,
    )
    embedding_status: Mapped[str] = mapped_column(String(40), nullable=False, default="pending")
    indexed_chunk_count: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    embedding_model: Mapped[str | None] = mapped_column(String(200), nullable=True)
    indexed_at: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True),
        nullable=True,
    )
    error_message: Mapped[str | None] = mapped_column(Text, nullable=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        default=utc_now,
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        default=utc_now,
        onupdate=utc_now,
    )

    paper: Mapped["Paper"] = relationship(back_populates="vector_index")


class PaperSource(Base):
    """Stores per-source identifiers and independent provenance for a canonical Paper."""

    __tablename__ = "paper_sources"
    __table_args__ = (
        # Prevent duplicate imports of the same provider work ID while allowing
        # multiple external IDs from the same provider to map to one canonical Paper.
        UniqueConstraint("source", "source_paper_id", name="uq_paper_sources_source_external_id"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    paper_id: Mapped[int] = mapped_column(
        Integer,
        ForeignKey("papers.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    source: Mapped[str] = mapped_column(String(50), nullable=False)
    source_paper_id: Mapped[str] = mapped_column(String(255), nullable=False)
    source_url: Mapped[str | None] = mapped_column(String(1000), nullable=True)
    source_pdf_url: Mapped[str | None] = mapped_column(String(1000), nullable=True)
    citation_count: Mapped[int | None] = mapped_column(Integer, nullable=True)
    raw_metadata: Mapped[dict | None] = mapped_column(JSON, nullable=True)
    retrieved_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        default=utc_now,
    )

    paper: Mapped["Paper"] = relationship(back_populates="sources")


class SelectedPaper(Base):
    """Associates a ResearchProject with a Paper and tracks selection state."""

    __tablename__ = "selected_papers"
    __table_args__ = (
        # Composite unique constraint also indexes project_id as its leading column.
        UniqueConstraint("project_id", "paper_id", name="uq_selected_papers_project_paper"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    project_id: Mapped[int] = mapped_column(
        Integer,
        ForeignKey("research_projects.id", ondelete="CASCADE"),
        nullable=False,
    )
    paper_id: Mapped[int] = mapped_column(
        Integer,
        ForeignKey("papers.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    is_selected: Mapped[bool] = mapped_column(Boolean, nullable=False, default=True)
    notes: Mapped[str | None] = mapped_column(Text, nullable=True)
    added_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        default=utc_now,
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        default=utc_now,
        onupdate=utc_now,
    )

    project: Mapped["ResearchProject"] = relationship(back_populates="selected_papers")
    paper: Mapped["Paper"] = relationship(back_populates="project_links")


class SearchHistory(Base):
    """Stores paper search queries executed for a ResearchProject."""

    __tablename__ = "search_history"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    project_id: Mapped[int] = mapped_column(
        Integer,
        ForeignKey("research_projects.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    query: Mapped[str] = mapped_column(String(500), nullable=False)
    source: Mapped[str] = mapped_column(String(50), nullable=False, default="all")
    filters: Mapped[dict | None] = mapped_column(JSON, nullable=True)
    results_count: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    searched_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        default=utc_now,
        index=True,
    )

    project: Mapped["ResearchProject"] = relationship(back_populates="search_history")


class Report(Base):
    """Stores report metadata per ResearchProject (PDF generation is Module 9)."""

    __tablename__ = "reports"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    project_id: Mapped[int] = mapped_column(
        Integer,
        ForeignKey("research_projects.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    title: Mapped[str] = mapped_column(String(300), nullable=False)
    author_name: Mapped[str | None] = mapped_column(String(150), nullable=True)
    file_path: Mapped[str | None] = mapped_column(String(500), nullable=True)
    status: Mapped[str] = mapped_column(String(50), nullable=False, default="pending")
    paper_count: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    error_message: Mapped[str | None] = mapped_column(Text, nullable=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        default=utc_now,
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        default=utc_now,
        onupdate=utc_now,
    )

    project: Mapped["ResearchProject"] = relationship(back_populates="reports")


class WorkflowRun(Base):
    """Stores persisted multi-agent research workflow executions and diagnostics."""

    __tablename__ = "workflow_runs"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    project_id: Mapped[int] = mapped_column(
        Integer,
        ForeignKey("research_projects.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    status: Mapped[str] = mapped_column(String(50), nullable=False, index=True)
    query_focus: Mapped[str] = mapped_column(String(2000), nullable=False)
    provider: Mapped[str] = mapped_column(String(60), nullable=False)
    model: Mapped[str] = mapped_column(String(200), nullable=False)
    is_mock: Mapped[bool] = mapped_column(Boolean, nullable=False, default=True)
    selected_paper_count: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    result_json: Mapped[dict | None] = mapped_column(JSON, nullable=True)
    warnings_json: Mapped[list[str]] = mapped_column(JSON, nullable=False, default=list)
    diagnostics_json: Mapped[dict | None] = mapped_column(JSON, nullable=True)
    error_message: Mapped[str | None] = mapped_column(Text, nullable=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        default=utc_now,
        index=True,
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        default=utc_now,
        onupdate=utc_now,
    )

    project: Mapped["ResearchProject"] = relationship(back_populates="workflow_runs")


class ResearchAnalysisRun(Base):
    """Stores persisted Version 1.0 RAG-powered research synthesis runs and diagnostics."""

    __tablename__ = "research_analyses"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    project_id: Mapped[int] = mapped_column(
        Integer,
        ForeignKey("research_projects.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    status: Mapped[str] = mapped_column(String(50), nullable=False, index=True)
    research_goal: Mapped[str] = mapped_column(String(2000), nullable=False)
    provider: Mapped[str] = mapped_column(String(60), nullable=False)
    model: Mapped[str] = mapped_column(String(200), nullable=False)
    is_mock: Mapped[bool] = mapped_column(Boolean, nullable=False, default=True)
    selected_paper_count: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    analyzed_paper_count: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    include_abstract_fallback: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    result_json: Mapped[dict | None] = mapped_column(JSON, nullable=True)
    warnings_json: Mapped[list[str]] = mapped_column(JSON, nullable=False, default=list)
    diagnostics_json: Mapped[dict | None] = mapped_column(JSON, nullable=True)
    error_message: Mapped[str | None] = mapped_column(Text, nullable=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        default=utc_now,
        index=True,
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        default=utc_now,
        onupdate=utc_now,
    )

    project: Mapped["ResearchProject"] = relationship(back_populates="research_analyses")
