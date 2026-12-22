"""Pydantic schemas for document ingestion status, orchestration results, and chunk retrieval."""

from datetime import datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from app.ingestion.chunker import ChunkRecord

IngestionOutcomeStatus = Literal[
    "completed",
    "needs_ocr",
    "skipped_closed_access",
    "unavailable",
    "empty",
    "failed",
]


class PaperIngestRequest(BaseModel):
    """Optional flags controlling single-paper or project batch ingestion."""

    force_redownload: bool = False
    force_reprocess: bool = False


class PaperDocumentResponse(BaseModel):
    """Serialized PaperDocument status using portable relative paths only."""

    model_config = ConfigDict(from_attributes=True)

    id: int
    paper_id: int
    download_status: str
    pdf_source_url: str | None = None
    local_pdf_path: str | None = None
    pdf_sha256: str | None = None
    file_size_bytes: int | None = None
    extraction_status: str
    page_count: int | None = None
    extracted_char_count: int | None = None
    needs_ocr: bool
    cleaning_status: str
    chunking_status: str
    chunks_file_path: str | None = None
    chunk_count: int
    failed_stage: str | None = None
    error_message: str | None = None
    processed_at: datetime | None = None
    created_at: datetime
    updated_at: datetime


class PaperIngestResponse(BaseModel):
    """Result returned after running ingestion for one selected paper."""

    project_id: int
    paper_id: int
    status: IngestionOutcomeStatus
    reused_existing_chunks: bool = False
    reused_existing_pdf: bool = False
    document: PaperDocumentResponse


class ProjectIngestResponse(BaseModel):
    """Summary and per-paper outcomes for batch ingestion of selected project papers."""

    project_id: int
    total_selected: int
    succeeded_count: int
    needs_ocr_count: int
    skipped_or_unavailable_count: int
    failed_count: int
    results: list[PaperIngestResponse] = Field(default_factory=list)


class ChunkListResponse(BaseModel):
    """Paginated response of persisted ChunkRecord items for a project paper."""

    project_id: int
    paper_id: int
    total: int
    skip: int
    limit: int
    items: list[ChunkRecord] = Field(default_factory=list)
