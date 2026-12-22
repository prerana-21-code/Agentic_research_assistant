"""Pydantic schemas for academic paper search preview and project collection."""

from typing import Literal

from pydantic import BaseModel, Field, field_validator, model_validator

from app.collectors.base import SourceMetadataRecord
from app.schemas.paper import ProjectPaperResponse

CollectorSourceName = Literal["openalex", "semantic_scholar"]


class PaperSearchRequest(BaseModel):
    """Stateless preview search request across academic paper providers."""

    query: str = Field(..., min_length=1, max_length=500)
    sources: list[CollectorSourceName] = Field(
        default_factory=lambda: ["openalex", "semantic_scholar"],
        min_length=1,
    )
    year_from: int | None = Field(default=None, ge=1800, le=2100)
    year_to: int | None = Field(default=None, ge=1800, le=2100)
    page: int = Field(default=1, ge=1)
    per_page: int = Field(default=10, ge=1, le=100)
    cursor: str | None = None

    @field_validator("query")
    @classmethod
    def strip_query(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("Search query cannot be blank.")
        return cleaned

    @field_validator("sources")
    @classmethod
    def deduplicate_sources(
        cls, value: list[CollectorSourceName]
    ) -> list[CollectorSourceName]:
        return list(dict.fromkeys(value))

    @model_validator(mode="after")
    def validate_year_range(self) -> "PaperSearchRequest":
        if (
            self.year_from is not None
            and self.year_to is not None
            and self.year_from > self.year_to
        ):
            raise ValueError("year_from must be less than or equal to year_to.")
        return self


class SourceCollectionStatus(BaseModel):
    """Execution status, pagination metadata, and sanitized errors for one source."""

    source: str
    ok: bool
    fetched_count: int = 0
    pages_fetched: int = 0
    total_available: int | None = None
    has_more: bool = False
    next_page: int | None = None
    next_offset: int | None = None
    next_cursor: str | None = None
    error: str | None = None


class PreviewPaperItem(BaseModel):
    """Normalized preview paper returned by stateless search without DB writes."""

    title: str
    normalized_title: str
    authors: list[str] = Field(default_factory=list)
    abstract: str | None = None
    doi: str | None = None
    publication_year: int | None = None
    venue: str | None = None
    primary_source: str
    primary_source_paper_id: str | None = None
    url: str | None = None
    pdf_url: str | None = None
    is_open_access: bool = False
    sources: list[SourceMetadataRecord] = Field(default_factory=list)
    merged_count: int = 1
    potential_title_duplicate_indices: list[int] = Field(default_factory=list)


class PaperSearchResponse(BaseModel):
    """Response payload for stateless preview search."""

    query: str
    page: int
    per_page: int
    total_raw: int
    total_deduplicated: int
    duplicates_merged: int
    title_warning_count: int
    partial_failure: bool
    source_statuses: list[SourceCollectionStatus]
    papers: list[PreviewPaperItem]


class ProjectCollectRequest(BaseModel):
    """Optional overrides for collecting papers into a ResearchProject."""

    query: str | None = Field(default=None, min_length=1, max_length=500)
    sources: list[CollectorSourceName] | None = Field(default=None, min_length=1)
    year_from: int | None = Field(default=None, ge=1800, le=2100)
    year_to: int | None = Field(default=None, ge=1800, le=2100)
    max_papers_per_source: int | None = Field(default=None, ge=1, le=500)

    @field_validator("query")
    @classmethod
    def strip_optional_query(cls, value: str | None) -> str | None:
        if value is None:
            return None
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("Search query cannot be blank.")
        return cleaned

    @field_validator("sources")
    @classmethod
    def deduplicate_sources(
        cls, value: list[CollectorSourceName] | None
    ) -> list[CollectorSourceName] | None:
        if value is None:
            return None
        return list(dict.fromkeys(value))

    @model_validator(mode="after")
    def validate_year_range(self) -> "ProjectCollectRequest":
        if (
            self.year_from is not None
            and self.year_to is not None
            and self.year_from > self.year_to
        ):
            raise ValueError("year_from must be less than or equal to year_to.")
        return self


class CollectedPaperResult(BaseModel):
    """Persisted project-paper association plus collection provenance metadata."""

    project_paper: ProjectPaperResponse
    newly_created_paper: bool
    newly_linked_to_project: bool
    potential_title_duplicate_indices: list[int] = Field(default_factory=list)
    potential_existing_paper_ids: list[int] = Field(default_factory=list)


class PaperCollectResponse(BaseModel):
    """Response payload for automatic paginated project paper collection."""

    project_id: int
    search_history_id: int
    query: str
    max_papers_per_source: int
    total_fetched: int
    unique_papers_count: int
    duplicates_merged: int
    title_warning_count: int
    newly_created_papers: int
    newly_linked_to_project: int
    partial_failure: bool
    source_statuses: list[SourceCollectionStatus]
    collected_papers: list[CollectedPaperResult]
