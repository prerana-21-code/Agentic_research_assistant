"""Pydantic schemas for Paper catalog and SelectedPaper association endpoints."""

from datetime import datetime

from pydantic import BaseModel, ConfigDict, Field, field_validator


class PaperCreate(BaseModel):
    """Payload to register or upsert an academic paper in the global catalog."""

    title: str = Field(..., min_length=1, max_length=500)
    authors: list[str] = Field(default_factory=list)
    abstract: str | None = None
    doi: str | None = Field(default=None, max_length=255)
    publication_year: int | None = Field(default=None, ge=1800, le=2100)
    venue: str | None = Field(default=None, max_length=255)
    source: str = Field(default="manual", min_length=1, max_length=50)
    source_paper_id: str | None = Field(default=None, max_length=255)
    url: str | None = Field(default=None, max_length=1000)
    pdf_url: str | None = Field(default=None, max_length=1000)
    is_open_access: bool = False
    citation_count: int | None = Field(default=None, ge=0)

    @field_validator("title")
    @classmethod
    def strip_title(cls, value: str) -> str:
        """Ensure paper title is non-empty after stripping whitespace."""
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("Paper title cannot be blank.")
        return cleaned


class PaperSourceResponse(BaseModel):
    """Serialized per-source provenance and independent citation count."""

    model_config = ConfigDict(from_attributes=True)

    id: int
    source: str
    source_paper_id: str
    source_url: str | None
    source_pdf_url: str | None
    citation_count: int | None
    retrieved_at: datetime


class PaperResponse(BaseModel):
    """Serialized Paper catalog record."""

    model_config = ConfigDict(from_attributes=True)

    id: int
    title: str
    normalized_title: str
    authors: list[str]
    abstract: str | None
    doi: str | None
    publication_year: int | None
    venue: str | None
    source: str
    source_paper_id: str | None
    url: str | None
    pdf_url: str | None
    is_open_access: bool
    citation_count: int | None
    sources: list[PaperSourceResponse] = Field(default_factory=list)
    created_at: datetime
    updated_at: datetime


class PaperListResponse(BaseModel):
    """Paginated list of Paper catalog records."""

    items: list[PaperResponse]
    total: int


class ProjectPaperAttach(BaseModel):
    """Payload to associate a Paper with a ResearchProject."""

    paper_id: int = Field(..., ge=1)
    is_selected: bool = True
    notes: str | None = None


class ProjectPaperSelectionUpdate(BaseModel):
    """Payload to select/deselect a paper or update project-specific notes."""

    is_selected: bool | None = None
    notes: str | None = None


class ProjectPaperResponse(BaseModel):
    """Serialized SelectedPaper association including nested Paper metadata."""

    model_config = ConfigDict(from_attributes=True)

    id: int
    project_id: int
    paper_id: int
    is_selected: bool
    notes: str | None
    added_at: datetime
    updated_at: datetime
    paper: PaperResponse
