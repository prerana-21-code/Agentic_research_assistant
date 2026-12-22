"""Pydantic schemas for ResearchProject and SearchHistory endpoints."""

from datetime import datetime

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator


class ProjectCreate(BaseModel):
    """Payload to create a new ResearchProject."""

    name: str = Field(..., min_length=1, max_length=200)
    research_topic: str = Field(..., min_length=1, max_length=500)
    description: str | None = None
    subject_area: str | None = Field(default=None, max_length=150)
    author_name: str | None = Field(default=None, max_length=150)
    year_from: int | None = Field(default=None, ge=1800, le=2100)
    year_to: int | None = Field(default=None, ge=1800, le=2100)
    preferred_sources: list[str] = Field(
        default_factory=lambda: ["openalex", "semantic_scholar"]
    )
    max_papers: int = Field(default=25, ge=1, le=500)

    @field_validator("name", "research_topic")
    @classmethod
    def strip_required_text(cls, value: str) -> str:
        """Ensure required text fields are not blank whitespace."""
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("Field cannot be blank.")
        return cleaned

    @model_validator(mode="after")
    def validate_year_range(self) -> "ProjectCreate":
        """Ensure year_from is not greater than year_to."""
        if (
            self.year_from is not None
            and self.year_to is not None
            and self.year_from > self.year_to
        ):
            raise ValueError("year_from must be less than or equal to year_to.")
        return self


class ProjectUpdate(BaseModel):
    """Partial update payload for an existing ResearchProject."""

    name: str | None = Field(default=None, min_length=1, max_length=200)
    research_topic: str | None = Field(default=None, min_length=1, max_length=500)
    description: str | None = None
    subject_area: str | None = Field(default=None, max_length=150)
    author_name: str | None = Field(default=None, max_length=150)
    year_from: int | None = Field(default=None, ge=1800, le=2100)
    year_to: int | None = Field(default=None, ge=1800, le=2100)
    preferred_sources: list[str] | None = None
    max_papers: int | None = Field(default=None, ge=1, le=500)

    @field_validator("name", "research_topic")
    @classmethod
    def strip_optional_text(cls, value: str | None) -> str | None:
        """Ensure provided text fields are not blank whitespace."""
        if value is None:
            return None
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("Field cannot be blank.")
        return cleaned

    @model_validator(mode="after")
    def validate_year_range(self) -> "ProjectUpdate":
        """Ensure year_from is not greater than year_to when both are supplied."""
        if (
            self.year_from is not None
            and self.year_to is not None
            and self.year_from > self.year_to
        ):
            raise ValueError("year_from must be less than or equal to year_to.")
        return self


class ProjectResponse(BaseModel):
    """Serialized ResearchProject record."""

    model_config = ConfigDict(from_attributes=True)

    id: int
    name: str
    research_topic: str
    description: str | None
    subject_area: str | None
    author_name: str | None
    year_from: int | None
    year_to: int | None
    preferred_sources: list[str]
    max_papers: int
    created_at: datetime
    updated_at: datetime


class ProjectDetailResponse(ProjectResponse):
    """ResearchProject response enriched with related record counts."""

    total_papers: int = 0
    selected_papers: int = 0
    search_history_count: int = 0
    report_count: int = 0


class ProjectListResponse(BaseModel):
    """Paginated list of ResearchProject records."""

    items: list[ProjectResponse]
    total: int


class SearchHistoryCreate(BaseModel):
    """Payload to record a search query for a ResearchProject."""

    query: str = Field(..., min_length=1, max_length=500)
    source: str = Field(default="all", min_length=1, max_length=50)
    filters: dict | None = None
    results_count: int = Field(default=0, ge=0)

    @field_validator("query")
    @classmethod
    def strip_query(cls, value: str) -> str:
        """Ensure search query is not blank."""
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("Search query cannot be blank.")
        return cleaned


class SearchHistoryResponse(BaseModel):
    """Serialized SearchHistory record."""

    model_config = ConfigDict(from_attributes=True)

    id: int
    project_id: int
    query: str
    source: str
    filters: dict | None
    results_count: int
    searched_at: datetime
