"""Pydantic schemas for Report metadata endpoints."""

from datetime import datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

ReportStatus = Literal["pending", "generated", "failed"]


class ReportCreate(BaseModel):
    """Payload to create a Report metadata record for a ResearchProject."""

    title: str = Field(..., min_length=1, max_length=300)
    author_name: str | None = Field(default=None, max_length=150)
    file_path: str | None = Field(default=None, max_length=500)
    status: ReportStatus = "pending"
    paper_count: int = Field(default=0, ge=0)

    @field_validator("title")
    @classmethod
    def strip_title(cls, value: str) -> str:
        """Ensure report title is not blank."""
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("Report title cannot be blank.")
        return cleaned


class ReportUpdate(BaseModel):
    """Payload to update Report metadata fields."""

    title: str | None = Field(default=None, min_length=1, max_length=300)
    author_name: str | None = Field(default=None, max_length=150)
    file_path: str | None = Field(default=None, max_length=500)
    status: ReportStatus | None = None
    paper_count: int | None = Field(default=None, ge=0)
    error_message: str | None = None


class ReportResponse(BaseModel):
    """Serialized Report metadata record."""

    model_config = ConfigDict(from_attributes=True)

    id: int
    project_id: int
    title: str
    author_name: str | None
    file_path: str | None
    status: str
    paper_count: int
    error_message: str | None
    created_at: datetime
    updated_at: datetime
