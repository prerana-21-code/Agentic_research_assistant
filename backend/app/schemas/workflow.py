"""Pydantic API schemas for persisted Module 9 WorkflowRun execution and history."""

from datetime import datetime
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from app.agents.schemas import (
    ResearchWorkflowResult,
    WorkflowExecutionDiagnostics,
    WorkflowResultStatus,
)


class WorkflowErrorResponse(BaseModel):
    """Standardized sanitized error payload returned by workflow endpoints."""

    detail: str


class WorkflowRunSummaryResponse(BaseModel):
    """Lightweight persisted workflow metadata returned in list/history responses."""

    model_config = ConfigDict(extra="forbid")

    id: int
    project_id: int
    status: str
    query_focus: str
    provider: str
    model: str
    is_mock: bool
    selected_paper_count: int
    warnings: list[str] = Field(default_factory=list)
    diagnostics: WorkflowExecutionDiagnostics | None = None
    error_message: str | None = None
    created_at: datetime
    updated_at: datetime

    @classmethod
    def from_orm_record(cls, record: Any) -> "WorkflowRunSummaryResponse":
        """Map a SQLAlchemy WorkflowRun ORM instance into summary DTO."""
        diag = (
            WorkflowExecutionDiagnostics.model_validate(record.diagnostics_json)
            if record.diagnostics_json is not None
            else None
        )
        return cls(
            id=record.id,
            project_id=record.project_id,
            status=record.status,
            query_focus=record.query_focus,
            provider=record.provider,
            model=record.model,
            is_mock=record.is_mock,
            selected_paper_count=record.selected_paper_count,
            warnings=list(record.warnings_json or []),
            diagnostics=diag,
            error_message=record.error_message,
            created_at=record.created_at,
            updated_at=record.updated_at,
        )


class WorkflowRunDetailResponse(WorkflowRunSummaryResponse):
    """Detailed persisted WorkflowRun including complete ResearchWorkflowResult payload."""

    result: ResearchWorkflowResult | None = None

    @classmethod
    def from_orm_record(cls, record: Any) -> "WorkflowRunDetailResponse":
        """Map a SQLAlchemy WorkflowRun ORM instance into full detail DTO."""
        summary = WorkflowRunSummaryResponse.from_orm_record(record)
        parsed_result = (
            ResearchWorkflowResult.model_validate(record.result_json)
            if record.result_json is not None
            else None
        )
        return cls(
            **summary.model_dump(),
            result=parsed_result,
        )


class WorkflowRunExecuteResponse(BaseModel):
    """Response returned by POST /api/v1/projects/{project_id}/workflows."""

    model_config = ConfigDict(extra="forbid")

    workflow_id: int = Field(..., ge=1)
    project_id: int = Field(..., ge=1)
    status: WorkflowResultStatus
    created_at: datetime
    result: ResearchWorkflowResult


class WorkflowRunListResponse(BaseModel):
    """Paginated list of persisted WorkflowRun summaries for a ResearchProject."""

    model_config = ConfigDict(extra="forbid")

    project_id: int = Field(..., ge=1)
    total: int = Field(..., ge=0)
    skip: int = Field(..., ge=0)
    limit: int = Field(..., ge=1)
    items: list[WorkflowRunSummaryResponse] = Field(default_factory=list)
