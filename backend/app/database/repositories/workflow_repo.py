"""Repository for additive SQLite persistence of multi-agent WorkflowRun records."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from sqlalchemy import func, select
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session

from app.core.config import Settings, get_settings
from app.core.exceptions import NotFoundError
from app.core.sanitization import sanitize_workflow_error
from app.database.models import ResearchProject, WorkflowRun

if TYPE_CHECKING:
    from app.agents.schemas import ResearchWorkflowResult


def _sanitize_json_value(value: Any, settings: Settings) -> Any:
    """Recursively strip secrets, bearer tokens, and host paths before persisting JSON."""
    if isinstance(value, str):
        return sanitize_workflow_error(value, settings)
    if isinstance(value, list):
        return [_sanitize_json_value(item, settings) for item in value]
    if isinstance(value, dict):
        return {k: _sanitize_json_value(v, settings) for k, v in value.items()}
    return value


class WorkflowRepository:
    """Handles short-lived CRUD for persisted multi-agent WorkflowRun records."""

    def __init__(self, db: Session) -> None:
        self.db = db

    def create(
        self,
        *,
        project_id: int,
        status: str,
        query_focus: str,
        provider: str,
        model: str,
        is_mock: bool,
        selected_paper_count: int = 0,
        result_json: dict[str, Any] | None = None,
        warnings_json: list[str] | None = None,
        diagnostics_json: dict[str, Any] | None = None,
        error_message: str | None = None,
        settings: Settings | None = None,
    ) -> WorkflowRun:
        """Persist a WorkflowRun record for an existing ResearchProject with secret/path scrubbing."""
        if self.db.get(ResearchProject, project_id) is None:
            raise NotFoundError(f"ResearchProject {project_id} not found.")

        resolved_settings = settings or get_settings()
        safe_query = sanitize_workflow_error(query_focus.strip(), resolved_settings)[:2000]
        safe_warnings = [
            sanitize_workflow_error(str(w), resolved_settings)
            for w in (warnings_json or [])
        ]
        safe_result = (
            _sanitize_json_value(result_json, resolved_settings)
            if result_json is not None
            else None
        )
        safe_diag = (
            _sanitize_json_value(diagnostics_json, resolved_settings)
            if diagnostics_json is not None
            else None
        )
        safe_error = (
            sanitize_workflow_error(error_message, resolved_settings)
            if error_message
            else None
        )

        record = WorkflowRun(
            project_id=project_id,
            status=status.strip(),
            query_focus=safe_query,
            provider=provider.strip()[:60],
            model=model.strip()[:200],
            is_mock=bool(is_mock),
            selected_paper_count=max(0, int(selected_paper_count)),
            result_json=safe_result,
            warnings_json=safe_warnings,
            diagnostics_json=safe_diag,
            error_message=safe_error,
        )
        try:
            self.db.add(record)
            self.db.commit()
            self.db.refresh(record)
            return record
        except SQLAlchemyError:
            self.db.rollback()
            raise

    def create_from_result(
        self,
        *,
        project_id: int,
        result: ResearchWorkflowResult,
        provider: str,
        model: str,
        is_mock: bool,
        settings: Settings | None = None,
    ) -> WorkflowRun:
        """Persist a completed, partial_failure, or insufficient_evidence ResearchWorkflowResult."""
        traces = result.diagnostics.stage_traces
        effective_provider = traces[-1].provider if traces else provider
        effective_model = (
            result.diagnostics.models_used[-1]
            if result.diagnostics.models_used
            else model
        )
        effective_is_mock = any(t.is_mock for t in traces) if traces else is_mock

        return self.create(
            project_id=project_id,
            status=result.status,
            query_focus=result.research_goal,
            provider=effective_provider,
            model=effective_model,
            is_mock=effective_is_mock,
            selected_paper_count=len(result.selected_paper_ids),
            result_json=result.model_dump(mode="json"),
            warnings_json=list(result.warnings),
            diagnostics_json=result.diagnostics.model_dump(mode="json"),
            error_message=None,
            settings=settings,
        )

    def create_failed_run(
        self,
        *,
        project_id: int,
        query_focus: str,
        provider: str,
        model: str,
        is_mock: bool,
        error_message: str,
        selected_paper_count: int = 0,
        diagnostics_json: dict[str, Any] | None = None,
        settings: Settings | None = None,
    ) -> WorkflowRun:
        """Persist a sanitized failed WorkflowRun audit record with available telemetry."""
        return self.create(
            project_id=project_id,
            status="failed",
            query_focus=query_focus,
            provider=provider,
            model=model,
            is_mock=is_mock,
            selected_paper_count=selected_paper_count,
            result_json=None,
            warnings_json=[error_message],
            diagnostics_json=diagnostics_json,
            error_message=error_message,
            settings=settings,
        )

    def get_by_id(self, workflow_id: int) -> WorkflowRun:
        """Return a WorkflowRun record by ID or raise NotFoundError."""
        record = self.db.get(WorkflowRun, workflow_id)
        if record is None:
            raise NotFoundError(f"WorkflowRun {workflow_id} not found.")
        return record

    def list_by_project(
        self,
        project_id: int,
        *,
        skip: int = 0,
        limit: int = 20,
    ) -> tuple[list[WorkflowRun], int]:
        """List WorkflowRun records for a project newest-first with total count."""
        if self.db.get(ResearchProject, project_id) is None:
            raise NotFoundError(f"ResearchProject {project_id} not found.")

        total = (
            self.db.scalar(
                select(func.count(WorkflowRun.id)).where(
                    WorkflowRun.project_id == project_id
                )
            )
            or 0
        )
        items = list(
            self.db.scalars(
                select(WorkflowRun)
                .where(WorkflowRun.project_id == project_id)
                .order_by(WorkflowRun.created_at.desc(), WorkflowRun.id.desc())
                .offset(skip)
                .limit(limit)
            ).all()
        )
        return items, total

    def delete_record(self, workflow_id: int) -> None:
        """Delete only the WorkflowRun database record; leaves project, papers, PDFs, and vectors intact."""
        record = self.get_by_id(workflow_id)
        try:
            self.db.delete(record)
            self.db.commit()
        except SQLAlchemyError:
            self.db.rollback()
            raise
