"""Repository for additive SQLite persistence of Version 1.0 ResearchAnalysisRun records."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from sqlalchemy import func, select
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session

from app.core.config import Settings, get_settings
from app.core.exceptions import NotFoundError
from app.core.sanitization import sanitize_workflow_error
from app.database.models import ResearchAnalysisRun, ResearchProject

if TYPE_CHECKING:
    from app.synthesis.schemas import ResearchAnalysisResult


def _sanitize_json_value(value: Any, settings: Settings) -> Any:
    """Recursively strip secrets, bearer tokens, and host paths before persisting JSON."""
    if isinstance(value, str):
        return sanitize_workflow_error(value, settings)
    if isinstance(value, list):
        return [_sanitize_json_value(item, settings) for item in value]
    if isinstance(value, dict):
        return {k: _sanitize_json_value(v, settings) for k, v in value.items()}
    return value


class ResearchResultRepository:
    """Handles short-lived CRUD for persisted Version 1.0 ResearchAnalysisRun records."""

    def __init__(self, db: Session) -> None:
        self.db = db

    def create(
        self,
        *,
        project_id: int,
        status: str,
        research_goal: str,
        provider: str,
        model: str,
        is_mock: bool,
        selected_paper_count: int = 0,
        analyzed_paper_count: int = 0,
        include_abstract_fallback: bool = False,
        result_json: dict[str, Any] | None = None,
        warnings_json: list[str] | None = None,
        diagnostics_json: dict[str, Any] | None = None,
        error_message: str | None = None,
        settings: Settings | None = None,
    ) -> ResearchAnalysisRun:
        """Persist a ResearchAnalysisRun record for an existing ResearchProject with scrubbing."""
        if self.db.get(ResearchProject, project_id) is None:
            raise NotFoundError(f"ResearchProject {project_id} not found.")

        resolved_settings = settings or get_settings()
        safe_goal = sanitize_workflow_error(research_goal.strip(), resolved_settings)[:2000]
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

        record = ResearchAnalysisRun(
            project_id=project_id,
            status=status.strip(),
            research_goal=safe_goal,
            provider=provider.strip()[:60],
            model=model.strip()[:200],
            is_mock=bool(is_mock),
            selected_paper_count=max(0, int(selected_paper_count)),
            analyzed_paper_count=max(0, int(analyzed_paper_count)),
            include_abstract_fallback=bool(include_abstract_fallback),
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
        result: ResearchAnalysisResult,
        settings: Settings | None = None,
    ) -> ResearchAnalysisRun:
        """Persist a completed or insufficient_evidence ResearchAnalysisResult."""
        analyzed_count = (
            len(result.synthesis.paper_analyses)
            if result.synthesis is not None
            else 0
        )
        return self.create(
            project_id=project_id,
            status=result.status,
            research_goal=result.research_goal,
            provider=result.diagnostics.provider,
            model=result.diagnostics.model,
            is_mock=result.diagnostics.is_mock,
            selected_paper_count=len(result.selected_paper_ids),
            analyzed_paper_count=analyzed_count,
            include_abstract_fallback=result.include_abstract_fallback,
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
        research_goal: str,
        provider: str,
        model: str,
        is_mock: bool,
        error_message: str,
        selected_paper_count: int = 0,
        include_abstract_fallback: bool = False,
        diagnostics_json: dict[str, Any] | None = None,
        settings: Settings | None = None,
    ) -> ResearchAnalysisRun:
        """Persist a sanitized failed ResearchAnalysisRun audit record."""
        return self.create(
            project_id=project_id,
            status="failed",
            research_goal=research_goal,
            provider=provider,
            model=model,
            is_mock=is_mock,
            selected_paper_count=selected_paper_count,
            analyzed_paper_count=0,
            include_abstract_fallback=include_abstract_fallback,
            result_json=None,
            warnings_json=[error_message],
            diagnostics_json=diagnostics_json,
            error_message=error_message,
            settings=settings,
        )

    def get_by_id(self, analysis_id: int) -> ResearchAnalysisRun:
        """Return a ResearchAnalysisRun record by ID or raise NotFoundError."""
        record = self.db.get(ResearchAnalysisRun, analysis_id)
        if record is None:
            raise NotFoundError(f"ResearchAnalysisRun {analysis_id} not found.")
        return record

    def list_by_project(
        self,
        project_id: int,
        *,
        skip: int = 0,
        limit: int = 20,
    ) -> tuple[list[ResearchAnalysisRun], int]:
        """List ResearchAnalysisRun records for a project newest-first with total count."""
        if self.db.get(ResearchProject, project_id) is None:
            raise NotFoundError(f"ResearchProject {project_id} not found.")

        total = (
            self.db.scalar(
                select(func.count(ResearchAnalysisRun.id)).where(
                    ResearchAnalysisRun.project_id == project_id
                )
            )
            or 0
        )
        items = list(
            self.db.scalars(
                select(ResearchAnalysisRun)
                .where(ResearchAnalysisRun.project_id == project_id)
                .order_by(
                    ResearchAnalysisRun.created_at.desc(),
                    ResearchAnalysisRun.id.desc(),
                )
                .offset(skip)
                .limit(limit)
            ).all()
        )
        return items, total

    def delete_record(self, analysis_id: int) -> None:
        """Delete only the ResearchAnalysisRun database record; leaves project, papers, PDFs, and workflows intact."""
        record = self.get_by_id(analysis_id)
        try:
            self.db.delete(record)
            self.db.commit()
        except SQLAlchemyError:
            self.db.rollback()
            raise
