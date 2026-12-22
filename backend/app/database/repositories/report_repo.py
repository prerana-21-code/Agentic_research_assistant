"""Repository for Report metadata persistence."""

from sqlalchemy import select
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session

from app.core.exceptions import NotFoundError
from app.database.models import Report, ResearchProject


class ReportRepository:
    """Handles CRUD for Report metadata records (without file-system side effects)."""

    def __init__(self, db: Session) -> None:
        self.db = db

    def create(
        self,
        *,
        project_id: int,
        title: str,
        author_name: str | None = None,
        file_path: str | None = None,
        status: str = "pending",
        paper_count: int = 0,
    ) -> Report:
        """Create a new Report metadata record for an existing project."""
        if self.db.get(ResearchProject, project_id) is None:
            raise NotFoundError(f"ResearchProject {project_id} not found.")

        report = Report(
            project_id=project_id,
            title=title,
            author_name=author_name,
            file_path=file_path,
            status=status,
            paper_count=paper_count,
        )
        try:
            self.db.add(report)
            self.db.commit()
            self.db.refresh(report)
            return report
        except SQLAlchemyError:
            self.db.rollback()
            raise

    def get_by_id(self, report_id: int) -> Report:
        """Return a Report metadata record by ID or raise NotFoundError."""
        report = self.db.get(Report, report_id)
        if report is None:
            raise NotFoundError(f"Report {report_id} not found.")
        return report

    def list_by_project(self, project_id: int) -> list[Report]:
        """List Report metadata records for a ResearchProject, newest first."""
        if self.db.get(ResearchProject, project_id) is None:
            raise NotFoundError(f"ResearchProject {project_id} not found.")

        stmt = (
            select(Report)
            .where(Report.project_id == project_id)
            .order_by(Report.created_at.desc(), Report.id.desc())
        )
        return list(self.db.scalars(stmt).all())

    def update(self, report_id: int, updates: dict) -> Report:
        """Update Report metadata fields such as status, file_path, or paper_count."""
        report = self.get_by_id(report_id)
        for field, value in updates.items():
            setattr(report, field, value)
        try:
            self.db.commit()
            self.db.refresh(report)
            return report
        except SQLAlchemyError:
            self.db.rollback()
            raise

    def delete_record(self, report_id: int) -> None:
        """Delete only the Report database record; never deletes physical PDF files."""
        report = self.get_by_id(report_id)
        try:
            self.db.delete(report)
            self.db.commit()
        except SQLAlchemyError:
            self.db.rollback()
            raise
