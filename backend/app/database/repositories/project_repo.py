"""Repository for ResearchProject and SearchHistory persistence."""

from sqlalchemy import func, select
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session

from app.core.exceptions import NotFoundError
from app.database.models import Report, ResearchProject, SearchHistory, SelectedPaper


class ProjectRepository:
    """Handles database transactions for research projects and search history."""

    def __init__(self, db: Session) -> None:
        self.db = db

    def create(
        self,
        *,
        name: str,
        research_topic: str,
        description: str | None = None,
        subject_area: str | None = None,
        author_name: str | None = None,
        year_from: int | None = None,
        year_to: int | None = None,
        preferred_sources: list[str] | None = None,
        max_papers: int = 25,
    ) -> ResearchProject:
        """Create and persist a new ResearchProject."""
        project = ResearchProject(
            name=name,
            research_topic=research_topic,
            description=description,
            subject_area=subject_area,
            author_name=author_name,
            year_from=year_from,
            year_to=year_to,
            preferred_sources=preferred_sources or ["openalex", "semantic_scholar"],
            max_papers=max_papers,
        )
        try:
            self.db.add(project)
            self.db.commit()
            self.db.refresh(project)
            return project
        except SQLAlchemyError:
            self.db.rollback()
            raise

    def get_by_id(self, project_id: int) -> ResearchProject:
        """Return a ResearchProject by ID or raise NotFoundError."""
        project = self.db.get(ResearchProject, project_id)
        if project is None:
            raise NotFoundError(f"ResearchProject {project_id} not found.")
        return project

    def list_projects(
        self, *, skip: int = 0, limit: int = 50
    ) -> tuple[list[ResearchProject], int]:
        """Return paginated ResearchProject rows ordered by newest first, plus total count."""
        total = self.db.scalar(select(func.count(ResearchProject.id))) or 0
        stmt = (
            select(ResearchProject)
            .order_by(ResearchProject.created_at.desc(), ResearchProject.id.desc())
            .offset(skip)
            .limit(limit)
        )
        items = list(self.db.scalars(stmt).all())
        return items, total

    def get_counts(self, project_id: int) -> dict[str, int]:
        """Return counts of linked papers, selected papers, searches, and reports."""
        total_papers = (
            self.db.scalar(
                select(func.count(SelectedPaper.id)).where(
                    SelectedPaper.project_id == project_id
                )
            )
            or 0
        )
        selected_papers = (
            self.db.scalar(
                select(func.count(SelectedPaper.id)).where(
                    SelectedPaper.project_id == project_id,
                    SelectedPaper.is_selected.is_(True),
                )
            )
            or 0
        )
        search_count = (
            self.db.scalar(
                select(func.count(SearchHistory.id)).where(
                    SearchHistory.project_id == project_id
                )
            )
            or 0
        )
        report_count = (
            self.db.scalar(
                select(func.count(Report.id)).where(Report.project_id == project_id)
            )
            or 0
        )
        return {
            "total_papers": total_papers,
            "selected_papers": selected_papers,
            "search_history_count": search_count,
            "report_count": report_count,
        }

    def update(self, project_id: int, updates: dict) -> ResearchProject:
        """Apply partial updates to an existing ResearchProject."""
        project = self.get_by_id(project_id)
        for field, value in updates.items():
            setattr(project, field, value)
        try:
            self.db.commit()
            self.db.refresh(project)
            return project
        except SQLAlchemyError:
            self.db.rollback()
            raise

    def delete(self, project_id: int) -> None:
        """Delete a ResearchProject and cascade project-scoped records only.

        Globally shared Paper rows are never deleted when a project is removed.
        """
        project = self.get_by_id(project_id)
        try:
            self.db.delete(project)
            self.db.commit()
        except SQLAlchemyError:
            self.db.rollback()
            raise

    def add_search_history(
        self,
        *,
        project_id: int,
        query: str,
        source: str = "all",
        filters: dict | None = None,
        results_count: int = 0,
        commit: bool = True,
    ) -> SearchHistory:
        """Persist a SearchHistory entry linked to an existing ResearchProject."""
        self.get_by_id(project_id)
        entry = SearchHistory(
            project_id=project_id,
            query=query,
            source=source,
            filters=filters,
            results_count=results_count,
        )
        self.db.add(entry)
        if not commit:
            self.db.flush()
            return entry
        try:
            self.db.commit()
            self.db.refresh(entry)
            return entry
        except SQLAlchemyError:
            self.db.rollback()
            raise

    def list_search_history(
        self, project_id: int, *, skip: int = 0, limit: int = 50
    ) -> list[SearchHistory]:
        """List SearchHistory records for a project, newest first."""
        self.get_by_id(project_id)
        stmt = (
            select(SearchHistory)
            .where(SearchHistory.project_id == project_id)
            .order_by(SearchHistory.searched_at.desc(), SearchHistory.id.desc())
            .offset(skip)
            .limit(limit)
        )
        return list(self.db.scalars(stmt).all())
