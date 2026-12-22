"""Repository for PaperVectorIndex ChromaDB synchronization state."""

from datetime import datetime, timezone
import re

from sqlalchemy import select
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session

from app.core.exceptions import NotFoundError
from app.database.models import Paper, PaperVectorIndex, SelectedPaper

_ABS_WIN_PATH_RE = re.compile(r"[A-Za-z]:\\[^\s'\"]+")
_ABS_UNIX_PATH_RE = re.compile(r"/(?:home|Users|var|tmp|etc|opt|srv)/[^\s'\"]+")
_MAX_ERROR_LENGTH = 1000


def sanitize_index_error(message: str | None) -> str | None:
    """Strip filesystem paths and truncate error details before SQLite persistence."""
    if not message:
        return None
    cleaned = _ABS_WIN_PATH_RE.sub("<path>", str(message))
    cleaned = _ABS_UNIX_PATH_RE.sub("<path>", cleaned).strip()
    if len(cleaned) > _MAX_ERROR_LENGTH:
        cleaned = f"{cleaned[: _MAX_ERROR_LENGTH - 3]}..."
    return cleaned or None


class VectorIndexRepository:
    """Manages short-lived SQLite transactions for PaperVectorIndex status rows."""

    def __init__(self, db: Session) -> None:
        self.db = db

    def get_by_paper_id(self, paper_id: int) -> PaperVectorIndex | None:
        """Return PaperVectorIndex for a Paper ID if it exists."""
        return self.db.scalar(
            select(PaperVectorIndex).where(PaperVectorIndex.paper_id == paper_id)
        )

    def get_or_create_for_paper(self, paper_id: int) -> tuple[PaperVectorIndex, bool]:
        """Return existing PaperVectorIndex or initialize one with pending status."""
        if self.db.get(Paper, paper_id) is None:
            raise NotFoundError(f"Paper {paper_id} not found.")

        existing = self.get_by_paper_id(paper_id)
        if existing is not None:
            return existing, False

        record = PaperVectorIndex(paper_id=paper_id)
        try:
            self.db.add(record)
            self.db.commit()
            self.db.refresh(record)
            return record, True
        except SQLAlchemyError:
            self.db.rollback()
            raise

    def update_status(
        self,
        paper_id: int,
        *,
        embedding_status: str,
        indexed_chunk_count: int | None = None,
        embedding_model: str | None = None,
        error_message: str | None = None,
        clear_error: bool = False,
        mark_indexed: bool = False,
        clear_indexed_at: bool = False,
    ) -> PaperVectorIndex:
        """Persist vector indexing status updates in an atomic transaction."""
        record, _ = self.get_or_create_for_paper(paper_id)
        record.embedding_status = embedding_status

        if indexed_chunk_count is not None:
            record.indexed_chunk_count = indexed_chunk_count
        if embedding_model is not None:
            record.embedding_model = embedding_model

        if clear_error:
            record.error_message = None
        elif error_message is not None:
            record.error_message = sanitize_index_error(error_message)

        if clear_indexed_at:
            record.indexed_at = None
        elif mark_indexed:
            record.indexed_at = datetime.now(timezone.utc)

        try:
            self.db.commit()
            self.db.refresh(record)
            return record
        except SQLAlchemyError:
            self.db.rollback()
            raise

    def list_by_project(
        self,
        project_id: int,
        *,
        selected_only: bool = True,
    ) -> list[PaperVectorIndex]:
        """List PaperVectorIndex rows for papers associated with a project."""
        stmt = (
            select(PaperVectorIndex)
            .join(SelectedPaper, SelectedPaper.paper_id == PaperVectorIndex.paper_id)
            .where(SelectedPaper.project_id == project_id)
        )
        if selected_only:
            stmt = stmt.where(SelectedPaper.is_selected.is_(True))
        stmt = stmt.order_by(PaperVectorIndex.paper_id.asc())
        return list(self.db.scalars(stmt).all())

    def delete_record(self, paper_id: int) -> PaperVectorIndex | None:
        """Delete only the PaperVectorIndex metadata row if present."""
        record = self.get_by_paper_id(paper_id)
        if record is None:
            return None
        try:
            self.db.delete(record)
            self.db.commit()
            return record
        except SQLAlchemyError:
            self.db.rollback()
            raise
