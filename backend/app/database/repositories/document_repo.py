"""Repository for PaperDocument ingestion status, URLs, and portable paths."""

from datetime import datetime, timezone

from sqlalchemy import func, or_, select
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session, selectinload

from app.core.exceptions import NotFoundError
from app.database.models import Paper, PaperDocument


class DocumentRepository:
    """Manages short-lived SQLite transactions for PaperDocument pipeline state."""

    def __init__(self, db: Session) -> None:
        self.db = db

    def get_by_paper_id(self, paper_id: int) -> PaperDocument | None:
        """Return PaperDocument for a Paper ID if it exists."""
        return self.db.scalar(
            select(PaperDocument).where(PaperDocument.paper_id == paper_id)
        )

    def get_or_create_for_paper(self, paper_id: int) -> tuple[PaperDocument, bool]:
        """Return existing PaperDocument or initialize one with pending statuses."""
        if self.db.get(Paper, paper_id) is None:
            raise NotFoundError(f"Paper {paper_id} not found.")

        existing = self.get_by_paper_id(paper_id)
        if existing is not None:
            return existing, False

        doc = PaperDocument(paper_id=paper_id)
        try:
            self.db.add(doc)
            self.db.commit()
            self.db.refresh(doc)
            return doc, True
        except SQLAlchemyError:
            self.db.rollback()
            raise

    def update_stage_states(
        self,
        paper_id: int,
        *,
        download_status: str | None = None,
        pdf_source_url: str | None = None,
        local_pdf_path: str | None = None,
        pdf_sha256: str | None = None,
        file_size_bytes: int | None = None,
        extraction_status: str | None = None,
        page_count: int | None = None,
        extracted_char_count: int | None = None,
        needs_ocr: bool | None = None,
        cleaning_status: str | None = None,
        chunking_status: str | None = None,
        chunks_file_path: str | None = None,
        chunk_count: int | None = None,
        failed_stage: str | None = None,
        clear_error: bool = False,
        error_message: str | None = None,
        mark_processed: bool = False,
    ) -> PaperDocument:
        """Persist stage-level processing results in an atomic transaction."""
        doc, _ = self.get_or_create_for_paper(paper_id)

        field_updates = {
            "download_status": download_status,
            "pdf_source_url": pdf_source_url,
            "local_pdf_path": local_pdf_path,
            "pdf_sha256": pdf_sha256,
            "file_size_bytes": file_size_bytes,
            "extraction_status": extraction_status,
            "page_count": page_count,
            "extracted_char_count": extracted_char_count,
            "needs_ocr": needs_ocr,
            "cleaning_status": cleaning_status,
            "chunking_status": chunking_status,
            "chunks_file_path": chunks_file_path,
            "chunk_count": chunk_count,
        }
        for attr, value in field_updates.items():
            if value is not None:
                setattr(doc, attr, value)

        if clear_error:
            doc.failed_stage = None
            doc.error_message = None
        else:
            if failed_stage is not None:
                doc.failed_stage = failed_stage
            if error_message is not None:
                doc.error_message = error_message

        if mark_processed:
            doc.processed_at = datetime.now(timezone.utc)

        try:
            self.db.commit()
            self.db.refresh(doc)
            return doc
        except SQLAlchemyError:
            self.db.rollback()
            raise

    def get_candidate_pdf_urls(self, paper_id: int) -> list[str]:
        """Return deduplicated open-access PDF URLs prioritizing Paper.pdf_url then PaperSources.

        Never returns URLs when the Paper is not marked open access.
        """
        paper = self.db.scalar(
            select(Paper)
            .options(selectinload(Paper.sources))
            .where(Paper.id == paper_id)
        )
        if paper is None:
            raise NotFoundError(f"Paper {paper_id} not found.")

        if not paper.is_open_access:
            return []

        candidates: list[str] = []
        if paper.pdf_url and paper.pdf_url.strip():
            candidates.append(paper.pdf_url.strip())

        for src in paper.sources:
            if src.source_pdf_url and src.source_pdf_url.strip():
                url = src.source_pdf_url.strip()
                if url not in candidates:
                    candidates.append(url)

        return candidates

    def count_file_references(self, relative_path: str) -> int:
        """Count PaperDocument rows referencing a relative PDF or JSONL path."""
        count = self.db.scalar(
            select(func.count(PaperDocument.id)).where(
                or_(
                    PaperDocument.local_pdf_path == relative_path,
                    PaperDocument.chunks_file_path == relative_path,
                )
            )
        )
        return int(count or 0)

    def delete_record(self, paper_id: int) -> PaperDocument | None:
        """Delete only the PaperDocument metadata row if present."""
        doc = self.get_by_paper_id(paper_id)
        if doc is None:
            return None
        try:
            self.db.delete(doc)
            self.db.commit()
            return doc
        except SQLAlchemyError:
            self.db.rollback()
            raise
