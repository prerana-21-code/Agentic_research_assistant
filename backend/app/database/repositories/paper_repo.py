"""Repository for global Paper catalog and project-level SelectedPaper links."""

import re

from sqlalchemy import func, select
from sqlalchemy.exc import IntegrityError, SQLAlchemyError
from sqlalchemy.orm import Session, joinedload, selectinload

from app.core.exceptions import ConflictError, NotFoundError
from app.database.models import Paper, PaperSource, ResearchProject, SelectedPaper

_DOI_PREFIX_RE = re.compile(r"^(https?://(dx\.)?doi\.org/|doi:)\s*", re.IGNORECASE)
_NON_ALNUM_RE = re.compile(r"[^a-z0-9\s]+")
_WHITESPACE_RE = re.compile(r"\s+")


def normalize_doi(raw_doi: str | None) -> str | None:
    """Normalize a DOI string and convert blank values to None."""
    if raw_doi is None:
        return None
    cleaned = _DOI_PREFIX_RE.sub("", raw_doi.strip()).strip().lower()
    return cleaned or None


def normalize_title(raw_title: str) -> str:
    """Normalize a paper title into a lowercase signal for duplicate detection."""
    lowered = raw_title.strip().lower()
    alnum_only = _NON_ALNUM_RE.sub(" ", lowered)
    return _WHITESPACE_RE.sub(" ", alnum_only).strip()


class PaperRepository:
    """Handles persistence for Paper records and SelectedPaper associations."""

    def __init__(self, db: Session) -> None:
        self.db = db

    def get_by_id(self, paper_id: int) -> Paper:
        """Return a Paper by ID (with sources refreshed) or raise NotFoundError."""
        paper = self.db.scalar(
            select(Paper)
            .options(selectinload(Paper.sources))
            .execution_options(populate_existing=True)
            .where(Paper.id == paper_id)
        )
        if paper is None:
            raise NotFoundError(f"Paper {paper_id} not found.")
        return paper

    def find_by_doi(self, doi: str | None) -> Paper | None:
        """Look up a Paper by normalized DOI if a non-empty DOI is provided."""
        normalized = normalize_doi(doi)
        if normalized is None:
            return None
        return self.db.scalar(
            select(Paper)
            .options(selectinload(Paper.sources))
            .where(Paper.doi == normalized)
        )

    def find_by_source_id(
        self, source: str, source_paper_id: str | None
    ) -> Paper | None:
        """Look up a Paper via PaperSource first, falling back to legacy Paper columns."""
        if not source_paper_id or not source_paper_id.strip():
            return None
        clean_source = source.strip().lower()
        clean_external_id = source_paper_id.strip()

        source_row = self.db.scalar(
            select(PaperSource).where(
                PaperSource.source == clean_source,
                PaperSource.source_paper_id == clean_external_id,
            )
        )
        if source_row is not None:
            return self.get_by_id(source_row.paper_id)

        return self.db.scalar(
            select(Paper)
            .options(selectinload(Paper.sources))
            .where(
                Paper.source == clean_source,
                Paper.source_paper_id == clean_external_id,
            )
        )

    def upsert_paper_source(
        self,
        *,
        paper: Paper,
        source: str,
        source_paper_id: str | None,
        source_url: str | None = None,
        source_pdf_url: str | None = None,
        citation_count: int | None = None,
        raw_metadata: dict | None = None,
        commit: bool = True,
    ) -> PaperSource | None:
        """Attach or update independent source provenance on a canonical Paper."""
        if not source_paper_id or not source_paper_id.strip():
            return None

        clean_source = source.strip().lower()
        clean_external_id = source_paper_id.strip()

        existing = self.db.scalar(
            select(PaperSource).where(
                PaperSource.source == clean_source,
                PaperSource.source_paper_id == clean_external_id,
            )
        )
        if existing is not None:
            if existing.paper_id != paper.id:
                raise ConflictError(
                    f"Source ID ({clean_source}, {clean_external_id}) already belongs to Paper {existing.paper_id}."
                )
            if source_url is not None:
                existing.source_url = source_url
            if source_pdf_url is not None:
                existing.source_pdf_url = source_pdf_url
            if citation_count is not None:
                existing.citation_count = citation_count
            if raw_metadata is not None:
                existing.raw_metadata = raw_metadata
            record = existing
        else:
            record = PaperSource(
                paper_id=paper.id,
                source=clean_source,
                source_paper_id=clean_external_id,
                source_url=source_url,
                source_pdf_url=source_pdf_url,
                citation_count=citation_count,
                raw_metadata=raw_metadata,
            )
            self.db.add(record)

        if commit:
            try:
                self.db.commit()
                self.db.refresh(record)
                self.db.expire(paper, ["sources"])
            except IntegrityError as exc:
                self.db.rollback()
                raise ConflictError("PaperSource conflicts with an existing source ID.") from exc
            except SQLAlchemyError:
                self.db.rollback()
                raise
        return record

    def find_potential_duplicates_by_title(self, title: str) -> list[Paper]:
        """Return papers sharing a normalized title as a duplicate-detection signal."""
        norm = normalize_title(title)
        if not norm:
            return []
        stmt = select(Paper).where(Paper.normalized_title == norm)
        return list(self.db.scalars(stmt).all())

    def create_or_get_paper(
        self,
        *,
        title: str,
        authors: list[str] | None = None,
        abstract: str | None = None,
        doi: str | None = None,
        publication_year: int | None = None,
        venue: str | None = None,
        source: str = "manual",
        source_paper_id: str | None = None,
        url: str | None = None,
        pdf_url: str | None = None,
        is_open_access: bool = False,
        citation_count: int | None = None,
        raw_metadata: dict | None = None,
    ) -> tuple[Paper, bool]:
        """Insert a Paper or return an existing match by DOI or source external ID.

        Also records independent provenance in PaperSource without merging
        citation counts across sources onto Paper.citation_count.

        Returns:
            Tuple of (paper, created) where created is True if a new row was inserted.
        """
        clean_doi = normalize_doi(doi)
        clean_source = source.strip().lower() if source else "manual"
        clean_external_id = (
            source_paper_id.strip()
            if source_paper_id and source_paper_id.strip()
            else None
        )

        existing = self.find_by_doi(clean_doi)
        if existing is None:
            existing = self.find_by_source_id(clean_source, clean_external_id)
        if existing is not None:
            if clean_external_id is not None:
                self.upsert_paper_source(
                    paper=existing,
                    source=clean_source,
                    source_paper_id=clean_external_id,
                    source_url=url,
                    source_pdf_url=pdf_url,
                    citation_count=citation_count,
                    raw_metadata=raw_metadata,
                    commit=True,
                )
            return self.get_by_id(existing.id), False

        paper = Paper(
            title=title.strip(),
            normalized_title=normalize_title(title),
            authors=authors or [],
            abstract=abstract,
            doi=clean_doi,
            publication_year=publication_year,
            venue=venue,
            source=clean_source,
            source_paper_id=clean_external_id,
            url=url,
            pdf_url=pdf_url,
            is_open_access=is_open_access,
            citation_count=citation_count,
        )
        try:
            self.db.add(paper)
            self.db.flush()
            if clean_external_id is not None:
                self.upsert_paper_source(
                    paper=paper,
                    source=clean_source,
                    source_paper_id=clean_external_id,
                    source_url=url,
                    source_pdf_url=pdf_url,
                    citation_count=citation_count,
                    raw_metadata=raw_metadata,
                    commit=False,
                )
            self.db.commit()
            return self.get_by_id(paper.id), True
        except IntegrityError as exc:
            self.db.rollback()
            raise ConflictError("Paper conflicts with an existing DOI or source ID.") from exc
        except SQLAlchemyError:
            self.db.rollback()
            raise

    def list_papers(
        self, *, query: str | None = None, skip: int = 0, limit: int = 50
    ) -> tuple[list[Paper], int]:
        """List papers in the global catalog with optional title substring filter."""
        stmt = select(Paper).options(selectinload(Paper.sources))
        count_stmt = select(func.count(Paper.id))
        if query and query.strip():
            pattern = f"%{normalize_title(query)}%"
            stmt = stmt.where(Paper.normalized_title.like(pattern))
            count_stmt = count_stmt.where(Paper.normalized_title.like(pattern))

        total = self.db.scalar(count_stmt) or 0
        items = list(
            self.db.scalars(
                stmt.order_by(Paper.created_at.desc(), Paper.id.desc())
                .offset(skip)
                .limit(limit)
            ).all()
        )
        return items, total

    def attach_to_project(
        self,
        *,
        project_id: int,
        paper_id: int,
        is_selected: bool = True,
        notes: str | None = None,
    ) -> SelectedPaper:
        """Associate an existing Paper with a ResearchProject without duplicates."""
        if self.db.get(ResearchProject, project_id) is None:
            raise NotFoundError(f"ResearchProject {project_id} not found.")
        if self.db.get(Paper, paper_id) is None:
            raise NotFoundError(f"Paper {paper_id} not found.")

        existing = self.db.scalar(
            select(SelectedPaper).where(
                SelectedPaper.project_id == project_id,
                SelectedPaper.paper_id == paper_id,
            )
        )
        if existing is not None:
            raise ConflictError(
                f"Paper {paper_id} is already associated with ResearchProject {project_id}."
            )

        link = SelectedPaper(
            project_id=project_id,
            paper_id=paper_id,
            is_selected=is_selected,
            notes=notes,
        )
        try:
            self.db.add(link)
            self.db.commit()
            self.db.refresh(link)
            return link
        except IntegrityError as exc:
            self.db.rollback()
            raise ConflictError(
                f"Paper {paper_id} is already associated with ResearchProject {project_id}."
            ) from exc
        except SQLAlchemyError:
            self.db.rollback()
            raise

    def list_project_papers(
        self, project_id: int, *, selected_only: bool = False
    ) -> list[SelectedPaper]:
        """List SelectedPaper entries (with Paper loaded) for a ResearchProject."""
        if self.db.get(ResearchProject, project_id) is None:
            raise NotFoundError(f"ResearchProject {project_id} not found.")

        stmt = (
            select(SelectedPaper)
            .options(joinedload(SelectedPaper.paper).selectinload(Paper.sources))
            .where(SelectedPaper.project_id == project_id)
        )
        if selected_only:
            stmt = stmt.where(SelectedPaper.is_selected.is_(True))

        stmt = stmt.order_by(SelectedPaper.added_at.desc(), SelectedPaper.id.desc())
        return list(self.db.scalars(stmt).all())

    def get_project_paper(self, project_id: int, paper_id: int) -> SelectedPaper:
        """Return the SelectedPaper association for (project_id, paper_id)."""
        link = self.db.scalar(
            select(SelectedPaper)
            .options(joinedload(SelectedPaper.paper).selectinload(Paper.sources))
            .execution_options(populate_existing=True)
            .where(
                SelectedPaper.project_id == project_id,
                SelectedPaper.paper_id == paper_id,
            )
        )
        if link is None:
            raise NotFoundError(
                f"Paper {paper_id} is not associated with ResearchProject {project_id}."
            )
        return link

    def update_selection(
        self,
        *,
        project_id: int,
        paper_id: int,
        is_selected: bool | None = None,
        notes: str | None = None,
        update_notes: bool = False,
    ) -> SelectedPaper:
        """Update is_selected (e.g., False when deselected) or notes for a project paper."""
        link = self.get_project_paper(project_id, paper_id)
        if is_selected is not None:
            link.is_selected = is_selected
        if update_notes:
            link.notes = notes
        try:
            self.db.commit()
            self.db.refresh(link)
            return link
        except SQLAlchemyError:
            self.db.rollback()
            raise

    def unlink_from_project(self, project_id: int, paper_id: int) -> None:
        """Remove the SelectedPaper association while keeping the global Paper intact."""
        link = self.get_project_paper(project_id, paper_id)
        try:
            self.db.delete(link)
            self.db.commit()
        except SQLAlchemyError:
            self.db.rollback()
            raise

    def find_existing_title_map(self, normalized_titles: list[str]) -> dict[str, list[int]]:
        """Map normalized titles to existing Paper IDs for duplicate-signal warnings."""
        clean_titles = [t for t in set(normalized_titles) if t]
        if not clean_titles:
            return {}
        rows = self.db.execute(
            select(Paper.normalized_title, Paper.id).where(
                Paper.normalized_title.in_(clean_titles)
            )
        ).all()
        mapping: dict[str, list[int]] = {}
        for norm_title, paper_id in rows:
            mapping.setdefault(norm_title, []).append(paper_id)
        return mapping

    def upsert_canonical_paper_in_tx(
        self,
        *,
        title: str,
        normalized_title: str,
        authors: list[str],
        abstract: str | None,
        doi: str | None,
        publication_year: int | None,
        venue: str | None,
        primary_source: str,
        primary_source_paper_id: str | None,
        url: str | None,
        pdf_url: str | None,
        is_open_access: bool,
        sources: list[dict],
    ) -> tuple[Paper, bool]:
        """Insert or enrich a canonical Paper and its PaperSource rows within an open transaction.

        Does NOT commit; caller controls the transaction boundary.
        Never merges or overwrites Paper.citation_count across sources.
        """
        clean_doi = normalize_doi(doi)
        existing = self.find_by_doi(clean_doi)
        if existing is None:
            for src in sources:
                existing = self.find_by_source_id(src["source"], src["source_paper_id"])
                if existing is not None:
                    break

        if existing is not None:
            if not existing.doi and clean_doi:
                existing.doi = clean_doi
            if not existing.authors and authors:
                existing.authors = authors
            if not existing.abstract and abstract:
                existing.abstract = abstract
            if existing.publication_year is None and publication_year is not None:
                existing.publication_year = publication_year
            if not existing.venue and venue:
                existing.venue = venue
            if not existing.url and url:
                existing.url = url
            if not existing.pdf_url and pdf_url:
                existing.pdf_url = pdf_url
            if is_open_access and not existing.is_open_access:
                existing.is_open_access = True

            for src in sources:
                self.upsert_paper_source(
                    paper=existing,
                    source=src["source"],
                    source_paper_id=src["source_paper_id"],
                    source_url=src.get("source_url"),
                    source_pdf_url=src.get("source_pdf_url"),
                    citation_count=src.get("citation_count"),
                    raw_metadata=src.get("raw_metadata"),
                    commit=False,
                )
            self.db.flush()
            self.db.expire(existing, ["sources"])
            return existing, False

        initial_citation = sources[0].get("citation_count") if sources else None
        paper = Paper(
            title=title.strip(),
            normalized_title=normalized_title,
            authors=authors,
            abstract=abstract,
            doi=clean_doi,
            publication_year=publication_year,
            venue=venue,
            source=primary_source,
            source_paper_id=primary_source_paper_id,
            url=url,
            pdf_url=pdf_url,
            is_open_access=is_open_access,
            citation_count=initial_citation,
        )
        self.db.add(paper)
        self.db.flush()

        for src in sources:
            self.upsert_paper_source(
                paper=paper,
                source=src["source"],
                source_paper_id=src["source_paper_id"],
                source_url=src.get("source_url"),
                source_pdf_url=src.get("source_pdf_url"),
                citation_count=src.get("citation_count"),
                raw_metadata=src.get("raw_metadata"),
                commit=False,
            )
        self.db.flush()
        self.db.expire(paper, ["sources"])
        return paper, True

    def ensure_project_link_in_tx(
        self,
        *,
        project_id: int,
        paper_id: int,
        default_is_selected: bool = False,
    ) -> tuple[SelectedPaper, bool]:
        """Return existing SelectedPaper link (preserving is_selected) or create one."""
        existing = self.db.scalar(
            select(SelectedPaper).where(
                SelectedPaper.project_id == project_id,
                SelectedPaper.paper_id == paper_id,
            )
        )
        if existing is not None:
            return existing, False

        link = SelectedPaper(
            project_id=project_id,
            paper_id=paper_id,
            is_selected=default_is_selected,
        )
        self.db.add(link)
        self.db.flush()
        return link, True
