"""Orchestration service coordinating PDF download, extraction, cleaning, and chunking."""

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
import re
from urllib.parse import quote, quote_plus

from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session, sessionmaker
from starlette.concurrency import run_in_threadpool

from app.core.config import PROJECT_ROOT, Settings, get_settings
from app.core.exceptions import AppError, ConflictError, NotFoundError
from app.core.logging import get_logger
from app.database.repositories import DocumentRepository, PaperRepository, ProjectRepository
from app.database.session import get_session_factory
from app.ingestion.chunker import (
    ChunkPaperMetadata,
    ChunkRecord,
    SentenceChunker,
)
from app.ingestion.pdf_downloader import (
    PDFDownloader,
    PDFDownloadResult,
    sanitize_url_for_logging,
)
from app.ingestion.pdf_extractor import PDFExtractionResult, PDFExtractor
from app.ingestion.text_cleaner import TextCleaner, TextCleaningResult
from app.schemas.ingestion import (
    ChunkListResponse,
    PaperDocumentResponse,
    PaperIngestResponse,
    ProjectIngestResponse,
)

logger = get_logger(__name__)

_ABS_WIN_PATH_RE = re.compile(r"[A-Za-z]:\\[^\s'\"]+")
_ABS_UNIX_PATH_RE = re.compile(r"/(?:home|Users|var|tmp|etc|opt|srv)/[^\s'\"]+")


@dataclass
class _PaperPreflight:
    """Short-lived DB snapshot collected before running network/CPU ingestion stages."""

    paper_id: int
    candidate_urls: list[str]
    metadata: ChunkPaperMetadata
    existing_chunking_status: str
    existing_chunks_file_path: str | None
    existing_local_pdf_path: str | None


class PaperIngestionService:
    """Coordinates Modules 4 stages per selected paper with non-blocking DB sessions."""

    def __init__(
        self,
        settings: Settings | None = None,
        *,
        session_factory_provider: Callable[[], sessionmaker[Session]] = get_session_factory,
        downloader: PDFDownloader | None = None,
        extractor: PDFExtractor | None = None,
        cleaner: TextCleaner | None = None,
        chunker: SentenceChunker | None = None,
    ) -> None:
        self.settings = settings or get_settings()
        self._session_factory_provider = session_factory_provider
        self.downloader = downloader or PDFDownloader(
            settings=self.settings,
            session_factory_provider=session_factory_provider,
        )
        self.extractor = extractor or PDFExtractor(settings=self.settings)
        self.cleaner = cleaner or TextCleaner()
        self.chunker = chunker or SentenceChunker(settings=self.settings)

    def _sanitize_error(self, message: str | None) -> str | None:
        """Remove absolute paths and any configured credentials from stored/returned errors."""
        if not message:
            return None
        cleaned = str(message)

        for path_prefix in (
            str(self.settings.data_dir.resolve()),
            str(self.settings.data_dir),
            str(PROJECT_ROOT.resolve()),
            str(PROJECT_ROOT),
        ):
            if path_prefix:
                cleaned = cleaned.replace(path_prefix, "<data>")

        cleaned = _ABS_WIN_PATH_RE.sub("<path>", cleaned)
        cleaned = _ABS_UNIX_PATH_RE.sub("<path>", cleaned)

        for secret in (
            self.settings.openalex_api_key,
            self.settings.semantic_scholar_api_key,
            self.settings.openalex_email,
        ):
            if secret:
                for variant in {secret, quote(secret, safe=""), quote_plus(secret)}:
                    if variant:
                        cleaned = cleaned.replace(variant, "[REDACTED]")
        return cleaned

    def _preflight_paper(self, project_id: int, paper_id: int) -> _PaperPreflight:
        """Verify project, paper, association, selection=True, and load metadata."""
        session_factory = self._session_factory_provider()
        with session_factory() as db:
            ProjectRepository(db).get_by_id(project_id)
            paper_repo = PaperRepository(db)
            paper = paper_repo.get_by_id(paper_id)
            link = paper_repo.get_project_paper(project_id, paper_id)
            if not link.is_selected:
                raise ConflictError(
                    f"Paper {paper_id} is not selected in ResearchProject {project_id}."
                )

            doc_repo = DocumentRepository(db)
            doc, _ = doc_repo.get_or_create_for_paper(paper_id)
            candidate_urls = doc_repo.get_candidate_pdf_urls(paper_id)

            metadata = ChunkPaperMetadata(
                paper_id=paper.id,
                title=paper.title,
                doi=paper.doi,
                publication_year=paper.publication_year,
                source=paper.source,
                source_ids=[
                    {"source": s.source, "source_paper_id": s.source_paper_id}
                    for s in paper.sources
                ],
            )
            return _PaperPreflight(
                paper_id=paper.id,
                candidate_urls=candidate_urls,
                metadata=metadata,
                existing_chunking_status=doc.chunking_status,
                existing_chunks_file_path=doc.chunks_file_path,
                existing_local_pdf_path=doc.local_pdf_path,
            )

    def _get_document_snapshot(self, project_id: int, paper_id: int) -> PaperDocumentResponse:
        """Verify project-paper association and return PaperDocumentResponse."""
        session_factory = self._session_factory_provider()
        with session_factory() as db:
            ProjectRepository(db).get_by_id(project_id)
            paper_repo = PaperRepository(db)
            paper_repo.get_by_id(paper_id)
            paper_repo.get_project_paper(project_id, paper_id)
            doc = DocumentRepository(db).get_by_paper_id(paper_id)
            if doc is None:
                raise NotFoundError(
                    f"Document processing record not found for Paper {paper_id}."
                )
            return PaperDocumentResponse.model_validate(doc)

    def _list_selected_paper_ids(self, project_id: int) -> list[int]:
        """Return ordered paper IDs currently selected in a ResearchProject."""
        session_factory = self._session_factory_provider()
        with session_factory() as db:
            ProjectRepository(db).get_by_id(project_id)
            links = PaperRepository(db).list_project_papers(
                project_id, selected_only=True
            )
            return [link.paper_id for link in links]

    def _update_document_states(
        self, paper_id: int, **kwargs
    ) -> PaperDocumentResponse:
        """Execute a short-lived PaperDocument state update and return serialized DTO."""
        if "error_message" in kwargs:
            kwargs["error_message"] = self._sanitize_error(kwargs["error_message"])
        session_factory = self._session_factory_provider()
        with session_factory() as db:
            doc = DocumentRepository(db).update_stage_states(paper_id, **kwargs)
            return PaperDocumentResponse.model_validate(doc)

    def _persist_final_chunks(
        self,
        *,
        paper_id: int,
        chunks: list[ChunkRecord],
    ) -> PaperDocumentResponse:
        """Atomically persist JSONL chunks and update PaperDocument in a single session."""
        session_factory = self._session_factory_provider()
        with session_factory() as db:
            _path, _rel, doc = self.chunker.persist_chunks_and_update_document(
                db,
                paper_id=paper_id,
                chunks=chunks,
                cleaning_status="cleaned",
            )
            return PaperDocumentResponse.model_validate(doc)

    def _check_reusable_chunks(
        self, preflight: _PaperPreflight
    ) -> PaperDocumentResponse | None:
        """Return current PaperDocumentResponse if valid JSONL chunks already exist."""
        if (
            preflight.existing_chunking_status != "chunked"
            or not preflight.existing_chunks_file_path
        ):
            return None
        try:
            chunks_path = self.settings.resolve_data_path(preflight.existing_chunks_file_path)
            if not chunks_path.is_file():
                return None
            records = self.chunker.read_chunks_jsonl(chunks_path)
            if not records:
                return None
        except Exception:
            return None

        session_factory = self._session_factory_provider()
        with session_factory() as db:
            doc = DocumentRepository(db).get_by_paper_id(preflight.paper_id)
            if doc is None:
                return None
            return PaperDocumentResponse.model_validate(doc)

    def _run_cpu_pipeline(
        self,
        pdf_path: Path,
        metadata: ChunkPaperMetadata,
    ) -> tuple[PDFExtractionResult, TextCleaningResult | None, list[ChunkRecord]]:
        """Run PyMuPDF extraction, text cleaning, and sentence chunking synchronously."""
        extraction = self.extractor.extract(pdf_path)
        if extraction.status != "extracted":
            return extraction, None, []

        cleaning = self.cleaner.clean_extraction(extraction)
        if cleaning.status != "cleaned":
            return extraction, cleaning, []

        chunks = self.chunker.chunk_pages(cleaning.pages, metadata)
        return extraction, cleaning, chunks

    async def ingest_paper(
        self,
        project_id: int,
        paper_id: int,
        *,
        force_redownload: bool = False,
        force_reprocess: bool = False,
    ) -> PaperIngestResponse:
        """Run the full 4-stage ingestion pipeline for one selected project paper."""
        preflight = await run_in_threadpool(self._preflight_paper, project_id, paper_id)

        if not force_redownload and not force_reprocess:
            reusable_doc = await run_in_threadpool(self._check_reusable_chunks, preflight)
            if reusable_doc is not None:
                return PaperIngestResponse(
                    project_id=project_id,
                    paper_id=paper_id,
                    status="completed",
                    reused_existing_chunks=True,
                    reused_existing_pdf=True,
                    document=reusable_doc,
                )

        has_preserved_chunks = (
            preflight.existing_chunking_status == "chunked"
            and preflight.existing_chunks_file_path is not None
        )

        # Stage 1: Download & validate open-access PDF (no DB transaction held open).
        download_result: PDFDownloadResult = await self.downloader.download_from_candidates(
            paper_id,
            preflight.candidate_urls,
            force_redownload=force_redownload,
        )

        if download_result.status != "downloaded" or download_result.local_pdf_path is None:
            doc_resp = await run_in_threadpool(
                self._update_document_states,
                paper_id,
                download_status=download_result.status,
                extraction_status=None if has_preserved_chunks else "skipped",
                cleaning_status=None if has_preserved_chunks else "skipped",
                chunking_status=None if has_preserved_chunks else "skipped",
                failed_stage="download",
                error_message=download_result.error_message
                or "PDF download did not succeed.",
            )
            outcome_status = (
                "skipped_closed_access"
                if download_result.status == "skipped_closed_access"
                else (
                    "unavailable"
                    if download_result.status == "unavailable"
                    else "failed"
                )
            )
            return PaperIngestResponse(
                project_id=project_id,
                paper_id=paper_id,
                status=outcome_status,
                document=doc_resp,
            )

        safe_source_url = (
            sanitize_url_for_logging(download_result.source_url)
            if download_result.source_url
            else None
        )
        await run_in_threadpool(
            self._update_document_states,
            paper_id,
            download_status="downloaded",
            pdf_source_url=safe_source_url,
            local_pdf_path=download_result.relative_pdf_path,
            pdf_sha256=download_result.pdf_sha256,
            file_size_bytes=download_result.file_size_bytes,
            clear_error=True,
        )

        # Stage 2-4 (CPU): Extraction, cleaning, chunking in threadpool.
        try:
            extraction, cleaning, chunks = await run_in_threadpool(
                self._run_cpu_pipeline,
                download_result.local_pdf_path,
                preflight.metadata,
            )
        except Exception as exc:
            err_msg = self._sanitize_error(f"Processing failed ({type(exc).__name__}): {exc}")
            doc_resp = await run_in_threadpool(
                self._update_document_states,
                paper_id,
                cleaning_status="failed",
                chunking_status="failed",
                failed_stage="chunking",
                error_message=err_msg,
            )
            return PaperIngestResponse(
                project_id=project_id,
                paper_id=paper_id,
                status="failed",
                reused_existing_pdf=download_result.reused_existing,
                document=doc_resp,
            )

        if extraction.status != "extracted":
            failed_stage = "extraction" if extraction.status == "failed" else None
            doc_resp = await run_in_threadpool(
                self._update_document_states,
                paper_id,
                extraction_status=extraction.status,
                page_count=extraction.page_count,
                extracted_char_count=extraction.extracted_char_count,
                needs_ocr=extraction.needs_ocr,
                cleaning_status=None if (has_preserved_chunks and failed_stage) else "skipped",
                chunking_status=None if (has_preserved_chunks and failed_stage) else "skipped",
                failed_stage=failed_stage,
                error_message=extraction.error_message,
                clear_error=(failed_stage is None),
                mark_processed=(extraction.status in {"needs_ocr", "empty"}),
            )
            outcome = (
                "needs_ocr"
                if extraction.status == "needs_ocr"
                else ("empty" if extraction.status == "empty" else "failed")
            )
            return PaperIngestResponse(
                project_id=project_id,
                paper_id=paper_id,
                status=outcome,
                reused_existing_pdf=download_result.reused_existing,
                document=doc_resp,
            )

        assert cleaning is not None
        if cleaning.status != "cleaned":
            doc_resp = await run_in_threadpool(
                self._update_document_states,
                paper_id,
                extraction_status="extracted",
                page_count=extraction.page_count,
                extracted_char_count=extraction.extracted_char_count,
                needs_ocr=False,
                cleaning_status="failed" if cleaning.status == "failed" else "skipped",
                chunking_status=None if has_preserved_chunks else "skipped",
                failed_stage="cleaning",
                error_message=cleaning.error_message
                or "No cleanable text remained after cleaning.",
            )
            return PaperIngestResponse(
                project_id=project_id,
                paper_id=paper_id,
                status="failed",
                reused_existing_pdf=download_result.reused_existing,
                document=doc_resp,
            )

        if not chunks:
            doc_resp = await run_in_threadpool(
                self._update_document_states,
                paper_id,
                extraction_status="extracted",
                page_count=extraction.page_count,
                extracted_char_count=extraction.extracted_char_count,
                needs_ocr=False,
                cleaning_status="cleaned",
                chunking_status=None if has_preserved_chunks else "failed",
                failed_stage="chunking",
                error_message="Chunker produced zero chunks from cleaned text.",
            )
            return PaperIngestResponse(
                project_id=project_id,
                paper_id=paper_id,
                status="failed",
                reused_existing_pdf=download_result.reused_existing,
                document=doc_resp,
            )

        # Final Stage: Atomic JSONL persistence + SQLite PaperDocument update.
        try:
            await run_in_threadpool(
                self._update_document_states,
                paper_id,
                extraction_status="extracted",
                page_count=extraction.page_count,
                extracted_char_count=extraction.extracted_char_count,
                needs_ocr=False,
            )
            final_doc = await run_in_threadpool(
                self._persist_final_chunks,
                paper_id=paper_id,
                chunks=chunks,
            )
        except (SQLAlchemyError, Exception) as exc:
            err_msg = self._sanitize_error(f"Chunk persistence failed: {exc}")
            logger.warning("Persistence failure for paper_id=%d: %s", paper_id, err_msg)
            try:
                doc_resp = await run_in_threadpool(
                    self._update_document_states,
                    paper_id,
                    chunking_status=None if has_preserved_chunks else "failed",
                    failed_stage="chunking",
                    error_message=err_msg,
                )
                return PaperIngestResponse(
                    project_id=project_id,
                    paper_id=paper_id,
                    status="failed",
                    reused_existing_pdf=download_result.reused_existing,
                    document=doc_resp,
                )
            except Exception as inner_exc:
                raise AppError(
                    self._sanitize_error(
                        f"Failed to persist document state ({type(inner_exc).__name__})."
                    )
                    or "Failed to persist document state.",
                    status_code=500,
                ) from exc

        return PaperIngestResponse(
            project_id=project_id,
            paper_id=paper_id,
            status="completed",
            reused_existing_chunks=False,
            reused_existing_pdf=download_result.reused_existing,
            document=final_doc,
        )

    async def ingest_project_selected_papers(
        self,
        project_id: int,
        *,
        force_redownload: bool = False,
        force_reprocess: bool = False,
    ) -> ProjectIngestResponse:
        """Ingest all selected papers for a project, isolating failures per paper."""
        selected_ids = await run_in_threadpool(self._list_selected_paper_ids, project_id)
        results: list[PaperIngestResponse] = []

        for pid in selected_ids:
            try:
                res = await self.ingest_paper(
                    project_id,
                    pid,
                    force_redownload=force_redownload,
                    force_reprocess=force_reprocess,
                )
                results.append(res)
            except Exception as exc:
                err_msg = self._sanitize_error(f"Paper ingestion failed: {exc}")
                logger.warning("Isolated failure for paper_id=%d in project_id=%d: %s", pid, project_id, err_msg)
                try:
                    doc_resp = await run_in_threadpool(
                        self._update_document_states,
                        pid,
                        failed_stage="chunking",
                        error_message=err_msg,
                    )
                except Exception:
                    doc_resp = await run_in_threadpool(self._get_document_snapshot, project_id, pid)
                results.append(
                    PaperIngestResponse(
                        project_id=project_id,
                        paper_id=pid,
                        status="failed",
                        document=doc_resp,
                    )
                )

        succeeded_count = sum(1 for r in results if r.status == "completed")
        needs_ocr_count = sum(1 for r in results if r.status == "needs_ocr")
        skipped_count = sum(
            1 for r in results if r.status in {"skipped_closed_access", "unavailable", "empty"}
        )
        failed_count = sum(1 for r in results if r.status == "failed")

        return ProjectIngestResponse(
            project_id=project_id,
            total_selected=len(selected_ids),
            succeeded_count=succeeded_count,
            needs_ocr_count=needs_ocr_count,
            skipped_or_unavailable_count=skipped_count,
            failed_count=failed_count,
            results=results,
        )

    async def get_document_status(
        self, project_id: int, paper_id: int
    ) -> PaperDocumentResponse:
        """Return PaperDocument processing statuses for a project-associated paper."""
        return await run_in_threadpool(self._get_document_snapshot, project_id, paper_id)

    def _read_paginated_chunks(
        self,
        project_id: int,
        paper_id: int,
        *,
        skip: int,
        limit: int,
    ) -> ChunkListResponse:
        doc = self._get_document_snapshot(project_id, paper_id)
        if not doc.chunks_file_path or doc.chunking_status != "chunked":
            raise NotFoundError(
                f"Chunks have not been generated yet for Paper {paper_id}."
            )
        chunks_path = self.settings.resolve_data_path(doc.chunks_file_path)
        if not chunks_path.is_file():
            raise NotFoundError(f"Chunk file for Paper {paper_id} is unavailable.")

        all_chunks = self.chunker.read_chunks_jsonl(chunks_path)
        total = len(all_chunks)
        sliced = all_chunks[skip : skip + limit]
        return ChunkListResponse(
            project_id=project_id,
            paper_id=paper_id,
            total=total,
            skip=skip,
            limit=limit,
            items=sliced,
        )

    async def get_paper_chunks(
        self,
        project_id: int,
        paper_id: int,
        *,
        skip: int = 0,
        limit: int = 50,
    ) -> ChunkListResponse:
        """Read and paginate stored JSONL chunks for a project-associated paper."""
        return await run_in_threadpool(
            self._read_paginated_chunks,
            project_id,
            paper_id,
            skip=skip,
            limit=limit,
        )
