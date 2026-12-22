"""Module 5 orchestration service for JSONL vector indexing, status reporting, and semantic search."""

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
import re
from urllib.parse import quote, quote_plus

from sqlalchemy.orm import Session, sessionmaker
from starlette.concurrency import run_in_threadpool

from app.core.config import PROJECT_ROOT, Settings, get_settings
from app.core.exceptions import NotFoundError
from app.core.logging import get_logger
from app.database.repositories import (
    DocumentRepository,
    PaperRepository,
    ProjectRepository,
    VectorIndexRepository,
)
from app.database.session import get_session_factory
from app.ingestion.chunker import ChunkRecord, SentenceChunker
from app.retrieval.embeddings import EmbeddingService
from app.retrieval.vector_store import ChromaVectorStore, VectorSearchHit
from app.schemas.retrieval import (
    PaperIndexItemResult,
    PaperIndexStatusResponse,
    PaperVectorIndexResponse,
    ProjectIndexResponse,
    ProjectIndexStatusResponse,
    ProjectPaperIndexStatusItem,
    SemanticSearchHitResponse,
    SemanticSearchRequest,
    SemanticSearchResponse,
)

logger = get_logger(__name__)

_ABS_WIN_PATH_RE = re.compile(r"[A-Za-z]:\\[^\s'\"]+")
_ABS_UNIX_PATH_RE = re.compile(r"/(?:home|Users|var|tmp|etc|opt|srv)/[^\s'\"]+")


@dataclass(frozen=True)
class _PaperIndexCandidate:
    """Short-lived SQLite snapshot of one selected paper's chunk & index state."""

    paper_id: int
    chunking_status: str | None
    chunks_file_path: str | None
    doc_chunk_count: int
    existing_embedding_status: str | None
    existing_indexed_chunk_count: int
    existing_embedding_model: str | None


class VectorIndexingService:
    """Coordinates JSONL chunk reading, embedding generation, ChromaDB storage, and semantic search."""

    def __init__(
        self,
        settings: Settings | None = None,
        *,
        session_factory_provider: Callable[[], sessionmaker[Session]] = get_session_factory,
        embedding_service: EmbeddingService | None = None,
        vector_store: ChromaVectorStore | None = None,
    ) -> None:
        self.settings = settings or get_settings()
        self._session_factory_provider = session_factory_provider
        self.embedding_service = embedding_service or EmbeddingService(settings=self.settings)
        self.vector_store = vector_store or ChromaVectorStore(settings=self.settings)

    def _sanitize_error(self, message: str | None) -> str | None:
        """Remove local filesystem paths and any configured credentials from stored errors."""
        if not message:
            return None
        cleaned = str(message)
        for prefix in (
            str(self.settings.data_dir.resolve()),
            str(self.settings.data_dir),
            str(PROJECT_ROOT.resolve()),
            str(PROJECT_ROOT),
        ):
            if prefix:
                cleaned = cleaned.replace(prefix, "<data>")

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

    def _load_project_index_candidates(self, project_id: int) -> list[_PaperIndexCandidate]:
        """Snapshot selected project papers and their document/vector states in a short session."""
        session_factory = self._session_factory_provider()
        with session_factory() as db:
            ProjectRepository(db).get_by_id(project_id)
            links = PaperRepository(db).list_project_papers(project_id, selected_only=True)
            doc_repo = DocumentRepository(db)
            vec_repo = VectorIndexRepository(db)

            candidates: list[_PaperIndexCandidate] = []
            for link in links:
                doc = doc_repo.get_by_paper_id(link.paper_id)
                vec = vec_repo.get_by_paper_id(link.paper_id)
                candidates.append(
                    _PaperIndexCandidate(
                        paper_id=link.paper_id,
                        chunking_status=doc.chunking_status if doc is not None else None,
                        chunks_file_path=doc.chunks_file_path if doc is not None else None,
                        doc_chunk_count=doc.chunk_count if doc is not None else 0,
                        existing_embedding_status=vec.embedding_status if vec is not None else None,
                        existing_indexed_chunk_count=vec.indexed_chunk_count if vec is not None else 0,
                        existing_embedding_model=vec.embedding_model if vec is not None else None,
                    )
                )
            return candidates

    def _get_vector_index_snapshot(self, paper_id: int) -> PaperVectorIndexResponse | None:
        """Read current PaperVectorIndex row in a short-lived SQLite session."""
        session_factory = self._session_factory_provider()
        with session_factory() as db:
            record = VectorIndexRepository(db).get_by_paper_id(paper_id)
            if record is None:
                return None
            return PaperVectorIndexResponse.model_validate(record)

    def _record_index_status(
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
    ) -> PaperVectorIndexResponse:
        """Update PaperVectorIndex in a short-lived SQLite transaction."""
        sanitized_error = self._sanitize_error(error_message) if error_message else None
        session_factory = self._session_factory_provider()
        with session_factory() as db:
            record = VectorIndexRepository(db).update_status(
                paper_id,
                embedding_status=embedding_status,
                indexed_chunk_count=indexed_chunk_count,
                embedding_model=embedding_model,
                error_message=sanitized_error,
                clear_error=clear_error,
                mark_indexed=mark_indexed,
                clear_indexed_at=clear_indexed_at,
            )
            return PaperVectorIndexResponse.model_validate(record)

    def _mark_skipped_no_chunks(self, paper_id: int) -> PaperVectorIndexResponse:
        """Persist skipped_no_chunks status when a selected paper has no valid chunks."""
        return self._record_index_status(
            paper_id,
            embedding_status="skipped_no_chunks",
            indexed_chunk_count=0,
            embedding_model=self.embedding_service.model_name,
            clear_error=True,
            clear_indexed_at=True,
        )

    async def _index_single_candidate(
        self,
        project_id: int,
        candidate: _PaperIndexCandidate,
        *,
        force_reindex: bool,
    ) -> PaperIndexItemResult:
        """Embed and store vectors for one selected paper with failure isolation."""
        paper_id = candidate.paper_id
        try:
            if (
                candidate.chunking_status != "chunked"
                or not candidate.chunks_file_path
                or candidate.doc_chunk_count <= 0
            ):
                vec_resp = await run_in_threadpool(self._mark_skipped_no_chunks, paper_id)
                return PaperIndexItemResult(
                    project_id=project_id,
                    paper_id=paper_id,
                    status="skipped_no_chunks",
                    vector_index=vec_resp,
                )

            chunks_path: Path = self.settings.resolve_data_path(candidate.chunks_file_path)
            if not chunks_path.is_file():
                vec_resp = await run_in_threadpool(self._mark_skipped_no_chunks, paper_id)
                return PaperIndexItemResult(
                    project_id=project_id,
                    paper_id=paper_id,
                    status="skipped_no_chunks",
                    vector_index=vec_resp,
                )

            chunks: list[ChunkRecord] = await run_in_threadpool(
                SentenceChunker.read_chunks_jsonl,
                chunks_path,
            )
            if not chunks:
                vec_resp = await run_in_threadpool(self._mark_skipped_no_chunks, paper_id)
                return PaperIndexItemResult(
                    project_id=project_id,
                    paper_id=paper_id,
                    status="skipped_no_chunks",
                    vector_index=vec_resp,
                )

            # Reuse existing index without re-embedding when status, model, and Chroma IDs match.
            if (
                not force_reindex
                and candidate.existing_embedding_status == "indexed"
                and candidate.existing_embedding_model == self.embedding_service.model_name
                and candidate.existing_indexed_chunk_count == len(chunks)
            ):
                stored_ids = await run_in_threadpool(
                    self.vector_store.get_paper_chunk_ids,
                    paper_id,
                )
                if set(stored_ids) == {chunk.chunk_id for chunk in chunks}:
                    existing_row = await run_in_threadpool(
                        self._get_vector_index_snapshot,
                        paper_id,
                    )
                    if existing_row is not None:
                        return PaperIndexItemResult(
                            project_id=project_id,
                            paper_id=paper_id,
                            status="indexed",
                            reused_existing_index=True,
                            upserted_count=0,
                            deleted_obsolete_count=0,
                            vector_index=existing_row,
                        )

            texts = [chunk.text for chunk in chunks]
            embeddings = await self.embedding_service.aembed_texts(texts)
            replace_result = await self.vector_store.areplace_paper_chunks(
                paper_id,
                chunks,
                embeddings,
            )

            vec_resp = await run_in_threadpool(
                self._record_index_status,
                paper_id,
                embedding_status="indexed",
                indexed_chunk_count=replace_result.upserted_count,
                embedding_model=self.embedding_service.model_name,
                clear_error=True,
                mark_indexed=True,
            )
            return PaperIndexItemResult(
                project_id=project_id,
                paper_id=paper_id,
                status="indexed",
                reused_existing_index=False,
                upserted_count=replace_result.upserted_count,
                deleted_obsolete_count=replace_result.deleted_obsolete_count,
                vector_index=vec_resp,
            )

        except Exception as exc:
            logger.warning(
                "Vector indexing failed for paper_id=%d (project_id=%d): %s",
                paper_id,
                project_id,
                type(exc).__name__,
            )
            failed_resp = await run_in_threadpool(
                self._record_index_status,
                paper_id,
                embedding_status="failed",
                embedding_model=self.embedding_service.model_name,
                error_message=f"{type(exc).__name__}: {exc}",
            )
            return PaperIndexItemResult(
                project_id=project_id,
                paper_id=paper_id,
                status="failed",
                vector_index=failed_resp,
            )

    async def index_project_papers(
        self,
        project_id: int,
        *,
        force_reindex: bool = False,
    ) -> ProjectIndexResponse:
        """Index all selected papers for a project with per-paper failure isolation."""
        candidates = await run_in_threadpool(
            self._load_project_index_candidates,
            project_id,
        )

        results: list[PaperIndexItemResult] = []
        indexed_count = 0
        skipped_count = 0
        failed_count = 0

        for candidate in candidates:
            outcome = await self._index_single_candidate(
                project_id,
                candidate,
                force_reindex=force_reindex,
            )
            results.append(outcome)
            if outcome.status == "indexed":
                indexed_count += 1
            elif outcome.status == "skipped_no_chunks":
                skipped_count += 1
            else:
                failed_count += 1

        return ProjectIndexResponse(
            project_id=project_id,
            embedding_model=self.embedding_service.model_name,
            total_selected=len(candidates),
            indexed_count=indexed_count,
            skipped_no_chunks_count=skipped_count,
            failed_count=failed_count,
            results=results,
        )

    def _build_project_index_status(self, project_id: int) -> ProjectIndexStatusResponse:
        """Load project paper selection, chunking, and vector index status snapshot."""
        session_factory = self._session_factory_provider()
        with session_factory() as db:
            ProjectRepository(db).get_by_id(project_id)
            links = PaperRepository(db).list_project_papers(project_id, selected_only=False)
            doc_repo = DocumentRepository(db)
            vec_repo = VectorIndexRepository(db)

            items: list[ProjectPaperIndexStatusItem] = []
            selected_count = 0
            indexed_count = 0
            pending_count = 0
            skipped_count = 0
            failed_count = 0

            for link in links:
                if link.is_selected:
                    selected_count += 1
                doc = doc_repo.get_by_paper_id(link.paper_id)
                vec = vec_repo.get_by_paper_id(link.paper_id)
                emb_status = vec.embedding_status if vec is not None else "pending"

                if emb_status == "indexed":
                    indexed_count += 1
                elif emb_status == "skipped_no_chunks":
                    skipped_count += 1
                elif emb_status == "failed":
                    failed_count += 1
                else:
                    pending_count += 1

                items.append(
                    ProjectPaperIndexStatusItem(
                        paper_id=link.paper_id,
                        title=link.paper.title,
                        is_selected=link.is_selected,
                        chunking_status=doc.chunking_status if doc is not None else None,
                        chunk_count=doc.chunk_count if doc is not None else 0,
                        embedding_status=emb_status,
                        indexed_chunk_count=vec.indexed_chunk_count if vec is not None else 0,
                        embedding_model=vec.embedding_model if vec is not None else None,
                        indexed_at=vec.indexed_at if vec is not None else None,
                        error_message=vec.error_message if vec is not None else None,
                    )
                )

            return ProjectIndexStatusResponse(
                project_id=project_id,
                total_papers=len(links),
                selected_papers=selected_count,
                indexed_papers=indexed_count,
                pending_papers=pending_count,
                skipped_no_chunks_papers=skipped_count,
                failed_papers=failed_count,
                papers=items,
            )

    async def get_project_index_status(self, project_id: int) -> ProjectIndexStatusResponse:
        """Return project-wide vector indexing status summary off the event loop."""
        return await run_in_threadpool(self._build_project_index_status, project_id)

    def _build_paper_index_status(
        self,
        project_id: int,
        paper_id: int,
    ) -> PaperIndexStatusResponse:
        """Verify project-paper association and return individual PaperVectorIndex status."""
        session_factory = self._session_factory_provider()
        with session_factory() as db:
            ProjectRepository(db).get_by_id(project_id)
            paper_repo = PaperRepository(db)
            paper_repo.get_by_id(paper_id)
            link = paper_repo.get_project_paper(project_id, paper_id)
            doc = DocumentRepository(db).get_by_paper_id(paper_id)
            vec = VectorIndexRepository(db).get_by_paper_id(paper_id)

            return PaperIndexStatusResponse(
                project_id=project_id,
                paper_id=paper_id,
                is_selected=link.is_selected,
                chunking_status=doc.chunking_status if doc is not None else None,
                chunk_count=doc.chunk_count if doc is not None else 0,
                embedding_status=vec.embedding_status if vec is not None else "pending",
                vector_index=(
                    PaperVectorIndexResponse.model_validate(vec)
                    if vec is not None
                    else None
                ),
            )

    async def get_paper_index_status(
        self,
        project_id: int,
        paper_id: int,
    ) -> PaperIndexStatusResponse:
        """Return vector indexing status for one project-associated paper."""
        return await run_in_threadpool(
            self._build_paper_index_status,
            project_id,
            paper_id,
        )

    def _get_searchable_paper_ids(
        self,
        project_id: int,
        requested_paper_ids: list[int] | None,
    ) -> list[int]:
        """Resolve currently selected paper IDs for project_id in a short SQLite session."""
        session_factory = self._session_factory_provider()
        with session_factory() as db:
            ProjectRepository(db).get_by_id(project_id)
            selected_links = PaperRepository(db).list_project_papers(
                project_id, selected_only=True
            )
            selected_ids = [link.paper_id for link in selected_links]

        if requested_paper_ids is None:
            return selected_ids

        # Intersect caller filter with selected project papers to guarantee isolation.
        selected_set = set(selected_ids)
        return [
            pid for pid in dict.fromkeys(requested_paper_ids) if pid in selected_set
        ]

    @staticmethod
    def _hit_to_response(hit: VectorSearchHit) -> SemanticSearchHitResponse:
        """Convert a ChromaDB VectorSearchHit into a SemanticSearchHitResponse schema."""
        meta = hit.metadata
        return SemanticSearchHitResponse(
            chunk_id=hit.chunk_id,
            paper_id=int(meta["paper_id"]),
            chunk_index=int(meta.get("chunk_index", 0)),
            text=hit.text,
            similarity_score=hit.similarity_score,
            distance=hit.distance,
            page_start=(
                int(meta["page_start"]) if meta.get("page_start") is not None else None
            ),
            page_end=(
                int(meta["page_end"]) if meta.get("page_end") is not None else None
            ),
            title=str(meta["title"]) if meta.get("title") is not None else None,
            doi=str(meta["doi"]) if meta.get("doi") is not None else None,
            publication_year=(
                int(meta["publication_year"])
                if meta.get("publication_year") is not None
                else None
            ),
            source=str(meta["source"]) if meta.get("source") is not None else None,
            metadata=meta,
        )

    async def semantic_search(
        self,
        project_id: int,
        request: SemanticSearchRequest,
    ) -> SemanticSearchResponse:
        """Embed a natural-language query and search only selected project papers in ChromaDB."""
        effective_top_k = (
            request.top_k
            if request.top_k is not None
            else self.settings.retrieval_default_top_k
        )
        allowed_paper_ids = await run_in_threadpool(
            self._get_searchable_paper_ids,
            project_id,
            request.paper_ids,
        )
        if not allowed_paper_ids:
            return SemanticSearchResponse(
                project_id=project_id,
                query=request.query,
                top_k=effective_top_k,
                searched_paper_count=0,
                total_hits=0,
                hits=[],
            )

        query_embedding = await self.embedding_service.aembed_query(request.query)
        where = (
            {"publication_year": int(request.publication_year)}
            if request.publication_year is not None
            else None
        )
        hits = await self.vector_store.aquery_by_embedding(
            query_embedding,
            top_k=effective_top_k,
            paper_ids=allowed_paper_ids,
            where=where,
        )
        mapped_hits = [self._hit_to_response(hit) for hit in hits]
        return SemanticSearchResponse(
            project_id=project_id,
            query=request.query,
            top_k=effective_top_k,
            searched_paper_count=len(allowed_paper_ids),
            total_hits=len(mapped_hits),
            hits=mapped_hits,
        )
