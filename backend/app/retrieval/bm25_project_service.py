"""Project-scoped BM25 index lifecycle, bounded fingerprinted cache, and keyword search service."""

from collections import OrderedDict
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
import threading
from typing import Any

from sqlalchemy.orm import Session, sessionmaker
from starlette.concurrency import run_in_threadpool

from app.core.config import Settings, get_settings
from app.core.logging import get_logger
from app.database.repositories import DocumentRepository, PaperRepository, ProjectRepository
from app.database.session import get_session_factory
from app.ingestion.chunker import ChunkRecord, SentenceChunker
from app.retrieval.bm25_index import BM25Index, BM25IndexBuilder
from app.retrieval.bm25_search import BM25SearchHit, BM25SearchService
from app.schemas.retrieval import (
    KeywordSearchHitResponse,
    KeywordSearchRequest,
    KeywordSearchResponse,
)

logger = get_logger(__name__)


@dataclass(frozen=True)
class _SelectedPaperChunkRef:
    """Short-lived SQLite snapshot for one selected paper eligible for BM25 indexing."""

    paper_id: int
    chunks_file_path: str
    chunk_count: int
    doc_updated_iso: str
    doc_processed_iso: str


@dataclass(frozen=True)
class _CachedProjectBM25Index:
    """Thread-safe cache entry holding zero DB sessions or open file handles."""

    fingerprint: tuple[Any, ...]
    index: BM25Index
    valid_paper_ids: tuple[int, ...]


class ProjectBM25Service:
    """Builds and searches isolated per-project BM25 indexes backed by JSONL chunks."""

    def __init__(
        self,
        settings: Settings | None = None,
        *,
        session_factory_provider: Callable[[], sessionmaker[Session]] = get_session_factory,
        index_builder: BM25IndexBuilder | None = None,
        search_service: BM25SearchService | None = None,
        max_cache_entries: int | None = None,
    ) -> None:
        self.settings = settings or get_settings()
        self._session_factory_provider = session_factory_provider
        self.index_builder = index_builder or BM25IndexBuilder()
        self.search_service = search_service or BM25SearchService(
            settings=self.settings,
            tokenizer=self.index_builder.tokenizer,
        )
        self._max_cache_entries = (
            max_cache_entries
            if max_cache_entries is not None
            else self.settings.bm25_index_cache_max_projects
        )
        self._cache: OrderedDict[int, _CachedProjectBM25Index] = OrderedDict()
        self._cache_lock = threading.Lock()
        self._project_build_locks: dict[int, threading.Lock] = {}

    @property
    def cache_size(self) -> int:
        """Return number of project BM25 indexes currently held in cache."""
        with self._cache_lock:
            return len(self._cache)

    def _get_project_build_lock(self, project_id: int) -> threading.Lock:
        """Return a dedicated per-project lock so concurrent builds serialize safely."""
        with self._cache_lock:
            lock = self._project_build_locks.get(project_id)
            if lock is None:
                lock = threading.Lock()
                self._project_build_locks[project_id] = lock
            return lock

    def invalidate_project(self, project_id: int) -> bool:
        """Explicitly evict a project's cached BM25 index if present."""
        with self._cache_lock:
            existed = project_id in self._cache
            self._cache.pop(project_id, None)
            return existed

    def clear_cache(self) -> None:
        """Drop all cached BM25 indexes cleanly (e.g. during application shutdown)."""
        with self._cache_lock:
            self._cache.clear()
            self._project_build_locks.clear()

    def _load_selected_paper_snapshots(
        self,
        project_id: int,
    ) -> list[_SelectedPaperChunkRef]:
        """Validate project and snapshot selected, chunked paper paths in a short SQLite session."""
        session_factory = self._session_factory_provider()
        with session_factory() as db:
            ProjectRepository(db).get_by_id(project_id)
            links = PaperRepository(db).list_project_papers(
                project_id,
                selected_only=True,
            )
            doc_repo = DocumentRepository(db)

            snapshots: list[_SelectedPaperChunkRef] = []
            for link in sorted(links, key=lambda item: item.paper_id):
                doc = doc_repo.get_by_paper_id(link.paper_id)
                if (
                    doc is None
                    or doc.chunking_status != "chunked"
                    or not doc.chunks_file_path
                    or doc.chunk_count <= 0
                ):
                    continue

                snapshots.append(
                    _SelectedPaperChunkRef(
                        paper_id=link.paper_id,
                        chunks_file_path=doc.chunks_file_path,
                        chunk_count=doc.chunk_count,
                        doc_updated_iso=doc.updated_at.isoformat() if doc.updated_at else "",
                        doc_processed_iso=(
                            doc.processed_at.isoformat() if doc.processed_at else ""
                        ),
                    )
                )
            return snapshots

    def _inspect_chunk_files_and_fingerprint(
        self,
        snapshots: list[_SelectedPaperChunkRef],
    ) -> tuple[list[tuple[_SelectedPaperChunkRef, Path]], tuple[Any, ...]]:
        """Safely resolve stored chunk paths and build an index staleness fingerprint."""
        resolved_entries: list[tuple[_SelectedPaperChunkRef, Path]] = []
        fingerprint_parts: list[Any] = [
            (
                self.index_builder.k1,
                self.index_builder.b,
                self.index_builder.epsilon,
                self.index_builder.floor_non_positive_idf,
            )
        ]

        for ref in snapshots:
            try:
                resolved_path = self.settings.resolve_data_path(ref.chunks_file_path)
            except ValueError:
                logger.warning(
                    "Skipping chunk path outside configured data directory for paper_id=%d",
                    ref.paper_id,
                )
                fingerprint_parts.append((ref.paper_id, ref.chunks_file_path, "unsafe_path"))
                continue

            if not resolved_path.is_file():
                logger.warning(
                    "Missing JSONL chunk file for paper_id=%d; skipping in BM25 index",
                    ref.paper_id,
                )
                fingerprint_parts.append(
                    (
                        ref.paper_id,
                        ref.chunks_file_path,
                        ref.chunk_count,
                        ref.doc_updated_iso,
                        ref.doc_processed_iso,
                        "missing",
                    )
                )
                continue

            try:
                stat = resolved_path.stat()
                file_sig = (stat.st_mtime_ns, stat.st_size)
            except OSError:
                fingerprint_parts.append((ref.paper_id, ref.chunks_file_path, "stat_error"))
                continue

            resolved_entries.append((ref, resolved_path))
            fingerprint_parts.append(
                (
                    ref.paper_id,
                    ref.chunks_file_path,
                    ref.chunk_count,
                    ref.doc_updated_iso,
                    ref.doc_processed_iso,
                    file_sig,
                )
            )

        return resolved_entries, tuple(fingerprint_parts)

    def _read_project_chunks(
        self,
        resolved_entries: list[tuple[_SelectedPaperChunkRef, Path]],
    ) -> tuple[list[ChunkRecord], tuple[int, ...]]:
        """Load validated ChunkRecords from disk, isolating per-paper corrupt JSONL files."""
        all_chunks: list[ChunkRecord] = []
        valid_paper_ids: list[int] = []

        for ref, chunks_path in resolved_entries:
            try:
                records = SentenceChunker.read_chunks_jsonl(chunks_path)
            except Exception as exc:
                logger.warning(
                    "Skipping invalid JSONL chunk file for paper_id=%d (%s)",
                    ref.paper_id,
                    type(exc).__name__,
                )
                continue

            if not records:
                continue

            all_chunks.extend(records)
            valid_paper_ids.append(ref.paper_id)

        return all_chunks, tuple(valid_paper_ids)

    def _get_or_build_project_index(
        self,
        project_id: int,
        snapshots: list[_SelectedPaperChunkRef],
    ) -> tuple[BM25Index, tuple[int, ...]]:
        """Return a fresh or verified cached BM25Index for `project_id`."""
        resolved_entries, fingerprint = self._inspect_chunk_files_and_fingerprint(snapshots)

        if self._max_cache_entries > 0:
            with self._cache_lock:
                cached = self._cache.get(project_id)
                if cached is not None and cached.fingerprint == fingerprint:
                    self._cache.move_to_end(project_id)
                    return cached.index, cached.valid_paper_ids

        build_lock = self._get_project_build_lock(project_id)
        with build_lock:
            if self._max_cache_entries > 0:
                with self._cache_lock:
                    cached = self._cache.get(project_id)
                    if cached is not None and cached.fingerprint == fingerprint:
                        self._cache.move_to_end(project_id)
                        return cached.index, cached.valid_paper_ids

            chunks, valid_paper_ids = self._read_project_chunks(resolved_entries)
            built_index = self.index_builder.build(chunks)

            if self._max_cache_entries > 0:
                with self._cache_lock:
                    self._cache[project_id] = _CachedProjectBM25Index(
                        fingerprint=fingerprint,
                        index=built_index,
                        valid_paper_ids=valid_paper_ids,
                    )
                    self._cache.move_to_end(project_id)
                    while len(self._cache) > self._max_cache_entries:
                        self._cache.popitem(last=False)

            return built_index, valid_paper_ids

    @staticmethod
    def _hit_to_response(hit: BM25SearchHit) -> KeywordSearchHitResponse:
        """Map internal BM25SearchHit dataclass into Pydantic response schema."""
        return KeywordSearchHitResponse(
            chunk_id=hit.chunk_id,
            paper_id=hit.paper_id,
            chunk_index=hit.chunk_index,
            text=hit.text,
            score=hit.score,
            rank=hit.rank,
            page_start=hit.page_start,
            page_end=hit.page_end,
            title=hit.title,
            doi=hit.doi,
            publication_year=hit.publication_year,
            source=hit.source,
            matched_terms=list(hit.matched_terms),
            metadata=dict(hit.metadata),
        )

    async def keyword_search(
        self,
        project_id: int,
        request: KeywordSearchRequest,
    ) -> KeywordSearchResponse:
        """Execute project-scoped BM25 keyword search off the FastAPI event loop."""
        effective_top_k = (
            request.top_k
            if request.top_k is not None
            else self.settings.retrieval_default_top_k
        )

        snapshots = await run_in_threadpool(
            self._load_selected_paper_snapshots,
            project_id,
        )
        if not snapshots:
            if self._max_cache_entries > 0:
                self.invalidate_project(project_id)
            return KeywordSearchResponse(
                project_id=project_id,
                query=request.query,
                top_k=effective_top_k,
                searched_paper_count=0,
                total_results=0,
                results=[],
            )

        index, valid_paper_ids = await run_in_threadpool(
            self._get_or_build_project_index,
            project_id,
            snapshots,
        )

        filtered_paper_ids: list[int] | None = None
        if request.paper_ids is not None:
            valid_set = set(valid_paper_ids)
            filtered_paper_ids = [
                pid for pid in dict.fromkeys(request.paper_ids) if pid in valid_set
            ]
            searched_count = len(filtered_paper_ids)
            if not filtered_paper_ids:
                return KeywordSearchResponse(
                    project_id=project_id,
                    query=request.query,
                    top_k=effective_top_k,
                    searched_paper_count=0,
                    total_results=0,
                    results=[],
                )
        else:
            searched_count = len(valid_paper_ids)

        if index.is_empty:
            return KeywordSearchResponse(
                project_id=project_id,
                query=request.query,
                top_k=effective_top_k,
                searched_paper_count=searched_count,
                total_results=0,
                results=[],
            )

        hits = await run_in_threadpool(
            self.search_service.search,
            request.query,
            index,
            top_k=effective_top_k,
            paper_ids=filtered_paper_ids,
        )
        mapped = [self._hit_to_response(hit) for hit in hits]
        return KeywordSearchResponse(
            project_id=project_id,
            query=request.query,
            top_k=effective_top_k,
            searched_paper_count=searched_count,
            total_results=len(mapped),
            results=mapped,
        )
