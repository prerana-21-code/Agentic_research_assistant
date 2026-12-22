"""Hybrid Search orchestration combining project-scoped BM25 and Semantic Search via RRF."""

import asyncio
import re
from typing import Any
from urllib.parse import quote, quote_plus

from app.core.config import PROJECT_ROOT, Settings, get_settings
from app.core.exceptions import HybridSearchError, NotFoundError, RRFFusionError
from app.core.logging import get_logger
from app.retrieval.bm25_project_service import ProjectBM25Service
from app.retrieval.rrf import RRFFuser, RRFMergedHit
from app.retrieval.service import VectorIndexingService
from app.schemas.retrieval import (
    HybridSearchHitResponse,
    HybridSearchRequest,
    HybridSearchResponse,
    KeywordSearchRequest,
    KeywordSearchResponse,
    SemanticSearchRequest,
    SemanticSearchResponse,
)

logger = get_logger(__name__)

_ABS_WIN_PATH_RE = re.compile(r"[A-Za-z]:\\[^\s'\"]+")
_ABS_UNIX_PATH_RE = re.compile(r"/(?:home|Users|var|tmp|etc|opt|srv)/[^\s'\"]+")


def _validate_positive_int(value: Any, name: str) -> int:
    """Validate positive non-boolean integer parameters for direct Python callers."""
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise HybridSearchError(
            f"{name} must be a positive integer.",
            status_code=422,
        )
    return int(value)


class HybridSearchService:
    """Orchestrates concurrent BM25 + Semantic candidate retrieval and RRF fusion.

    Explicit Fail-Closed Failure Policy:
    Both retrievers must succeed without raising errors; empty result lists from one or
    both systems are valid and fuse cleanly, whereas an exception in either retriever
    aborts hybrid search with an explicit error rather than silently degrading results.
    """

    def __init__(
        self,
        settings: Settings | None = None,
        *,
        bm25_service: ProjectBM25Service | None = None,
        semantic_service: VectorIndexingService | None = None,
        fuser: RRFFuser | None = None,
    ) -> None:
        self.settings = settings or get_settings()
        self.bm25_service = bm25_service or ProjectBM25Service(settings=self.settings)
        self.semantic_service = semantic_service or VectorIndexingService(
            settings=self.settings
        )
        self.fuser = fuser or RRFFuser(k=self.settings.hybrid_default_rrf_k)

    def _sanitize_error(self, message: str | None) -> str:
        """Strip local filesystem paths and any configured credentials from errors."""
        if not message:
            return "Unexpected error"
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

    @staticmethod
    def _hit_to_response(hit: RRFMergedHit) -> HybridSearchHitResponse:
        """Convert fused RRFMergedHit dataclass into HybridSearchHitResponse schema."""
        return HybridSearchHitResponse(
            chunk_id=hit.chunk_id,
            paper_id=hit.paper_id,
            chunk_index=hit.chunk_index,
            text=hit.text,
            page_start=hit.page_start,
            page_end=hit.page_end,
            title=hit.title,
            doi=hit.doi,
            publication_year=hit.publication_year,
            source=hit.source,
            bm25_rank=hit.bm25_rank,
            bm25_score=hit.bm25_score,
            semantic_rank=hit.semantic_rank,
            semantic_score=hit.semantic_score,
            rrf_score=hit.rrf_score,
            rank=hit.rank,
            matched_terms=list(hit.matched_terms),
            metadata=dict(hit.metadata),
        )

    async def hybrid_search(
        self,
        project_id: int,
        request: HybridSearchRequest,
    ) -> HybridSearchResponse:
        """Run BM25 and Semantic retrieval concurrently for a project and fuse via RRF."""
        if not isinstance(request.query, str) or not request.query.strip():
            raise HybridSearchError("Search query must not be blank.", status_code=422)
        clean_query = request.query.strip()

        candidate_top_k = _validate_positive_int(
            request.candidate_top_k
            if request.candidate_top_k is not None
            else self.settings.hybrid_default_candidate_top_k,
            "candidate_top_k",
        )
        top_k = _validate_positive_int(
            request.top_k
            if request.top_k is not None
            else self.settings.retrieval_default_top_k,
            "top_k",
        )
        rrf_k = _validate_positive_int(
            request.rrf_k
            if request.rrf_k is not None
            else self.settings.hybrid_default_rrf_k,
            "rrf_k",
        )

        kw_request = KeywordSearchRequest(
            query=clean_query,
            top_k=candidate_top_k,
            paper_ids=request.paper_ids,
        )
        sem_request = SemanticSearchRequest(
            query=clean_query,
            top_k=candidate_top_k,
            paper_ids=request.paper_ids,
        )

        # Execute both project-scoped retrievers concurrently without sharing SQLite sessions.
        bm25_outcome, sem_outcome = await asyncio.gather(
            self.bm25_service.keyword_search(project_id, kw_request),
            self.semantic_service.semantic_search(project_id, sem_request),
            return_exceptions=True,
        )

        for outcome in (bm25_outcome, sem_outcome):
            if isinstance(outcome, NotFoundError):
                raise outcome

        bm25_failed = isinstance(bm25_outcome, BaseException)
        sem_failed = isinstance(sem_outcome, BaseException)

        if bm25_failed and sem_failed:
            logger.warning(
                "Hybrid search aborted for project_id=%d: both BM25 (%s) and semantic (%s) failed",
                project_id,
                type(bm25_outcome).__name__,
                type(sem_outcome).__name__,
            )
            raise HybridSearchError(
                f"Hybrid search failed: BM25 error ({self._sanitize_error(str(bm25_outcome))}) "
                f"and semantic error ({self._sanitize_error(str(sem_outcome))}).",
                status_code=500,
            )

        if bm25_failed:
            logger.warning(
                "Hybrid search aborted for project_id=%d: BM25 failed (%s)",
                project_id,
                type(bm25_outcome).__name__,
            )
            raise HybridSearchError(
                f"Hybrid search aborted under fail-closed policy: BM25 keyword search failed "
                f"({self._sanitize_error(str(bm25_outcome))}).",
                status_code=500,
            )

        if sem_failed:
            logger.warning(
                "Hybrid search aborted for project_id=%d: semantic search failed (%s)",
                project_id,
                type(sem_outcome).__name__,
            )
            raise HybridSearchError(
                f"Hybrid search aborted under fail-closed policy: semantic search failed "
                f"({self._sanitize_error(str(sem_outcome))}).",
                status_code=500,
            )

        assert isinstance(bm25_outcome, KeywordSearchResponse)
        assert isinstance(sem_outcome, SemanticSearchResponse)

        try:
            merged = self.fuser.fuse(
                bm25_outcome.results,
                sem_outcome.hits,
                k=rrf_k,
                top_k=top_k,
            )
        except RRFFusionError as exc:
            logger.warning(
                "Hybrid search RRF metadata conflict for project_id=%d: %s",
                project_id,
                type(exc).__name__,
            )
            raise HybridSearchError(
                f"Hybrid search failed during RRF fusion: {self._sanitize_error(exc.message)}",
                status_code=409,
            ) from exc

        results = [self._hit_to_response(hit) for hit in merged]
        return HybridSearchResponse(
            project_id=project_id,
            query=clean_query,
            candidate_top_k=candidate_top_k,
            top_k=top_k,
            rrf_k=rrf_k,
            bm25_candidate_count=bm25_outcome.total_results,
            semantic_candidate_count=sem_outcome.total_hits,
            searched_paper_count=max(
                bm25_outcome.searched_paper_count,
                sem_outcome.searched_paper_count,
            ),
            total_results=len(results),
            results=results,
        )
