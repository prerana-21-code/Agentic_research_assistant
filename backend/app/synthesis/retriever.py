"""Balanced project-scoped hybrid evidence retriever for V1.0 research synthesis."""

from __future__ import annotations

import asyncio
from collections.abc import Callable
from dataclasses import dataclass
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field
from sqlalchemy.orm import Session, sessionmaker
from starlette.concurrency import run_in_threadpool

from app.core.config import Settings, get_settings
from app.core.exceptions import (
    NotFoundError,
    SynthesisConfigurationError,
)
from app.core.logging import get_logger
from app.core.sanitization import sanitize_workflow_error
from app.database.repositories import DocumentRepository, PaperRepository, ProjectRepository
from app.database.session import get_session_factory
from app.retrieval.hybrid_search import HybridSearchService
from app.schemas.retrieval import HybridSearchHitResponse, HybridSearchRequest
from app.synthesis.schemas import (
    EvidenceCoverage,
    EvidenceKind,
    SynthesisRetrievalStats,
    TrustedPaperMetadata,
    validate_synthesis_source_id,
)

logger = get_logger(__name__)


@dataclass(frozen=True)
class _SelectedPaperSnapshot:
    """Detached preflight snapshot of a selected project paper loaded from short-lived SQLite session."""

    metadata: TrustedPaperMetadata
    abstract: str | None
    has_valid_chunks: bool
    chunks_file_path: str | None
    chunk_count: int


@dataclass(frozen=True)
class _PreflightSnapshot:
    """Complete detached preflight state for one project retrieval pass."""

    snapshots: tuple[_SelectedPaperSnapshot, ...]
    warnings: tuple[str, ...]


class RetrievedSynthesisEvidence(BaseModel):
    """Trusted retrieved evidence unit preserving hybrid provenance and canonical metadata."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    source_id: str
    paper_id: int = Field(..., ge=1)
    chunk_id: str = Field(..., min_length=1, max_length=255)
    chunk_index: int = Field(..., ge=0)
    evidence_kind: EvidenceKind
    is_abstract_only: bool = False
    text: str = Field(..., min_length=1)
    page_start: int | None = Field(default=None, ge=1)
    page_end: int | None = Field(default=None, ge=1)
    bm25_rank: int | None = Field(default=None, ge=1)
    bm25_score: float | None = None
    semantic_rank: int | None = Field(default=None, ge=1)
    semantic_score: float | None = None
    rrf_score: float | None = None
    paper_metadata: TrustedPaperMetadata


class RetrievedEvidenceBundle(BaseModel):
    """Balanced, deduplicated multi-paper evidence bundle with trusted provenance registry."""

    model_config = ConfigDict(extra="forbid")

    project_id: int = Field(..., ge=1)
    research_goal: str = Field(..., min_length=3, max_length=2000)
    include_abstract_fallback: bool = False
    selected_paper_ids: list[int] = Field(default_factory=list)
    paper_metadata: dict[int, TrustedPaperMetadata] = Field(default_factory=dict)
    paper_coverage: dict[int, EvidenceCoverage] = Field(default_factory=dict)
    evidence_items: list[RetrievedSynthesisEvidence] = Field(default_factory=list)
    source_registry: dict[str, RetrievedSynthesisEvidence] = Field(default_factory=dict)
    stats: SynthesisRetrievalStats = Field(default_factory=SynthesisRetrievalStats)
    warnings: list[str] = Field(default_factory=list)

    @property
    def has_evidence(self) -> bool:
        """Return True when at least one chunk or eligible abstract source was collected."""
        return len(self.evidence_items) > 0


def _hit_sort_key(hit: HybridSearchHitResponse) -> tuple[float, int, int, str]:
    """Order per-paper hits by highest RRF score, lowest rank, chunk_index, chunk_id."""
    return (-float(hit.rrf_score), int(hit.rank), int(hit.chunk_index), hit.chunk_id)


class ResearchEvidenceRetriever:
    """Retrieves balanced per-paper evidence via existing HybridSearchService + abstract fallback."""

    def __init__(
        self,
        settings: Settings | None = None,
        *,
        hybrid_search_service: HybridSearchService | None = None,
        session_factory_provider: Callable[[], sessionmaker[Session]] = get_session_factory,
        max_concurrent_retrievals: int | None = None,
    ) -> None:
        self.settings = settings or get_settings()
        self.hybrid_search_service = hybrid_search_service or HybridSearchService(
            settings=self.settings
        )
        self._session_factory_provider = session_factory_provider
        resolved_conc = (
            max_concurrent_retrievals
            if max_concurrent_retrievals is not None
            else self.settings.workflow_max_concurrent_llm_calls
        )
        if resolved_conc < 1:
            raise SynthesisConfigurationError(
                f"max_concurrent_retrievals must be >= 1 (got {resolved_conc})."
            )
        self.max_concurrent_retrievals = resolved_conc

    def _load_preflight_sync(
        self,
        project_id: int,
        *,
        requested_paper_ids: list[int] | None,
        max_papers: int | None,
    ) -> _PreflightSnapshot:
        """Validate project/papers and snapshot selected metadata inside a short SQLite session."""
        if (
            max_papers is not None
            and max_papers > self.settings.research_synthesis_max_papers
        ):
            raise SynthesisConfigurationError(
                f"Requested max_papers ({max_papers}) exceeds configured "
                f"research_synthesis_max_papers ({self.settings.research_synthesis_max_papers})."
            )

        session_factory = self._session_factory_provider()
        with session_factory() as db:
            ProjectRepository(db).get_by_id(project_id)
            selected_links = PaperRepository(db).list_project_papers(
                project_id,
                selected_only=True,
            )

            warnings: list[str] = []
            ordered_links = sorted(selected_links, key=lambda link: link.paper_id)

            if requested_paper_ids is not None:
                requested_set = set(requested_paper_ids)
                present_ids = {link.paper_id for link in ordered_links}
                ignored_ids = sorted(requested_set - present_ids)
                if ignored_ids:
                    warnings.append(
                        f"Ignored paper_ids not currently selected in project {project_id}: {ignored_ids}."
                    )
                ordered_links = [
                    link for link in ordered_links if link.paper_id in requested_set
                ]

            if max_papers is None:
                if len(ordered_links) > self.settings.research_synthesis_max_papers:
                    raise SynthesisConfigurationError(
                        f"Selected paper count ({len(ordered_links)}) exceeds configured "
                        f"research_synthesis_max_papers ({self.settings.research_synthesis_max_papers})."
                    )
            elif len(ordered_links) > max_papers:
                warnings.append(
                    f"Capped selected papers from {len(ordered_links)} to max_papers={max_papers}."
                )
                ordered_links = ordered_links[:max_papers]

            doc_repo = DocumentRepository(db)
            snapshots: list[_SelectedPaperSnapshot] = []
            for link in ordered_links:
                paper = link.paper
                doc = doc_repo.get_by_paper_id(paper.id)
                has_valid_chunks = bool(
                    doc is not None
                    and doc.chunking_status == "chunked"
                    and doc.chunks_file_path
                    and doc.chunk_count > 0
                )
                metadata = TrustedPaperMetadata(
                    paper_id=paper.id,
                    title=paper.title,
                    authors=list(paper.authors or []),
                    doi=paper.doi,
                    publication_year=paper.publication_year,
                    venue=paper.venue,
                    url=paper.url,
                    source=paper.source,
                    is_open_access=bool(paper.is_open_access),
                )
                snapshots.append(
                    _SelectedPaperSnapshot(
                        metadata=metadata,
                        abstract=paper.abstract,
                        has_valid_chunks=has_valid_chunks,
                        chunks_file_path=doc.chunks_file_path if has_valid_chunks and doc else None,
                        chunk_count=doc.chunk_count if has_valid_chunks and doc else 0,
                    )
                )

            return _PreflightSnapshot(
                snapshots=tuple(snapshots),
                warnings=tuple(warnings),
            )

    async def _retrieve_paper_hits(
        self,
        *,
        project_id: int,
        paper_id: int,
        research_goal: str,
        candidate_top_k: int,
        per_paper_fetch_top_k: int,
        semaphore: asyncio.Semaphore,
    ) -> tuple[int, list[HybridSearchHitResponse], str | None]:
        """Execute HybridSearchService scoped to a single paper under bounded concurrency."""
        async with semaphore:
            request = HybridSearchRequest(
                query=research_goal,
                candidate_top_k=candidate_top_k,
                top_k=per_paper_fetch_top_k,
                rrf_k=self.settings.hybrid_default_rrf_k,
                paper_ids=[paper_id],
            )
            try:
                response = await self.hybrid_search_service.hybrid_search(project_id, request)
                # Defense-in-depth: strictly enforce single-paper filter even with custom fakes.
                scoped_hits = [
                    hit for hit in response.results if hit.paper_id == paper_id
                ]
                return paper_id, scoped_hits, None
            except NotFoundError:
                raise
            except Exception as exc:
                safe_err = sanitize_workflow_error(str(exc), self.settings)
                logger.warning(
                    "Synthesis hybrid retrieval failed for project_id=%d, paper_id=%d (%s)",
                    project_id,
                    paper_id,
                    type(exc).__name__,
                )
                return paper_id, [], f"Hybrid retrieval failed for paper_id={paper_id}: {safe_err}"

    async def retrieve(
        self,
        project_id: int,
        *,
        research_goal: str,
        paper_ids: list[int] | None = None,
        include_abstract_fallback: bool = False,
        max_papers: int | None = None,
        max_sources: int | None = None,
    ) -> RetrievedEvidenceBundle:
        """Collect balanced, deduplicated evidence strictly across selected project papers."""
        clean_goal = (research_goal or "").strip()
        if len(clean_goal) < 3:
            raise SynthesisConfigurationError(
                "research_goal must contain at least 3 non-whitespace characters."
            )

        resolved_max_sources = (
            max_sources
            if max_sources is not None
            else self.settings.research_synthesis_max_sources
        )
        if resolved_max_sources < 1:
            raise SynthesisConfigurationError("max_sources must be >= 1.")

        preflight = await run_in_threadpool(
            self._load_preflight_sync,
            project_id,
            requested_paper_ids=paper_ids,
            max_papers=max_papers,
        )

        warnings = list(preflight.warnings)
        snapshots = list(preflight.snapshots)
        selected_paper_ids = [snap.metadata.paper_id for snap in snapshots]
        paper_metadata = {snap.metadata.paper_id: snap.metadata for snap in snapshots}

        if not snapshots:
            warnings.append(
                f"Project {project_id} has no selected papers eligible for research synthesis."
            )
            return RetrievedEvidenceBundle(
                project_id=project_id,
                research_goal=clean_goal,
                include_abstract_fallback=include_abstract_fallback,
                selected_paper_ids=[],
                paper_metadata={},
                paper_coverage={},
                evidence_items=[],
                source_registry={},
                stats=SynthesisRetrievalStats(selected_paper_count=0),
                warnings=warnings,
            )

        candidate_top_k = self.settings.research_synthesis_per_paper_candidate_top_k
        # Fetch enough candidates per paper to fill balanced quotas plus room after deduplication.
        per_paper_fetch_top_k = min(
            50,
            max(candidate_top_k, resolved_max_sources),
        )
        semaphore = asyncio.Semaphore(self.max_concurrent_retrievals)

        chunked_snaps = [snap for snap in snapshots if snap.has_valid_chunks]
        retrieval_tasks = [
            self._retrieve_paper_hits(
                project_id=project_id,
                paper_id=snap.metadata.paper_id,
                research_goal=clean_goal,
                candidate_top_k=candidate_top_k,
                per_paper_fetch_top_k=per_paper_fetch_top_k,
                semaphore=semaphore,
            )
            for snap in chunked_snaps
        ]
        outcomes = await asyncio.gather(*retrieval_tasks) if retrieval_tasks else []

        raw_hits_by_paper: dict[int, list[HybridSearchHitResponse]] = {}
        dedup_removed = 0
        seen_chunk_ids_global: set[str] = set()

        for pid, hits, err_msg in outcomes:
            if err_msg:
                warnings.append(err_msg)
            ordered_hits = sorted(hits, key=_hit_sort_key)
            unique_paper_hits: list[HybridSearchHitResponse] = []
            for hit in ordered_hits:
                if hit.chunk_id in seen_chunk_ids_global:
                    dedup_removed += 1
                    continue
                seen_chunk_ids_global.add(hit.chunk_id)
                unique_paper_hits.append(hit)
            raw_hits_by_paper[pid] = unique_paper_hits

        # Classify per-paper candidate pools (chunk hits vs explicit abstract fallback vs none)
        CandidatePoolKind = Literal["chunk", "abstract"]
        per_paper_pool: dict[int, tuple[CandidatePoolKind, list[HybridSearchHitResponse] | str]] = {}
        paper_coverage: dict[int, EvidenceCoverage] = {}

        for snap in snapshots:
            pid = snap.metadata.paper_id
            hits_for_paper = raw_hits_by_paper.get(pid, [])
            if hits_for_paper:
                per_paper_pool[pid] = ("chunk", hits_for_paper)
                paper_coverage[pid] = "full_text"
                continue

            if snap.has_valid_chunks:
                warnings.append(
                    f"Hybrid retrieval returned 0 matching chunks for paper_id={pid} ('{snap.metadata.title}')."
                )

            abstract_text = (snap.abstract or "").strip()
            if include_abstract_fallback and abstract_text:
                per_paper_pool[pid] = ("abstract", abstract_text)
                paper_coverage[pid] = "abstract_only"
                warnings.append(
                    f"Paper {pid} ('{snap.metadata.title}') uses abstract-only evidence (full-text chunks unavailable)."
                )
            else:
                paper_coverage[pid] = "insufficient"
                if snap.has_valid_chunks:
                    warnings.append(
                        f"No retrieved full-text chunks or enabled abstract fallback for paper_id={pid}."
                    )
                elif abstract_text and not include_abstract_fallback:
                    warnings.append(
                        f"Paper {pid} has no chunked PDF and include_abstract_fallback is disabled; marked insufficient."
                    )
                else:
                    warnings.append(
                        f"Paper {pid} has neither chunked PDF text nor an abstract; marked insufficient."
                    )

        # Round-robin balanced selection across all papers with available evidence so no
        # single high-scoring paper can crowd out other selected papers.
        selected_raw_by_paper: dict[int, tuple[CandidatePoolKind, list[HybridSearchHitResponse] | str]] = {}
        eligible_pids = [snap.metadata.paper_id for snap in snapshots if snap.metadata.paper_id in per_paper_pool]
        cursors: dict[int, int] = {pid: 0 for pid in eligible_pids}
        total_picked = 0

        while total_picked < resolved_max_sources:
            progressed = False
            for pid in eligible_pids:
                if total_picked >= resolved_max_sources:
                    break
                kind, pool = per_paper_pool[pid]
                idx = cursors[pid]
                if kind == "abstract":
                    if idx == 0:
                        selected_raw_by_paper[pid] = ("abstract", pool)
                        cursors[pid] = 1
                        total_picked += 1
                        progressed = True
                else:
                    assert isinstance(pool, list)
                    if idx < len(pool):
                        existing = selected_raw_by_paper.get(pid)
                        picked_list = list(existing[1]) if existing is not None and isinstance(existing[1], list) else []
                        picked_list.append(pool[idx])
                        selected_raw_by_paper[pid] = ("chunk", picked_list)
                        cursors[pid] = idx + 1
                        total_picked += 1
                        progressed = True
            if not progressed:
                break

        # Assign deterministic PAPER-{paper_id}-S{seq} or PAPER-{paper_id}-ABS-1 IDs
        # in canonical document order per paper.
        evidence_items: list[RetrievedSynthesisEvidence] = []
        source_registry: dict[str, RetrievedSynthesisEvidence] = {}
        per_paper_counts: dict[int, int] = {pid: 0 for pid in selected_paper_ids}

        chunked_paper_count = 0
        abstract_fallback_paper_count = 0
        insufficient_paper_count = 0

        for snap in snapshots:
            pid = snap.metadata.paper_id
            picked = selected_raw_by_paper.get(pid)
            if picked is None:
                if paper_coverage[pid] != "insufficient":
                    paper_coverage[pid] = "insufficient"
                    warnings.append(
                        f"Paper {pid} could not fit within max_sources={resolved_max_sources} quota."
                    )
                insufficient_paper_count += 1
                continue

            kind, payload = picked
            if kind == "abstract":
                assert isinstance(payload, str)
                source_id = validate_synthesis_source_id(f"PAPER-{pid}-ABS-1")
                record = RetrievedSynthesisEvidence(
                    source_id=source_id,
                    paper_id=pid,
                    chunk_id=f"paper:{pid}:abstract",
                    chunk_index=0,
                    evidence_kind="abstract",
                    is_abstract_only=True,
                    text=payload,
                    page_start=None,
                    page_end=None,
                    paper_metadata=snap.metadata,
                )
                evidence_items.append(record)
                source_registry[source_id] = record
                per_paper_counts[pid] = 1
                abstract_fallback_paper_count += 1
            else:
                assert isinstance(payload, list)
                canonical_hits = sorted(payload, key=lambda h: (int(h.chunk_index), h.chunk_id))
                for seq, hit in enumerate(canonical_hits, start=1):
                    source_id = validate_synthesis_source_id(f"PAPER-{pid}-S{seq}")
                    record = RetrievedSynthesisEvidence(
                        source_id=source_id,
                        paper_id=pid,
                        chunk_id=hit.chunk_id,
                        chunk_index=hit.chunk_index,
                        evidence_kind="chunk",
                        is_abstract_only=False,
                        text=hit.text.strip(),
                        page_start=hit.page_start,
                        page_end=hit.page_end,
                        bm25_rank=hit.bm25_rank,
                        bm25_score=hit.bm25_score,
                        semantic_rank=hit.semantic_rank,
                        semantic_score=hit.semantic_score,
                        rrf_score=hit.rrf_score,
                        paper_metadata=snap.metadata,
                    )
                    evidence_items.append(record)
                    source_registry[source_id] = record
                per_paper_counts[pid] = len(canonical_hits)
                chunked_paper_count += 1

        if total_picked == 0 and any(cov == "insufficient" for cov in paper_coverage.values()):
            logger.info(
                "ResearchEvidenceRetriever found zero usable evidence for project_id=%d",
                project_id,
            )

        stats = SynthesisRetrievalStats(
            selected_paper_count=len(snapshots),
            chunked_paper_count=chunked_paper_count,
            abstract_fallback_paper_count=abstract_fallback_paper_count,
            insufficient_paper_count=insufficient_paper_count,
            total_retrieved_sources=len(evidence_items),
            per_paper_source_counts=per_paper_counts,
            deduplicated_chunks_removed=dedup_removed,
            truncated_source_count=0,
            context_char_count=0,
        )

        return RetrievedEvidenceBundle(
            project_id=project_id,
            research_goal=clean_goal,
            include_abstract_fallback=include_abstract_fallback,
            selected_paper_ids=selected_paper_ids,
            paper_metadata=paper_metadata,
            paper_coverage=paper_coverage,
            evidence_items=evidence_items,
            source_registry=source_registry,
            stats=stats,
            warnings=warnings,
        )
