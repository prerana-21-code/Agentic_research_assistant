"""Deterministic RAG Context Builder organizing hybrid retrieval hits with budget guarantees."""

from collections.abc import Sequence
from dataclasses import dataclass
import math
import re
from typing import Any

from app.core.config import Settings, get_settings
from app.core.exceptions import ContextBuildError
from app.retrieval.rrf import RRFMergedHit
from app.rag.schemas import (
    ExcludedEvidenceRecord,
    PreparedContext,
    RAGSourceRecord,
)
from app.schemas.retrieval import HybridSearchHitResponse, HybridSearchResponse

_TRUNCATION_MARKER = " ... [TRUNCATED DUE TO CONTEXT BUDGET]"
_MIN_TRUNCATED_EXCERPT_CHARS = 30
_TAG_ESCAPE_RE = re.compile(
    r"<(/?)(EVIDENCE_TEXT|RETRIEVED_EVIDENCE|RESEARCH_QUESTION)>",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class _NormalizedCandidate:
    """Validated candidate hit prior to deduplication and budget selection."""

    chunk_id: str
    paper_id: int
    chunk_index: int
    rank: int
    title: str | None
    doi: str | None
    publication_year: int | None
    source: str | None
    page_start: int | None
    page_end: int | None
    bm25_rank: int | None
    bm25_score: float | None
    semantic_rank: int | None
    semantic_score: float | None
    rrf_score: float
    matched_terms: tuple[str, ...]
    text: str


def _escape_untrusted_tags(text: str) -> str:
    """Neutralize XML-like delimiter tags inside untrusted PDF chunk text."""
    return _TAG_ESCAPE_RE.sub(lambda m: f"[{m.group(1)}{m.group(2).upper()}]", text)


def _format_page_label(page_start: int | None, page_end: int | None) -> str:
    """Format page provenance cleanly for prompt headers."""
    if page_start is None and page_end is None:
        return "N/A"
    if page_start is not None and page_end is not None:
        if page_start == page_end:
            return f"p.{page_start}"
        return f"pp.{page_start}-{page_end}"
    single = page_start if page_start is not None else page_end
    return f"p.{single}"


def _format_source_header(source_id: str, cand: _NormalizedCandidate) -> str:
    """Render full non-truncatable metadata header line for an evidence block."""
    title_str = cand.title.strip() if cand.title and cand.title.strip() else "Untitled Paper"
    year_str = str(cand.publication_year) if cand.publication_year is not None else "N/A"
    doi_str = cand.doi.strip() if cand.doi and cand.doi.strip() else "N/A"
    page_str = _format_page_label(cand.page_start, cand.page_end)

    prov_parts = [f"Rank #{cand.rank}", f"RRF={cand.rrf_score:.4f}"]
    if cand.bm25_rank is not None:
        bm25_score_str = f"{cand.bm25_score:.3f}" if cand.bm25_score is not None else "N/A"
        prov_parts.append(f"BM25=#{cand.bm25_rank} ({bm25_score_str})")
    if cand.semantic_rank is not None:
        sem_score_str = f"{cand.semantic_score:.3f}" if cand.semantic_score is not None else "N/A"
        prov_parts.append(f"Semantic=#{cand.semantic_rank} ({sem_score_str})")

    return (
        f"[{source_id}] Title: {title_str} | Paper ID: {cand.paper_id} | "
        f"Chunk ID: {cand.chunk_id} | Chunk Index: {cand.chunk_index} | "
        f"Pages: {page_str} | Year: {year_str} | DOI: {doi_str} | "
        f"Provenance: {', '.join(prov_parts)}"
    )


def _render_block(header: str, safe_excerpt: str) -> str:
    """Assemble full source block with explicit untrusted evidence markers."""
    return f"{header}\n<EVIDENCE_TEXT>\n{safe_excerpt}\n</EVIDENCE_TEXT>"


def _truncate_text_cleanly(text: str, max_excerpt_len: int) -> str:
    """Truncate text cleanly at a word boundary within max_excerpt_len."""
    if max_excerpt_len <= 0:
        return ""
    if len(text) <= max_excerpt_len:
        return text
    cutoff = text.rfind(" ", 0, max_excerpt_len + 1)
    if cutoff < max(1, max_excerpt_len // 2):
        cutoff = max_excerpt_len
    return text[:cutoff].rstrip()


def _validate_positive_int(value: Any, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ContextBuildError(f"{name} must be a positive integer.")
    return int(value)


def _normalize_candidate(item: Any, idx: int) -> _NormalizedCandidate:
    """Validate required fields on a HybridSearchHitResponse or RRFMergedHit."""
    if not isinstance(item, (HybridSearchHitResponse, RRFMergedHit)):
        # Allow duck-typed test objects only if they satisfy the full contract.
        required_attrs = ("chunk_id", "paper_id", "chunk_index", "rank", "text", "rrf_score")
        if not all(hasattr(item, attr) for attr in required_attrs):
            raise ContextBuildError(
                f"Context hit at index {idx} has unsupported type {type(item).__name__}."
            )

    chunk_id = getattr(item, "chunk_id", None)
    if not isinstance(chunk_id, str) or not chunk_id.strip():
        raise ContextBuildError(f"Context hit at index {idx} is missing a valid chunk_id.")

    paper_id = getattr(item, "paper_id", None)
    if isinstance(paper_id, bool) or not isinstance(paper_id, int) or paper_id < 1:
        raise ContextBuildError(f"Context hit '{chunk_id}' has invalid paper_id.")

    chunk_index = getattr(item, "chunk_index", None)
    if isinstance(chunk_index, bool) or not isinstance(chunk_index, int) or chunk_index < 0:
        raise ContextBuildError(f"Context hit '{chunk_id}' has invalid chunk_index.")

    rank = getattr(item, "rank", None)
    if isinstance(rank, bool) or not isinstance(rank, int) or rank < 1:
        raise ContextBuildError(f"Context hit '{chunk_id}' has invalid rank.")

    text = getattr(item, "text", None)
    if not isinstance(text, str) or not text.strip():
        raise ContextBuildError(f"Context hit '{chunk_id}' has empty chunk text.")

    rrf_score = getattr(item, "rrf_score", None)
    if isinstance(rrf_score, bool) or not isinstance(rrf_score, (int, float)) or not math.isfinite(float(rrf_score)):
        raise ContextBuildError(f"Context hit '{chunk_id}' has non-finite rrf_score.")

    page_start = getattr(item, "page_start", None)
    page_end = getattr(item, "page_end", None)
    if page_start is not None and (isinstance(page_start, bool) or not isinstance(page_start, int) or page_start < 1):
        raise ContextBuildError(f"Context hit '{chunk_id}' has invalid page_start.")
    if page_end is not None and (isinstance(page_end, bool) or not isinstance(page_end, int) or page_end < 1):
        raise ContextBuildError(f"Context hit '{chunk_id}' has invalid page_end.")
    if page_start is not None and page_end is not None and page_end < page_start:
        raise ContextBuildError(f"Context hit '{chunk_id}' has invalid page range ({page_start}..{page_end}).")

    title = getattr(item, "title", None)
    doi = getattr(item, "doi", None)
    publication_year = getattr(item, "publication_year", None)
    source = getattr(item, "source", None)
    bm25_rank = getattr(item, "bm25_rank", None)
    bm25_score = getattr(item, "bm25_score", None)
    semantic_rank = getattr(item, "semantic_rank", None)
    semantic_score = getattr(item, "semantic_score", None)
    raw_terms = getattr(item, "matched_terms", ()) or ()

    return _NormalizedCandidate(
        chunk_id=chunk_id.strip(),
        paper_id=int(paper_id),
        chunk_index=int(chunk_index),
        rank=int(rank),
        title=title.strip() if isinstance(title, str) and title.strip() else None,
        doi=doi.strip() if isinstance(doi, str) and doi.strip() else None,
        publication_year=int(publication_year) if isinstance(publication_year, int) and not isinstance(publication_year, bool) else None,
        source=source.strip() if isinstance(source, str) and source.strip() else None,
        page_start=int(page_start) if page_start is not None else None,
        page_end=int(page_end) if page_end is not None else None,
        bm25_rank=int(bm25_rank) if bm25_rank is not None else None,
        bm25_score=float(bm25_score) if bm25_score is not None else None,
        semantic_rank=int(semantic_rank) if semantic_rank is not None else None,
        semantic_score=float(semantic_score) if semantic_score is not None else None,
        rrf_score=float(rrf_score),
        matched_terms=tuple(str(t) for t in raw_terms),
        text=text.strip(),
    )


class ContextBuilder:
    """Assembles deterministic, deduplicated, metadata-preserving context for RAG prompts."""

    def __init__(self, settings: Settings | None = None) -> None:
        self.settings = settings or get_settings()

    def build(
        self,
        retrieval_input: HybridSearchResponse | Sequence[HybridSearchHitResponse | RRFMergedHit],
        *,
        max_context_chars: int | None = None,
        max_sources: int | None = None,
    ) -> PreparedContext:
        """Convert ranked hybrid retrieval hits into a structured PreparedContext."""
        resolved_max_chars = _validate_positive_int(
            max_context_chars if max_context_chars is not None else self.settings.rag_max_context_chars,
            "max_context_chars",
        )
        resolved_max_sources = _validate_positive_int(
            max_sources if max_sources is not None else self.settings.rag_max_sources,
            "max_sources",
        )

        if retrieval_input is None:
            raise ContextBuildError("retrieval_input must not be None.")

        if isinstance(retrieval_input, HybridSearchResponse):
            raw_hits: Sequence[Any] = retrieval_input.results
        elif isinstance(retrieval_input, Sequence) and not isinstance(
            retrieval_input, (str, bytes)
        ):
            raw_hits = retrieval_input
        else:
            raise ContextBuildError(
                f"Expected HybridSearchResponse or sequence of hits, got {type(retrieval_input).__name__}."
            )

        if not raw_hits:
            return PreparedContext(
                sources=[],
                source_map={},
                formatted_context="",
                total_input_hits=0,
                included_source_count=0,
                excluded_sources=[],
                duplicate_count=0,
                truncated_count=0,
                total_context_chars=0,
                max_context_chars=resolved_max_chars,
                max_sources=resolved_max_sources,
            )

        validated = [_normalize_candidate(item, idx) for idx, item in enumerate(raw_hits)]
        # Deterministic ordering strictly by final hybrid rank, then canonical identity.
        validated.sort(
            key=lambda c: (c.rank, -c.rrf_score, c.paper_id, c.chunk_index, c.chunk_id)
        )

        seen_chunk_ids: set[str] = set()
        excluded: list[ExcludedEvidenceRecord] = []
        duplicate_count = 0
        included_sources: list[RAGSourceRecord] = []
        rendered_blocks: list[str] = []
        used_chars = 0
        truncated_count = 0

        for cand in validated:
            if cand.chunk_id in seen_chunk_ids:
                duplicate_count += 1
                excluded.append(
                    ExcludedEvidenceRecord(
                        chunk_id=cand.chunk_id,
                        paper_id=cand.paper_id,
                        rank=cand.rank,
                        reason="duplicate_chunk_id",
                    )
                )
                continue
            seen_chunk_ids.add(cand.chunk_id)

            if len(included_sources) >= resolved_max_sources:
                excluded.append(
                    ExcludedEvidenceRecord(
                        chunk_id=cand.chunk_id,
                        paper_id=cand.paper_id,
                        rank=cand.rank,
                        reason="max_sources_limit",
                    )
                )
                continue

            next_source_id = f"S{len(included_sources) + 1}"
            header = _format_source_header(next_source_id, cand)
            safe_full_text = _escape_untrusted_tags(cand.text)
            full_block = _render_block(header, safe_full_text)
            separator_len = 2 if rendered_blocks else 0
            remaining = resolved_max_chars - used_chars - separator_len

            if len(full_block) <= remaining:
                rendered_blocks.append(full_block)
                used_chars += separator_len + len(full_block)
                included_sources.append(
                    RAGSourceRecord(
                        source_id=next_source_id,
                        chunk_id=cand.chunk_id,
                        paper_id=cand.paper_id,
                        chunk_index=cand.chunk_index,
                        rank=cand.rank,
                        title=cand.title,
                        doi=cand.doi,
                        publication_year=cand.publication_year,
                        source=cand.source,
                        page_start=cand.page_start,
                        page_end=cand.page_end,
                        bm25_rank=cand.bm25_rank,
                        bm25_score=cand.bm25_score,
                        semantic_rank=cand.semantic_rank,
                        semantic_score=cand.semantic_score,
                        rrf_score=cand.rrf_score,
                        matched_terms=list(cand.matched_terms),
                        text=safe_full_text,
                        original_char_count=len(cand.text),
                        included_char_count=len(safe_full_text),
                        is_truncated=False,
                    )
                )
                continue

            # Exceeds budget: never truncate header metadata; truncate ONLY body text if feasible.
            wrapper_len = len(_render_block(header, ""))
            max_excerpt_len = remaining - wrapper_len - len(_TRUNCATION_MARKER)
            if max_excerpt_len >= _MIN_TRUNCATED_EXCERPT_CHARS:
                truncated_excerpt = _truncate_text_cleanly(safe_full_text, max_excerpt_len)
                if truncated_excerpt:
                    marked_excerpt = f"{truncated_excerpt}{_TRUNCATION_MARKER}"
                    truncated_block = _render_block(header, marked_excerpt)
                    rendered_blocks.append(truncated_block)
                    used_chars += separator_len + len(truncated_block)
                    truncated_count += 1
                    included_sources.append(
                        RAGSourceRecord(
                            source_id=next_source_id,
                            chunk_id=cand.chunk_id,
                            paper_id=cand.paper_id,
                            chunk_index=cand.chunk_index,
                            rank=cand.rank,
                            title=cand.title,
                            doi=cand.doi,
                            publication_year=cand.publication_year,
                            source=cand.source,
                            page_start=cand.page_start,
                            page_end=cand.page_end,
                            bm25_rank=cand.bm25_rank,
                            bm25_score=cand.bm25_score,
                            semantic_rank=cand.semantic_rank,
                            semantic_score=cand.semantic_score,
                            rrf_score=cand.rrf_score,
                            matched_terms=list(cand.matched_terms),
                            text=marked_excerpt,
                            original_char_count=len(cand.text),
                            included_char_count=len(truncated_excerpt),
                            is_truncated=True,
                        )
                    )
                    continue

            excluded.append(
                ExcludedEvidenceRecord(
                    chunk_id=cand.chunk_id,
                    paper_id=cand.paper_id,
                    rank=cand.rank,
                    reason="context_char_budget",
                )
            )

        formatted_context = "\n\n".join(rendered_blocks)
        source_map = {src.source_id: src for src in included_sources}

        return PreparedContext(
            sources=included_sources,
            source_map=source_map,
            formatted_context=formatted_context,
            total_input_hits=len(validated),
            included_source_count=len(included_sources),
            excluded_sources=excluded,
            duplicate_count=duplicate_count,
            truncated_count=truncated_count,
            total_context_chars=len(formatted_context),
            max_context_chars=resolved_max_chars,
            max_sources=resolved_max_sources,
        )
