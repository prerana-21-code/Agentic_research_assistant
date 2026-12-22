"""Standalone Reciprocal Rank Fusion (RRF) algorithm for hybrid retrieval."""

from collections.abc import Sequence
from dataclasses import dataclass
import math
from typing import Any

from app.core.exceptions import RRFFusionError
from app.retrieval.bm25_search import BM25SearchHit
from app.retrieval.vector_store import VectorSearchHit

DEFAULT_RRF_K = 60

BM25ResultItem = BM25SearchHit | Any
SemanticResultItem = VectorSearchHit | Any


@dataclass(frozen=True)
class RRFMergedHit:
    """Merged hybrid search hit combining lexical BM25 and dense semantic rankings.

    `rrf_score` is computed strictly as `sum(1 / (k + rank))` over systems in which
    the chunk appeared, and is not normalized or treated as a probability.
    """

    chunk_id: str
    paper_id: int
    chunk_index: int
    text: str
    page_start: int | None
    page_end: int | None
    title: str | None
    doi: str | None
    publication_year: int | None
    source: str | None
    bm25_rank: int | None
    bm25_score: float | None
    semantic_rank: int | None
    semantic_score: float | None
    rrf_score: float
    rank: int
    matched_terms: tuple[str, ...]
    metadata: dict[str, Any]


@dataclass(frozen=True)
class _NormalizedHit:
    """Internal normalized representation of one BM25 or semantic retrieval result."""

    chunk_id: str
    paper_id: int
    chunk_index: int
    text: str
    page_start: int | None
    page_end: int | None
    title: str | None
    doi: str | None
    publication_year: int | None
    source: str | None
    rank: int
    score: float
    matched_terms: tuple[str, ...]
    metadata: dict[str, Any]


def _validate_positive_int(value: Any, name: str) -> int:
    """Validate strictly positive non-boolean integer parameters."""
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise RRFFusionError(f"{name} must be a positive integer.")
    return value


def _validate_finite_float(value: Any, label: str) -> float:
    """Validate finite non-boolean numeric scores."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise RRFFusionError(f"{label} must be a numeric value.")
    as_float = float(value)
    if not math.isfinite(as_float):
        raise RRFFusionError(f"{label} must be finite (got {value}).")
    return as_float


def _parse_int_field(
    value: Any,
    field_name: str,
    *,
    allow_none: bool = False,
    min_value: int | None = None,
) -> int | None:
    """Extract and validate an integer field without silently coercing booleans."""
    if value is None:
        if allow_none:
            return None
        raise RRFFusionError(f"Missing required integer metadata '{field_name}'.")
    if isinstance(value, bool) or not isinstance(value, int):
        raise RRFFusionError(f"Metadata field '{field_name}' must be an integer.")
    if min_value is not None and value < min_value:
        raise RRFFusionError(f"Metadata field '{field_name}' must be >= {min_value}.")
    return int(value)


def _parse_optional_str(value: Any, field_name: str) -> str | None:
    """Extract an optional string metadata field cleanly."""
    if value is None:
        return None
    if not isinstance(value, str):
        raise RRFFusionError(f"Metadata field '{field_name}' must be a string.")
    return value


def _normalize_item(
    item: Any,
    *,
    position_rank: int,
    system_name: str,
) -> _NormalizedHit:
    """Validate and normalize one BM25 or semantic search result into common structure."""
    chunk_id = getattr(item, "chunk_id", None)
    if not isinstance(chunk_id, str) or not chunk_id.strip():
        raise RRFFusionError(
            f"{system_name} result at rank {position_rank} is missing a valid chunk_id."
        )

    text = getattr(item, "text", None)
    if not isinstance(text, str) or not text:
        raise RRFFusionError(
            f"{system_name} result '{chunk_id}' is missing valid non-empty chunk text."
        )

    raw_meta = getattr(item, "metadata", None)
    if raw_meta is None:
        metadata: dict[str, Any] = {}
    elif isinstance(raw_meta, dict):
        metadata = dict(raw_meta)
    else:
        raise RRFFusionError(
            f"{system_name} result '{chunk_id}' has invalid metadata type {type(raw_meta).__name__}."
        )

    # Validate explicit 1-based rank if provided (BM25SearchHit), and verify positional alignment.
    if hasattr(item, "rank") and getattr(item, "rank") is not None:
        explicit_rank = _validate_positive_int(
            getattr(item, "rank"),
            f"{system_name} rank for chunk '{chunk_id}'",
        )
        if explicit_rank != position_rank:
            raise RRFFusionError(
                f"{system_name} rank mismatch for chunk '{chunk_id}': "
                f"expected 1-based position {position_rank}, got {explicit_rank}."
            )
        resolved_rank = explicit_rank
    else:
        resolved_rank = position_rank

    if system_name == "BM25":
        raw_score = getattr(item, "score", None)
        resolved_score = _validate_finite_float(
            raw_score, f"BM25 score for chunk '{chunk_id}'"
        )
    else:
        raw_score = getattr(item, "similarity_score", None)
        if raw_score is None:
            raw_score = getattr(item, "score", None)
        resolved_score = _validate_finite_float(
            raw_score, f"Semantic similarity score for chunk '{chunk_id}'"
        )
        if hasattr(item, "distance") and getattr(item, "distance") is not None:
            _validate_finite_float(
                getattr(item, "distance"),
                f"Semantic distance for chunk '{chunk_id}'",
            )

    raw_paper_id = getattr(item, "paper_id", None)
    if raw_paper_id is None:
        raw_paper_id = metadata.get("paper_id")
    paper_id = _parse_int_field(raw_paper_id, "paper_id", allow_none=False, min_value=1)
    assert paper_id is not None

    raw_chunk_idx = getattr(item, "chunk_index", None)
    if raw_chunk_idx is None:
        raw_chunk_idx = metadata.get("chunk_index")
    chunk_index = _parse_int_field(raw_chunk_idx, "chunk_index", allow_none=False, min_value=0)
    assert chunk_index is not None

    raw_page_start = getattr(item, "page_start", None)
    if raw_page_start is None:
        raw_page_start = metadata.get("page_start")
    page_start = _parse_int_field(raw_page_start, "page_start", allow_none=True, min_value=1)

    raw_page_end = getattr(item, "page_end", None)
    if raw_page_end is None:
        raw_page_end = metadata.get("page_end")
    page_end = _parse_int_field(raw_page_end, "page_end", allow_none=True, min_value=1)

    if page_start is not None and page_end is not None and page_end < page_start:
        raise RRFFusionError(
            f"{system_name} chunk '{chunk_id}' has invalid page range ({page_start}..{page_end})."
        )

    title = _parse_optional_str(
        getattr(item, "title", None) if getattr(item, "title", None) is not None else metadata.get("title"),
        "title",
    )
    doi = _parse_optional_str(
        getattr(item, "doi", None) if getattr(item, "doi", None) is not None else metadata.get("doi"),
        "doi",
    )
    pub_year_raw = getattr(item, "publication_year", None)
    if pub_year_raw is None:
        pub_year_raw = metadata.get("publication_year")
    publication_year = _parse_int_field(pub_year_raw, "publication_year", allow_none=True)
    source = _parse_optional_str(
        getattr(item, "source", None) if getattr(item, "source", None) is not None else metadata.get("source"),
        "source",
    )

    raw_terms = getattr(item, "matched_terms", ()) or ()
    matched_terms = tuple(str(term) for term in raw_terms)

    return _NormalizedHit(
        chunk_id=chunk_id,
        paper_id=paper_id,
        chunk_index=chunk_index,
        text=text,
        page_start=page_start,
        page_end=page_end,
        title=title,
        doi=doi,
        publication_year=publication_year,
        source=source,
        rank=resolved_rank,
        score=resolved_score,
        matched_terms=matched_terms,
        metadata=metadata,
    )


def _validate_and_merge_metadata(
    bm25_hit: _NormalizedHit,
    semantic_hit: _NormalizedHit,
) -> dict[str, Any]:
    """Ensure matching chunk_ids share consistent chunk provenance before merging."""
    chunk_id = bm25_hit.chunk_id

    for field_name in (
        "paper_id",
        "chunk_index",
        "text",
        "page_start",
        "page_end",
        "title",
        "doi",
        "publication_year",
        "source",
    ):
        left = getattr(bm25_hit, field_name)
        right = getattr(semantic_hit, field_name)
        if left is not None and right is not None and left != right:
            raise RRFFusionError(
                f"Inconsistent metadata for matching chunk_id '{chunk_id}' on field '{field_name}'."
            )

    merged_meta = dict(semantic_hit.metadata)
    for key, val in bm25_hit.metadata.items():
        if key in merged_meta and merged_meta[key] != val:
            raise RRFFusionError(
                f"Inconsistent metadata dictionary value for chunk_id '{chunk_id}' on key '{key}'."
            )
        merged_meta[key] = val
    return merged_meta


def _validate_input_sequence(results: Sequence[Any], name: str) -> Sequence[Any]:
    """Validate that a retrieval result list is a sequence (not None, str, bytes, or dict)."""
    if results is None or isinstance(results, (str, bytes, dict)) or not isinstance(results, Sequence):
        raise RRFFusionError(f"{name} must be a sequence of search hits.")
    return results


def reciprocal_rank_fusion(
    bm25_results: Sequence[BM25ResultItem],
    semantic_results: Sequence[SemanticResultItem],
    *,
    k: int = DEFAULT_RRF_K,
    top_k: int | None = None,
) -> list[RRFMergedHit]:
    """Merge ranked BM25 and semantic hits via Reciprocal Rank Fusion (RRF).

    Computes `RRF(d) = sum(1.0 / (k + rank))` using 1-based rank positions from each
    retrieval list where `d` appears. Preserves original chunk metadata and retrieval-specific
    ranks/scores without mutating any caller inputs.
    """
    resolved_k = _validate_positive_int(k, "k")
    resolved_top_k = _validate_positive_int(top_k, "top_k") if top_k is not None else None

    bm25_seq = _validate_input_sequence(bm25_results, "bm25_results")
    sem_seq = _validate_input_sequence(semantic_results, "semantic_results")

    bm25_by_id: dict[str, _NormalizedHit] = {}
    for pos, item in enumerate(bm25_seq, start=1):
        norm = _normalize_item(item, position_rank=pos, system_name="BM25")
        if norm.chunk_id in bm25_by_id:
            raise RRFFusionError(f"Duplicate chunk_id '{norm.chunk_id}' in BM25 results.")
        bm25_by_id[norm.chunk_id] = norm

    semantic_by_id: dict[str, _NormalizedHit] = {}
    for pos, item in enumerate(sem_seq, start=1):
        norm = _normalize_item(item, position_rank=pos, system_name="Semantic")
        if norm.chunk_id in semantic_by_id:
            raise RRFFusionError(f"Duplicate chunk_id '{norm.chunk_id}' in Semantic results.")
        semantic_by_id[norm.chunk_id] = norm

    if not bm25_by_id and not semantic_by_id:
        return []

    all_chunk_ids = list(dict.fromkeys([*bm25_by_id.keys(), *semantic_by_id.keys()]))
    fused_candidates: list[tuple[tuple[Any, ...], dict[str, Any]]] = []

    for chunk_id in all_chunk_ids:
        b_hit = bm25_by_id.get(chunk_id)
        s_hit = semantic_by_id.get(chunk_id)

        rrf_score = 0.0
        source_count = 0
        ranks: list[int] = []

        if b_hit is not None:
            rrf_score += 1.0 / (resolved_k + b_hit.rank)
            source_count += 1
            ranks.append(b_hit.rank)
        if s_hit is not None:
            rrf_score += 1.0 / (resolved_k + s_hit.rank)
            source_count += 1
            ranks.append(s_hit.rank)

        if b_hit is not None and s_hit is not None:
            merged_meta = _validate_and_merge_metadata(b_hit, s_hit)
            primary = b_hit
            secondary = s_hit
        elif b_hit is not None:
            merged_meta = dict(b_hit.metadata)
            primary = b_hit
            secondary = None
        else:
            assert s_hit is not None
            merged_meta = dict(s_hit.metadata)
            primary = s_hit
            secondary = None

        page_start = primary.page_start if primary.page_start is not None else (secondary.page_start if secondary else None)
        page_end = primary.page_end if primary.page_end is not None else (secondary.page_end if secondary else None)
        title = primary.title if primary.title is not None else (secondary.title if secondary else None)
        doi = primary.doi if primary.doi is not None else (secondary.doi if secondary else None)
        publication_year = primary.publication_year if primary.publication_year is not None else (secondary.publication_year if secondary else None)
        source = primary.source if primary.source is not None else (secondary.source if secondary else None)

        best_rank = min(ranks)
        sort_key = (
            -rrf_score,
            -source_count,
            best_rank,
            primary.paper_id,
            primary.chunk_index,
            chunk_id,
        )
        fused_candidates.append(
            (
                sort_key,
                {
                    "chunk_id": chunk_id,
                    "paper_id": primary.paper_id,
                    "chunk_index": primary.chunk_index,
                    "text": primary.text,
                    "page_start": page_start,
                    "page_end": page_end,
                    "title": title,
                    "doi": doi,
                    "publication_year": publication_year,
                    "source": source,
                    "bm25_rank": b_hit.rank if b_hit is not None else None,
                    "bm25_score": b_hit.score if b_hit is not None else None,
                    "semantic_rank": s_hit.rank if s_hit is not None else None,
                    "semantic_score": s_hit.score if s_hit is not None else None,
                    "rrf_score": rrf_score,
                    "matched_terms": b_hit.matched_terms if b_hit is not None else (),
                    "metadata": merged_meta,
                },
            )
        )

    fused_candidates.sort(key=lambda entry: entry[0])
    selected = (
        fused_candidates[:resolved_top_k]
        if resolved_top_k is not None
        else fused_candidates
    )

    return [
        RRFMergedHit(rank=final_rank, **payload)
        for final_rank, (_sort_key, payload) in enumerate(selected, start=1)
    ]


class RRFFuser:
    """Reusable configured Reciprocal Rank Fusion helper."""

    def __init__(self, *, k: int = DEFAULT_RRF_K) -> None:
        self.k = _validate_positive_int(k, "k")

    def fuse(
        self,
        bm25_results: Sequence[BM25ResultItem],
        semantic_results: Sequence[SemanticResultItem],
        *,
        top_k: int | None = None,
        k: int | None = None,
    ) -> list[RRFMergedHit]:
        """Fuse BM25 and semantic result lists using the configured smoothing constant."""
        return reciprocal_rank_fusion(
            bm25_results,
            semantic_results,
            k=k if k is not None else self.k,
            top_k=top_k,
        )
