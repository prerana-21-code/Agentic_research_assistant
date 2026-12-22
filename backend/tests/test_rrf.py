"""Unit tests for Module 7 Phase 1: Standalone Reciprocal Rank Fusion (RRF)."""

from copy import deepcopy
from typing import Any

import pytest

from app.core.exceptions import RRFFusionError
from app.retrieval.bm25_search import BM25SearchHit
from app.retrieval.rrf import (
    DEFAULT_RRF_K,
    RRFFuser,
    RRFMergedHit,
    reciprocal_rank_fusion,
)
from app.retrieval.vector_store import VectorSearchHit


def _bm25_hit(
    *,
    chunk_id: str,
    paper_id: int = 1,
    chunk_index: int = 0,
    text: str = "Sample scientific chunk text.",
    score: float = 2.5,
    rank: int = 1,
    page_start: int = 1,
    page_end: int = 2,
    title: str = "Research Paper",
    doi: str | None = "10.1000/paper",
    publication_year: int | None = 2024,
    source: str | None = "openalex",
    matched_terms: tuple[str, ...] = ("scientific",),
    extra_meta: dict[str, Any] | None = None,
) -> BM25SearchHit:
    meta: dict[str, Any] = {
        "paper_id": paper_id,
        "chunk_index": chunk_index,
        "page_start": page_start,
        "page_end": page_end,
        "title": title,
    }
    if doi is not None:
        meta["doi"] = doi
    if publication_year is not None:
        meta["publication_year"] = publication_year
    if source is not None:
        meta["source"] = source
    if extra_meta:
        meta.update(extra_meta)

    return BM25SearchHit(
        chunk_id=chunk_id,
        paper_id=paper_id,
        chunk_index=chunk_index,
        text=text,
        score=score,
        rank=rank,
        page_start=page_start,
        page_end=page_end,
        title=title,
        doi=doi,
        publication_year=publication_year,
        source=source,
        matched_terms=matched_terms,
        metadata=meta,
    )


def _semantic_hit(
    *,
    chunk_id: str,
    paper_id: int = 1,
    chunk_index: int = 0,
    text: str = "Sample scientific chunk text.",
    similarity_score: float = 0.85,
    distance: float = 0.15,
    page_start: int = 1,
    page_end: int = 2,
    title: str = "Research Paper",
    doi: str | None = "10.1000/paper",
    publication_year: int | None = 2024,
    source: str | None = "openalex",
    extra_meta: dict[str, Any] | None = None,
) -> VectorSearchHit:
    meta: dict[str, Any] = {
        "paper_id": paper_id,
        "chunk_index": chunk_index,
        "page_start": page_start,
        "page_end": page_end,
        "title": title,
    }
    if doi is not None:
        meta["doi"] = doi
    if publication_year is not None:
        meta["publication_year"] = publication_year
    if source is not None:
        meta["source"] = source
    if extra_meta:
        meta.update(extra_meta)

    return VectorSearchHit(
        chunk_id=chunk_id,
        text=text,
        distance=distance,
        similarity_score=similarity_score,
        metadata=meta,
    )


def test_rrf_exact_numerical_fusion_overlap_and_single_source_preservation() -> None:
    """Computes exact 1/(k+rank) scores across dual-list overlap and single-list hits."""
    bm25_list = [
        _bm25_hit(chunk_id="c_bm25_only", paper_id=1, chunk_index=0, rank=1, score=12.4, text="Only BM25 hit."),
        _bm25_hit(
            chunk_id="c_both",
            paper_id=2,
            chunk_index=1,
            rank=2,
            score=7.8,
            text="Appears in both systems.",
            page_start=3,
            page_end=4,
            title="Dual Hit Paper",
            doi="10.1000/dual",
            publication_year=2025,
            source="semantic_scholar",
            matched_terms=("both", "systems"),
        ),
    ]
    semantic_list = [
        _semantic_hit(
            chunk_id="c_both",
            paper_id=2,
            chunk_index=1,
            similarity_score=0.92,
            distance=0.08,
            text="Appears in both systems.",
            page_start=3,
            page_end=4,
            title="Dual Hit Paper",
            doi="10.1000/dual",
            publication_year=2025,
            source="semantic_scholar",
        ),
        _semantic_hit(
            chunk_id="c_sem_only",
            paper_id=3,
            chunk_index=0,
            similarity_score=0.77,
            distance=0.23,
            text="Only Semantic hit.",
            doi=None,
        ),
    ]

    fused = reciprocal_rank_fusion(bm25_list, semantic_list)

    assert DEFAULT_RRF_K == 60
    assert len(fused) == 3
    assert [h.chunk_id for h in fused] == ["c_both", "c_bm25_only", "c_sem_only"]
    assert [h.rank for h in fused] == [1, 2, 3]

    dual = fused[0]
    assert isinstance(dual, RRFMergedHit)
    assert dual.rrf_score == pytest.approx((1.0 / (60 + 2)) + (1.0 / (60 + 1)))
    assert dual.bm25_rank == 2
    assert dual.bm25_score == 7.8
    assert dual.semantic_rank == 1
    assert dual.semantic_score == 0.92
    assert dual.paper_id == 2
    assert dual.chunk_index == 1
    assert dual.page_start == 3
    assert dual.page_end == 4
    assert dual.title == "Dual Hit Paper"
    assert dual.doi == "10.1000/dual"
    assert dual.publication_year == 2025
    assert dual.source == "semantic_scholar"
    assert dual.matched_terms == ("both", "systems")

    # BM25-only hit retains BM25 fields and sets semantic fields to None.
    b_only = fused[1]
    assert b_only.rrf_score == pytest.approx(1.0 / (60 + 1))
    assert b_only.bm25_rank == 1
    assert b_only.bm25_score == 12.4
    assert b_only.semantic_rank is None
    assert b_only.semantic_score is None

    # Semantic-only hit retains semantic fields and sets BM25 fields to None.
    s_only = fused[2]
    assert s_only.rrf_score == pytest.approx(1.0 / (60 + 2))
    assert s_only.bm25_rank is None
    assert s_only.bm25_score is None
    assert s_only.semantic_rank == 2
    assert s_only.semantic_score == 0.77
    assert s_only.doi is None


def test_empty_inputs_single_empty_list_top_k_and_custom_k() -> None:
    """Supports empty lists, configurable k, RRFFuser wrapper, and top_k slicing."""
    assert reciprocal_rank_fusion([], []) == []

    b1 = _bm25_hit(chunk_id="b1", paper_id=1, chunk_index=0, rank=1, score=3.0)
    b2 = _bm25_hit(chunk_id="b2", paper_id=2, chunk_index=0, rank=2, score=1.5)
    only_b = reciprocal_rank_fusion([b1, b2], [], k=10)
    assert [h.chunk_id for h in only_b] == ["b1", "b2"]
    assert only_b[0].rrf_score == pytest.approx(1.0 / 11.0)
    assert only_b[1].rrf_score == pytest.approx(1.0 / 12.0)

    s1 = _semantic_hit(chunk_id="s1", paper_id=3, chunk_index=0, similarity_score=0.9, distance=0.1)
    only_s = RRFFuser(k=20).fuse([], [s1], top_k=5)
    assert len(only_s) == 1
    assert only_s[0].chunk_id == "s1"
    assert only_s[0].rrf_score == pytest.approx(1.0 / 21.0)

    top_one = RRFFuser(k=60).fuse([b1, b2], [s1], top_k=1)
    assert len(top_one) == 1
    assert top_one[0].rank == 1


def test_deterministic_tie_breaking_and_input_immutability() -> None:
    """Breaks exact RRF score ties deterministically without mutating caller objects."""
    # Single-list symmetric tie at rank 1 (1/61 each): higher paper/chunk tie-broken deterministically.
    bm25_tie = [_bm25_hit(chunk_id="p5_c0", paper_id=5, chunk_index=0, rank=1, score=1.0)]
    sem_tie = [_semantic_hit(chunk_id="p2_c0", paper_id=2, chunk_index=0, similarity_score=0.9)]

    bm25_snapshot = deepcopy(bm25_tie)
    sem_snapshot = deepcopy(sem_tie)

    tied_single = reciprocal_rank_fusion(bm25_tie, sem_tie, k=60)
    assert [h.chunk_id for h in tied_single] == ["p2_c0", "p5_c0"]
    assert tied_single[0].rrf_score == pytest.approx(tied_single[1].rrf_score)

    # Dual-list tie vs single-list at rank 1 with k=1 vs exact dual symmetric tie:
    # Symmetric dual tie: (rank 1 + rank 2) == (rank 2 + rank 1)
    b_sym = [
        _bm25_hit(chunk_id="p9_c0", paper_id=9, chunk_index=0, rank=1, text="Chunk 9"),
        _bm25_hit(chunk_id="p4_c1", paper_id=4, chunk_index=1, rank=2, text="Chunk 4"),
    ]
    s_sym = [
        _semantic_hit(chunk_id="p4_c1", paper_id=4, chunk_index=1, text="Chunk 4"),
        _semantic_hit(chunk_id="p9_c0", paper_id=9, chunk_index=0, text="Chunk 9"),
    ]
    tied_dual = reciprocal_rank_fusion(b_sym, s_sym, k=60)
    assert [h.chunk_id for h in tied_dual] == ["p4_c1", "p9_c0"]
    assert tied_dual[0].rrf_score == pytest.approx(tied_dual[1].rrf_score)

    # Original objects and dicts are untouched even if output metadata is mutated.
    tied_single[0].metadata["injected"] = "yes"
    assert bm25_tie == bm25_snapshot
    assert sem_tie == sem_snapshot
    assert "injected" not in sem_tie[0].metadata


def test_duplicate_chunk_ids_and_inconsistent_metadata_raise_error() -> None:
    """Rejects duplicate chunk IDs within one list and conflicting provenance across lists."""
    c1 = _bm25_hit(chunk_id="dup", rank=1)
    c2 = _bm25_hit(chunk_id="dup", rank=2)
    with pytest.raises(RRFFusionError, match="Duplicate chunk_id 'dup' in BM25"):
        reciprocal_rank_fusion([c1, c2], [])

    s1 = _semantic_hit(chunk_id="sdup")
    s2 = _semantic_hit(chunk_id="sdup")
    with pytest.raises(RRFFusionError, match="Duplicate chunk_id 'sdup' in Semantic"):
        reciprocal_rank_fusion([], [s1, s2])

    # Conflicting paper_id for matching chunk_id
    with pytest.raises(RRFFusionError, match="Inconsistent metadata.*paper_id"):
        reciprocal_rank_fusion(
            [_bm25_hit(chunk_id="shared", paper_id=1)],
            [_semantic_hit(chunk_id="shared", paper_id=99)],
        )

    # Conflicting text for matching chunk_id
    with pytest.raises(RRFFusionError, match="Inconsistent metadata.*text"):
        reciprocal_rank_fusion(
            [_bm25_hit(chunk_id="shared", text="Original A")],
            [_semantic_hit(chunk_id="shared", text="Completely Different B")],
        )

    # Conflicting title for matching chunk_id
    with pytest.raises(RRFFusionError, match="Inconsistent metadata.*title"):
        reciprocal_rank_fusion(
            [_bm25_hit(chunk_id="shared", title="Paper A")],
            [_semantic_hit(chunk_id="shared", title="Paper B")],
        )

    # Conflicting extra metadata dict key
    with pytest.raises(RRFFusionError, match="Inconsistent metadata dictionary"):
        reciprocal_rank_fusion(
            [_bm25_hit(chunk_id="shared", extra_meta={"chunk_version": "1.0"})],
            [_semantic_hit(chunk_id="shared", extra_meta={"chunk_version": "2.0"})],
        )


def test_invalid_parameters_ranks_inputs_and_non_finite_scores() -> None:
    """Validates k, top_k, list types, 1-based ranks, and finite numeric scores."""
    valid_b = [_bm25_hit(chunk_id="c1", rank=1)]
    valid_s = [_semantic_hit(chunk_id="c1")]

    for bad_k in (0, -10, True, "60", 1.5):
        with pytest.raises(RRFFusionError, match="k must be a positive integer"):
            reciprocal_rank_fusion(valid_b, valid_s, k=bad_k)  # type: ignore[arg-type]
        with pytest.raises(RRFFusionError, match="k must be a positive integer"):
            RRFFuser(k=bad_k)  # type: ignore[arg-type]

    for bad_top_k in (0, -1, True, "5", 2.5):
        with pytest.raises(RRFFusionError, match="top_k must be a positive integer"):
            reciprocal_rank_fusion(valid_b, valid_s, top_k=bad_top_k)  # type: ignore[arg-type]

    with pytest.raises(RRFFusionError, match="must be a sequence"):
        reciprocal_rank_fusion(None, valid_s)  # type: ignore[arg-type]
    with pytest.raises(RRFFusionError, match="must be a sequence"):
        reciprocal_rank_fusion(valid_b, "not-a-list")  # type: ignore[arg-type]

    # Invalid explicit rank (0 or out-of-position)
    with pytest.raises(RRFFusionError, match="rank"):
        reciprocal_rank_fusion([_bm25_hit(chunk_id="c1", rank=0)], [])
    with pytest.raises(RRFFusionError, match="rank mismatch"):
        reciprocal_rank_fusion([_bm25_hit(chunk_id="c1", rank=2)], [])

    # Non-finite BM25 and semantic scores
    with pytest.raises(RRFFusionError, match="must be finite"):
        reciprocal_rank_fusion([_bm25_hit(chunk_id="c1", rank=1, score=float("nan"))], [])
    with pytest.raises(RRFFusionError, match="must be finite"):
        reciprocal_rank_fusion([_bm25_hit(chunk_id="c1", rank=1, score=float("inf"))], [])
    with pytest.raises(RRFFusionError, match="must be finite"):
        reciprocal_rank_fusion([], [_semantic_hit(chunk_id="c1", similarity_score=float("nan"))])
    with pytest.raises(RRFFusionError, match="must be finite"):
        reciprocal_rank_fusion([], [_semantic_hit(chunk_id="c1", distance=float("inf"))])
