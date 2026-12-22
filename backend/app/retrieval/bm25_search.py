"""Keyword search service scoring queries against a prepared BM25Index."""

from collections.abc import Sequence
from dataclasses import dataclass
import math
from typing import Any

from app.core.config import Settings, get_settings
from app.core.exceptions import BM25Error
from app.ingestion.chunker import ChunkRecord
from app.retrieval.bm25_index import BM25Index
from app.retrieval.bm25_tokenizer import BM25Tokenizer


@dataclass(frozen=True)
class BM25SearchHit:
    """Ranked BM25 keyword search result retaining original ChunkRecord metadata.

    Note: `score` is an unbounded BM25Okapi lexical relevance score, not a probability.
    """

    chunk_id: str
    paper_id: int
    chunk_index: int
    text: str
    score: float
    rank: int
    page_start: int
    page_end: int
    title: str
    doi: str | None
    publication_year: int | None
    source: str | None
    matched_terms: tuple[str, ...]
    metadata: dict[str, Any]


def _chunk_metadata_dict(chunk: ChunkRecord) -> dict[str, Any]:
    """Build a non-mutating scalar metadata dictionary preserving ChunkRecord provenance."""
    meta: dict[str, Any] = {
        "paper_id": chunk.paper_id,
        "chunk_index": chunk.chunk_index,
        "page_start": chunk.page_start,
        "page_end": chunk.page_end,
        "char_count": chunk.char_count,
        "word_count": chunk.word_count,
        "chunk_version": chunk.chunk_version,
        "title": chunk.title,
    }
    if chunk.doi is not None:
        meta["doi"] = chunk.doi
    if chunk.publication_year is not None:
        meta["publication_year"] = chunk.publication_year
    if chunk.source is not None:
        meta["source"] = chunk.source
    return meta


class BM25SearchService:
    """Stateless lexical keyword search over a prepared BM25Index."""

    def __init__(
        self,
        settings: Settings | None = None,
        *,
        tokenizer: BM25Tokenizer | None = None,
    ) -> None:
        self.settings = settings or get_settings()
        self._tokenizer_override = tokenizer

    def search(
        self,
        query: str,
        index: BM25Index,
        *,
        top_k: int | None = None,
        paper_ids: Sequence[int] | None = None,
    ) -> list[BM25SearchHit]:
        """Score and return top-k matching chunks from `index` in descending relevance order."""
        if not isinstance(index, BM25Index):
            raise BM25Error(
                f"BM25SearchService.search expects a BM25Index, got {type(index).__name__}."
            )
        if not isinstance(query, str):
            raise BM25Error(
                f"BM25 search query must be a string, got {type(query).__name__}."
            )

        resolved_top_k = (
            top_k if top_k is not None else self.settings.retrieval_default_top_k
        )
        if (
            isinstance(resolved_top_k, bool)
            or not isinstance(resolved_top_k, int)
            or resolved_top_k < 1
        ):
            raise BM25Error("top_k must be a positive integer.")

        if index.is_empty or not query.strip():
            return []

        allowed_papers: set[int] | None = None
        if paper_ids is not None:
            allowed_papers = {int(pid) for pid in paper_ids}
            if not allowed_papers:
                return []

        tokenizer = self._tokenizer_override or index.tokenizer
        try:
            query_tokens = tokenizer.tokenize(query)
        except BM25Error:
            raise
        except Exception as exc:
            raise BM25Error(f"Query tokenization failed: {exc}") from exc

        if not query_tokens:
            return []

        assert index.bm25 is not None
        try:
            raw_scores = index.bm25.get_scores(query_tokens)
        except Exception as exc:
            raise BM25Error(f"BM25 scoring failed: {exc}") from exc

        unique_query_terms = list(dict.fromkeys(query_tokens))
        scored_candidates: list[tuple[float, int, ChunkRecord]] = []

        for corpus_pos, raw_score in enumerate(raw_scores):
            score = float(raw_score)
            if not math.isfinite(score):
                raise BM25Error(
                    f"BM25 produced non-finite score ({raw_score}) at corpus index {corpus_pos}."
                )
            if score <= 0.0:
                continue

            chunk = index.chunks[corpus_pos]
            if allowed_papers is not None and chunk.paper_id not in allowed_papers:
                continue

            scored_candidates.append((score, corpus_pos, chunk))

        if not scored_candidates:
            return []

        # Sort by descending BM25 score, breaking any ties deterministically.
        scored_candidates.sort(
            key=lambda item: (
                -item[0],
                item[2].paper_id,
                item[2].chunk_index,
                item[2].chunk_id,
                item[1],
            )
        )

        hits: list[BM25SearchHit] = []
        for rank, (score, corpus_pos, chunk) in enumerate(
            scored_candidates[:resolved_top_k], start=1
        ):
            doc_term_set = set(index.tokenized_corpus[corpus_pos])
            matched = tuple(term for term in unique_query_terms if term in doc_term_set)
            hits.append(
                BM25SearchHit(
                    chunk_id=chunk.chunk_id,
                    paper_id=chunk.paper_id,
                    chunk_index=chunk.chunk_index,
                    text=chunk.text,
                    score=score,
                    rank=rank,
                    page_start=chunk.page_start,
                    page_end=chunk.page_end,
                    title=chunk.title,
                    doi=chunk.doi,
                    publication_year=chunk.publication_year,
                    source=chunk.source,
                    matched_terms=matched,
                    metadata=_chunk_metadata_dict(chunk),
                )
            )
        return hits
