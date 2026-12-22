"""Pydantic schemas for Module 5 vector indexing, index status, and semantic search."""

from datetime import datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

IndexOutcomeStatus = Literal["indexed", "skipped_no_chunks", "failed"]


class PaperVectorIndexResponse(BaseModel):
    """Serialized PaperVectorIndex record tracking ChromaDB synchronization state."""

    model_config = ConfigDict(from_attributes=True)

    id: int
    paper_id: int
    embedding_status: str
    indexed_chunk_count: int
    embedding_model: str | None = None
    indexed_at: datetime | None = None
    error_message: str | None = None
    created_at: datetime
    updated_at: datetime


class ProjectIndexRequest(BaseModel):
    """Optional options controlling project vector indexing."""

    force_reindex: bool = Field(
        default=False,
        description="Re-embed and overwrite vectors even if matching chunks are already indexed.",
    )


class PaperIndexItemResult(BaseModel):
    """Indexing outcome for a single selected paper inside a project batch."""

    project_id: int
    paper_id: int
    status: IndexOutcomeStatus
    reused_existing_index: bool = False
    upserted_count: int = 0
    deleted_obsolete_count: int = 0
    vector_index: PaperVectorIndexResponse


class ProjectIndexResponse(BaseModel):
    """Summary and per-paper outcomes from project vector indexing."""

    project_id: int
    embedding_model: str
    total_selected: int
    indexed_count: int
    skipped_no_chunks_count: int
    failed_count: int
    results: list[PaperIndexItemResult] = Field(default_factory=list)


class ProjectPaperIndexStatusItem(BaseModel):
    """Combined SQLite document chunking and vector indexing status for a project paper."""

    paper_id: int
    title: str
    is_selected: bool
    chunking_status: str | None = None
    chunk_count: int = 0
    embedding_status: str
    indexed_chunk_count: int = 0
    embedding_model: str | None = None
    indexed_at: datetime | None = None
    error_message: str | None = None


class ProjectIndexStatusResponse(BaseModel):
    """Aggregate vector indexing status across all papers associated with a project."""

    project_id: int
    total_papers: int
    selected_papers: int
    indexed_papers: int
    pending_papers: int
    skipped_no_chunks_papers: int
    failed_papers: int
    papers: list[ProjectPaperIndexStatusItem] = Field(default_factory=list)


class PaperIndexStatusResponse(BaseModel):
    """Vector indexing status for an individual paper within a project."""

    project_id: int
    paper_id: int
    is_selected: bool
    chunking_status: str | None = None
    chunk_count: int = 0
    embedding_status: str
    vector_index: PaperVectorIndexResponse | None = None


class SemanticSearchRequest(BaseModel):
    """Natural-language semantic search request scoped to a ResearchProject."""

    query: str = Field(..., min_length=1, max_length=2000)
    top_k: int | None = Field(default=None, ge=1, le=50)
    paper_ids: list[int] | None = Field(
        default=None,
        description="Optional subset of paper IDs; always intersected with the project's selected papers.",
    )
    publication_year: int | None = Field(default=None, ge=1500, le=2100)

    @field_validator("query")
    @classmethod
    def validate_non_empty_query(cls, value: str) -> str:
        """Strip whitespace and reject blank search queries."""
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("Search query must not be blank.")
        return cleaned


class SemanticSearchHitResponse(BaseModel):
    """Single semantic search hit with similarity score, text, and chunk provenance."""

    chunk_id: str
    paper_id: int
    chunk_index: int
    text: str
    similarity_score: float
    distance: float
    page_start: int | None = None
    page_end: int | None = None
    title: str | None = None
    doi: str | None = None
    publication_year: int | None = None
    source: str | None = None
    metadata: dict[str, str | int | float | bool] = Field(default_factory=dict)


class SemanticSearchResponse(BaseModel):
    """Ranked semantic search hits scoped strictly to a project's selected papers."""

    project_id: int
    query: str
    top_k: int
    searched_paper_count: int
    total_hits: int
    hits: list[SemanticSearchHitResponse] = Field(default_factory=list)


class KeywordSearchRequest(BaseModel):
    """Natural-language/keyword BM25 search request scoped to a ResearchProject."""

    query: str = Field(..., min_length=1, max_length=2000)
    top_k: int | None = Field(default=None, ge=1, le=50)
    paper_ids: list[int] | None = Field(
        default=None,
        description="Optional subset of paper IDs; always intersected with the project's selected papers.",
    )

    @field_validator("query")
    @classmethod
    def validate_non_empty_query(cls, value: str) -> str:
        """Strip whitespace and reject blank keyword queries."""
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("Search query must not be blank.")
        return cleaned


class KeywordSearchHitResponse(BaseModel):
    """Single BM25 keyword search hit with unbounded BM25 score and chunk provenance."""

    chunk_id: str
    paper_id: int
    chunk_index: int
    text: str
    score: float
    rank: int
    page_start: int
    page_end: int
    title: str
    doi: str | None = None
    publication_year: int | None = None
    source: str | None = None
    matched_terms: list[str] = Field(default_factory=list)
    metadata: dict[str, str | int | float | bool] = Field(default_factory=dict)


class KeywordSearchResponse(BaseModel):
    """Ranked BM25 keyword search results scoped strictly to a project's selected papers."""

    project_id: int
    query: str
    top_k: int
    searched_paper_count: int
    total_results: int
    results: list[KeywordSearchHitResponse] = Field(default_factory=list)


class HybridSearchRequest(BaseModel):
    """Hybrid BM25 + Semantic search request fused via Reciprocal Rank Fusion."""

    query: str = Field(..., min_length=1, max_length=2000)
    candidate_top_k: int | None = Field(
        default=None,
        ge=1,
        le=50,
        description="Maximum candidates requested from each retriever (BM25 and semantic).",
    )
    top_k: int | None = Field(
        default=None,
        ge=1,
        le=50,
        description="Final number of RRF-ranked hybrid results to return.",
    )
    rrf_k: int | None = Field(
        default=None,
        ge=1,
        le=1000,
        description="Reciprocal Rank Fusion smoothing constant k (defaults to 60).",
    )
    paper_ids: list[int] | None = Field(
        default=None,
        description="Optional subset of paper IDs; always intersected with the project's selected papers.",
    )

    @field_validator("query")
    @classmethod
    def validate_non_empty_query(cls, value: str) -> str:
        """Strip whitespace and reject blank hybrid search queries."""
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("Search query must not be blank.")
        return cleaned


class HybridSearchHitResponse(BaseModel):
    """Single hybrid result merging BM25 lexical and ChromaDB semantic provenance."""

    chunk_id: str
    paper_id: int
    chunk_index: int
    text: str
    page_start: int | None = None
    page_end: int | None = None
    title: str | None = None
    doi: str | None = None
    publication_year: int | None = None
    source: str | None = None
    bm25_rank: int | None = None
    bm25_score: float | None = None
    semantic_rank: int | None = None
    semantic_score: float | None = None
    rrf_score: float
    rank: int
    matched_terms: list[str] = Field(default_factory=list)
    metadata: dict[str, str | int | float | bool] = Field(default_factory=dict)


class HybridSearchResponse(BaseModel):
    """Ranked hybrid search results fused via Reciprocal Rank Fusion."""

    project_id: int
    query: str
    candidate_top_k: int
    top_k: int
    rrf_k: int
    bm25_candidate_count: int
    semantic_candidate_count: int
    searched_paper_count: int
    total_results: int
    results: list[HybridSearchHitResponse] = Field(default_factory=list)
