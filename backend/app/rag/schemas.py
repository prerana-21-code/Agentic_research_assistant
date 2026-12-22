"""Pydantic schemas for RAG context building, prompt provenance, and orchestration responses."""

import math
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

from app.schemas.llm import LLMUsage

ExclusionReason = Literal[
    "duplicate_chunk_id",
    "max_sources_limit",
    "context_char_budget",
]


class RAGSourceRecord(BaseModel):
    """Structured evidence record preserving chunk text, identity, and hybrid provenance."""

    model_config = ConfigDict(extra="forbid")

    source_id: str = Field(..., min_length=2)
    chunk_id: str = Field(..., min_length=1)
    paper_id: int = Field(..., ge=1)
    chunk_index: int = Field(..., ge=0)
    rank: int = Field(..., ge=1)
    title: str | None = None
    doi: str | None = None
    publication_year: int | None = None
    source: str | None = None
    page_start: int | None = None
    page_end: int | None = None
    bm25_rank: int | None = None
    bm25_score: float | None = None
    semantic_rank: int | None = None
    semantic_score: float | None = None
    rrf_score: float
    matched_terms: list[str] = Field(default_factory=list)
    text: str = Field(..., min_length=1)
    original_char_count: int = Field(..., ge=1)
    included_char_count: int = Field(..., ge=1)
    is_truncated: bool = False


class ExcludedEvidenceRecord(BaseModel):
    """Audit record explaining why a retrieved candidate chunk was excluded from context."""

    model_config = ConfigDict(extra="forbid")

    chunk_id: str
    paper_id: int
    rank: int
    reason: ExclusionReason


class PreparedContext(BaseModel):
    """Deterministic evidence bundle built from hybrid retrieval hits."""

    model_config = ConfigDict(extra="forbid")

    sources: list[RAGSourceRecord] = Field(default_factory=list)
    source_map: dict[str, RAGSourceRecord] = Field(default_factory=dict)
    formatted_context: str = ""
    total_input_hits: int = Field(..., ge=0)
    included_source_count: int = Field(..., ge=0)
    excluded_sources: list[ExcludedEvidenceRecord] = Field(default_factory=list)
    duplicate_count: int = Field(default=0, ge=0)
    truncated_count: int = Field(default=0, ge=0)
    total_context_chars: int = Field(default=0, ge=0)
    max_context_chars: int = Field(..., ge=1)
    max_sources: int = Field(..., ge=1)


class RAGSourceReference(BaseModel):
    """Trusted source reference returned alongside a generated RAG answer."""

    model_config = ConfigDict(extra="forbid")

    source_id: str
    chunk_id: str
    paper_id: int
    chunk_index: int
    title: str | None = None
    doi: str | None = None
    publication_year: int | None = None
    page_start: int | None = None
    page_end: int | None = None
    retrieval_rank: int
    bm25_rank: int | None = None
    bm25_score: float | None = None
    semantic_rank: int | None = None
    semantic_score: float | None = None
    rrf_score: float
    is_truncated: bool = False


class CitationValidationSummary(BaseModel):
    """Deterministic check of [S#] source identifiers referenced in generated text."""

    model_config = ConfigDict(extra="forbid")

    cited_source_ids: list[str] = Field(default_factory=list)
    unknown_source_ids: list[str] = Field(default_factory=list)
    all_citations_valid: bool = True
    citations_grounded: bool = False
    verified_claims: bool = False


class RAGRetrievalDiagnostics(BaseModel):
    """Concise retrieval & context-assembly telemetry without exposing internals."""

    model_config = ConfigDict(extra="forbid")

    candidate_top_k: int = Field(..., ge=1)
    top_k: int = Field(..., ge=1)
    rrf_k: int = Field(..., ge=1)
    bm25_candidate_count: int = Field(default=0, ge=0)
    semantic_candidate_count: int = Field(default=0, ge=0)
    hybrid_result_count: int = Field(default=0, ge=0)
    searched_paper_count: int = Field(default=0, ge=0)
    included_source_count: int = Field(default=0, ge=0)
    excluded_source_count: int = Field(default=0, ge=0)
    duplicate_chunks_removed: int = Field(default=0, ge=0)
    truncated_source_count: int = Field(default=0, ge=0)
    context_char_count: int = Field(default=0, ge=0)
    excluded_sources: list[ExcludedEvidenceRecord] = Field(default_factory=list)


class RAGQueryRequest(BaseModel):
    """HTTP request body for project-scoped RAG question answering."""

    model_config = ConfigDict(
        extra="forbid",
        json_schema_extra={
            "examples": [
                {
                    "question": "How does hybrid retrieval improve academic literature grounding?",
                    "candidate_top_k": 20,
                    "top_k": 5,
                    "rrf_k": 60,
                }
            ]
        },
    )

    question: str = Field(..., min_length=1, max_length=2000)
    candidate_top_k: int | None = Field(default=None, ge=1, le=50)
    top_k: int | None = Field(default=None, ge=1, le=50)
    rrf_k: int | None = Field(default=None, ge=1, le=1000)
    paper_ids: list[int] | None = None
    model: str | None = Field(default=None, min_length=1, max_length=200)
    temperature: float | None = Field(default=None, ge=0.0, le=2.0)
    max_tokens: int | None = Field(default=None, ge=1, le=32768)
    max_context_chars: int | None = Field(default=None, ge=200, le=100_000)
    max_sources: int | None = Field(default=None, ge=1, le=50)

    @field_validator("question")
    @classmethod
    def validate_non_blank_question(cls, value: str) -> str:
        """Strip whitespace and reject blank research questions."""
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("Research question must not be blank.")
        return cleaned

    @field_validator("model")
    @classmethod
    def validate_optional_model(cls, value: str | None) -> str | None:
        if value is None:
            return None
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("model must not be empty.")
        return cleaned

    @field_validator("temperature", mode="before")
    @classmethod
    def reject_bool_or_non_finite_temperature(cls, value: object) -> object:
        if value is None:
            return None
        if isinstance(value, bool):
            raise ValueError("temperature must be a finite float, not bool.")
        if isinstance(value, (int, float)) and not math.isfinite(float(value)):
            raise ValueError("temperature must be finite.")
        return value

    @field_validator("max_tokens", "candidate_top_k", "top_k", "rrf_k", "max_context_chars", "max_sources", mode="before")
    @classmethod
    def reject_bool_ints(cls, value: object) -> object:
        if value is None:
            return None
        if isinstance(value, bool):
            raise ValueError("Integer parameter must not be a boolean.")
        return value

    def to_rag_request(self, project_id: int) -> "RAGRequest":
        """Bind a validated path project_id into an internal RAGRequest."""
        return RAGRequest(project_id=project_id, **self.model_dump())


class RAGRequest(RAGQueryRequest):
    """Input request for internal RAG orchestration over a project's selected papers."""

    project_id: int = Field(..., ge=1)


class RAGResponse(BaseModel):
    """Structured source-grounded RAG output preserving trusted citations and telemetry."""

    model_config = ConfigDict(extra="forbid")

    project_id: int
    question: str
    answer: str
    has_sufficient_evidence: bool
    sources: list[RAGSourceReference] = Field(default_factory=list)
    citation_validation: CitationValidationSummary
    retrieval_diagnostics: RAGRetrievalDiagnostics
    provider: str
    model: str
    is_mock: bool
    usage: LLMUsage | None = None
    prompt_version: str
