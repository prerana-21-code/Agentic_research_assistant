"""Module 8 Phase 3: Context Builder, Prompt Builder, and RAG orchestration service."""

from app.rag.context_builder import ContextBuilder
from app.rag.prompt_builder import DEFAULT_PROMPT_VERSION, PROMPT_TEMPLATES, PromptBuilder
from app.rag.rag_service import RAGService, validate_answer_citations
from app.rag.schemas import (
    CitationValidationSummary,
    ExcludedEvidenceRecord,
    PreparedContext,
    RAGQueryRequest,
    RAGRequest,
    RAGResponse,
    RAGRetrievalDiagnostics,
    RAGSourceRecord,
    RAGSourceReference,
)

__all__ = [
    "CitationValidationSummary",
    "ContextBuilder",
    "DEFAULT_PROMPT_VERSION",
    "ExcludedEvidenceRecord",
    "PROMPT_TEMPLATES",
    "PreparedContext",
    "PromptBuilder",
    "RAGQueryRequest",
    "RAGRequest",
    "RAGResponse",
    "RAGRetrievalDiagnostics",
    "RAGService",
    "RAGSourceRecord",
    "RAGSourceReference",
    "validate_answer_citations",
]
