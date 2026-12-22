"""Public API routes for Retrieval-Augmented Generation (RAG) question answering."""

from fastapi import APIRouter, Depends, Path
from pydantic import BaseModel

from app.api.deps import get_rag_service
from app.core.exceptions import AppError, RAGError
from app.core.logging import get_logger
from app.rag import RAGQueryRequest, RAGResponse, RAGService

logger = get_logger(__name__)


class RAGErrorResponse(BaseModel):
    """Standardized error payload returned when RAG processing fails."""

    detail: str


router = APIRouter(prefix="/api/v1/projects", tags=["RAG"])


@router.post(
    "/{project_id}/rag/query",
    response_model=RAGResponse,
    summary="Answer a research question using project-scoped hybrid RAG",
    description=(
        "Retrieves evidence across the project's currently selected papers using hybrid BM25 + "
        "ChromaDB semantic search fused with Reciprocal Rank Fusion, builds a bounded source-mapped "
        "context, and generates a cited answer via the configured LLM provider. Returns a controlled "
        "insufficient-evidence response (`has_sufficient_evidence=false`) when no relevant chunks exist."
    ),
    responses={
        400: {"model": RAGErrorResponse, "description": "Invalid context construction or provider configuration."},
        404: {"model": RAGErrorResponse, "description": "Research project was not found."},
        422: {"description": "Request path or body validation failed."},
        500: {"model": RAGErrorResponse, "description": "Retrieval or unexpected internal server failure."},
        502: {"model": RAGErrorResponse, "description": "External or configured LLM provider failed."},
    },
)
async def query_project_rag(
    payload: RAGQueryRequest,
    project_id: int = Path(..., ge=1, description="Positive identifier of the target ResearchProject."),
    rag_service: RAGService = Depends(get_rag_service),
) -> RAGResponse:
    """Run project-scoped hybrid RAG synthesis and return source-grounded response."""
    rag_request = payload.to_rag_request(project_id)
    try:
        return await rag_service.answer_question(rag_request)
    except AppError:
        raise
    except Exception as exc:
        logger.exception(
            "Unhandled error in POST /api/v1/projects/%d/rag/query (%s)",
            project_id,
            type(exc).__name__,
        )
        raise RAGError(
            "An unexpected internal error occurred while processing the RAG query.",
            status_code=500,
        ) from exc
