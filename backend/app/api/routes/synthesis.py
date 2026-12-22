"""Public FastAPI routes for Version 1.0 RAG-powered direct research synthesis."""

from fastapi import APIRouter, Depends, Path, Query, Response, status

from app.api.deps import get_research_result_repo, get_research_synthesis_service
from app.core.exceptions import AppError, ResearchSynthesisError
from app.core.logging import get_logger
from app.database.repositories import ResearchResultRepository
from app.synthesis import (
    ResearchAnalysisDetailResponse,
    ResearchAnalysisErrorResponse,
    ResearchAnalysisExecuteResponse,
    ResearchAnalysisListResponse,
    ResearchAnalysisRequest,
    ResearchAnalysisSummaryResponse,
    ResearchSynthesisService,
)

logger = get_logger(__name__)

router = APIRouter(prefix="/api/v1", tags=["Research Synthesis"])


@router.post(
    "/projects/{project_id}/research-analysis",
    response_model=ResearchAnalysisExecuteResponse,
    status_code=status.HTTP_201_CREATED,
    summary="Execute and persist a V1.0 RAG-powered research synthesis",
    responses={
        400: {"model": ResearchAnalysisErrorResponse, "description": "Invalid synthesis parameters or resource limit exceeded."},
        404: {"model": ResearchAnalysisErrorResponse, "description": "ResearchProject was not found."},
        422: {"description": "Request path or body validation failed."},
        502: {"model": ResearchAnalysisErrorResponse, "description": "LLM generation or structured JSON output failed."},
        504: {"model": ResearchAnalysisErrorResponse, "description": "Synthesis LLM request timed out."},
    },
)
async def execute_project_research_analysis(
    payload: ResearchAnalysisRequest,
    project_id: int = Path(..., ge=1, description="Positive ID of the target ResearchProject."),
    synthesis_service: ResearchSynthesisService = Depends(get_research_synthesis_service),
) -> ResearchAnalysisExecuteResponse:
    """Run direct RAG + LLM research synthesis over selected project papers and persist results."""
    try:
        return await synthesis_service.execute_analysis(project_id, payload)
    except AppError:
        raise
    except Exception as exc:
        logger.exception(
            "Unhandled error in POST /api/v1/projects/%d/research-analysis (%s)",
            project_id,
            type(exc).__name__,
        )
        raise ResearchSynthesisError(
            "An unexpected internal error occurred while executing research analysis.",
            status_code=500,
        ) from exc


@router.get(
    "/projects/{project_id}/research-analyses",
    response_model=ResearchAnalysisListResponse,
    summary="List persisted V1.0 research synthesis runs for a project",
    responses={
        404: {"model": ResearchAnalysisErrorResponse, "description": "ResearchProject not found."},
    },
)
def list_project_research_analyses(
    project_id: int = Path(..., ge=1),
    skip: int = Query(default=0, ge=0),
    limit: int = Query(default=20, ge=1, le=100),
    repo: ResearchResultRepository = Depends(get_research_result_repo),
) -> ResearchAnalysisListResponse:
    """List paginated ResearchAnalysisRun summaries for a ResearchProject newest-first."""
    records, total = repo.list_by_project(project_id, skip=skip, limit=limit)
    return ResearchAnalysisListResponse(
        project_id=project_id,
        total=total,
        skip=skip,
        limit=limit,
        items=[ResearchAnalysisSummaryResponse.from_orm_record(rec) for rec in records],
    )


@router.get(
    "/research-analyses/{analysis_id}",
    response_model=ResearchAnalysisDetailResponse,
    summary="Retrieve a persisted V1.0 research synthesis run and diagnostics",
    responses={
        404: {"model": ResearchAnalysisErrorResponse, "description": "ResearchAnalysisRun not found."},
    },
)
def get_research_analysis(
    analysis_id: int = Path(..., ge=1),
    repo: ResearchResultRepository = Depends(get_research_result_repo),
) -> ResearchAnalysisDetailResponse:
    """Return a single persisted ResearchAnalysisRun with complete synthesis output."""
    record = repo.get_by_id(analysis_id)
    return ResearchAnalysisDetailResponse.from_orm_record(record)


@router.delete(
    "/research-analyses/{analysis_id}",
    status_code=status.HTTP_204_NO_CONTENT,
    summary="Delete a persisted V1.0 research synthesis record",
    responses={
        404: {"model": ResearchAnalysisErrorResponse, "description": "ResearchAnalysisRun not found."},
    },
)
def delete_research_analysis(
    analysis_id: int = Path(..., ge=1),
    repo: ResearchResultRepository = Depends(get_research_result_repo),
) -> Response:
    """Delete only the ResearchAnalysisRun database row; projects, papers, PDFs, and vectors remain intact."""
    repo.delete_record(analysis_id)
    return Response(status_code=status.HTTP_204_NO_CONTENT)
