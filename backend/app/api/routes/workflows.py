"""Public FastAPI routes for executing, inspecting, listing, and deleting multi-agent workflows."""

from fastapi import APIRouter, Depends, Path, Query, Response, status
from starlette.concurrency import run_in_threadpool

from app.agents import (
    MultiAgentWorkflowRequest,
    ResearchOrchestrator,
    ResearchWorkflowResult,
    sanitize_workflow_error,
)
from app.api.deps import get_research_orchestrator, get_workflow_repo
from app.core.config import Settings, get_settings
from app.core.exceptions import (
    AppError,
    NotFoundError,
    WorkflowConfigurationError,
    WorkflowError,
)
from app.core.logging import get_logger
from app.database.models import WorkflowRun
from app.database.repositories import WorkflowRepository
from app.schemas.workflow import (
    WorkflowErrorResponse,
    WorkflowRunDetailResponse,
    WorkflowRunExecuteResponse,
    WorkflowRunListResponse,
    WorkflowRunSummaryResponse,
)

logger = get_logger(__name__)

router = APIRouter(prefix="/api/v1", tags=["Workflows"])


def _persist_success_sync(
    *,
    orchestrator: ResearchOrchestrator,
    project_id: int,
    result: ResearchWorkflowResult,
    settings: Settings,
) -> WorkflowRun:
    """Persist a workflow result inside a dedicated short-lived SQLite session."""
    session_factory = orchestrator._session_factory_provider()
    with session_factory() as db:
        repo = WorkflowRepository(db)
        return repo.create_from_result(
            project_id=project_id,
            result=result,
            provider=orchestrator.llm_provider.provider_name,
            model=orchestrator.llm_provider.default_model,
            is_mock=(orchestrator.llm_provider.provider_name == "mock"),
            settings=settings,
        )


def _persist_failure_sync(
    *,
    orchestrator: ResearchOrchestrator,
    project_id: int,
    query_focus: str,
    safe_error_message: str,
    settings: Settings,
    diagnostics_json: dict | None = None,
    selected_paper_count: int = 0,
) -> None:
    """Best-effort short-lived audit persistence when an orchestration run fails mid-flight."""
    session_factory = orchestrator._session_factory_provider()
    provider_name = orchestrator.llm_provider.provider_name
    model_name = orchestrator.llm_provider.default_model
    if isinstance(diagnostics_json, dict) and diagnostics_json.get("model"):
        model_name = str(diagnostics_json["model"])
    with session_factory() as db:
        repo = WorkflowRepository(db)
        try:
            repo.create_failed_run(
                project_id=project_id,
                query_focus=query_focus,
                provider=provider_name,
                model=model_name,
                is_mock=(provider_name == "mock"),
                selected_paper_count=selected_paper_count,
                diagnostics_json=diagnostics_json,
                error_message=safe_error_message,
                settings=settings,
            )
        except NotFoundError:
            pass


@router.post(
    "/projects/{project_id}/workflows",
    response_model=WorkflowRunExecuteResponse,
    status_code=status.HTTP_201_CREATED,
    summary="Execute and persist a multi-agent research workflow",
    responses={
        400: {"model": WorkflowErrorResponse, "description": "Invalid workflow configuration or resource limit exceeded."},
        404: {"model": WorkflowErrorResponse, "description": "ResearchProject not found."},
        422: {"description": "Request path or body validation failed."},
        502: {"model": WorkflowErrorResponse, "description": "Critical LLM or agent execution failure."},
        504: {"model": WorkflowErrorResponse, "description": "Workflow exceeded timeout budget."},
    },
)
async def execute_project_workflow(
    payload: MultiAgentWorkflowRequest,
    project_id: int = Path(..., ge=1, description="Positive ID of the target ResearchProject."),
    orchestrator: ResearchOrchestrator = Depends(get_research_orchestrator),
    settings: Settings = Depends(get_settings),
) -> WorkflowRunExecuteResponse:
    """Run ResearchOrchestrator without holding a DB session open during LLM calls, then persist."""
    try:
        result = await orchestrator.run(project_id, payload)
    except (NotFoundError, WorkflowConfigurationError) as exc:
        raise type(exc)(sanitize_workflow_error(exc.message, settings)) from exc
    except AppError as exc:
        safe_msg = sanitize_workflow_error(exc.message, settings)
        failure_diagnostics = exc.diagnostics if isinstance(exc.diagnostics, dict) else None
        selected_paper_count = 0
        if failure_diagnostics:
            selected_ids = failure_diagnostics.get("selected_paper_ids")
            if isinstance(selected_ids, list):
                selected_paper_count = len(selected_ids)
        await run_in_threadpool(
            _persist_failure_sync,
            orchestrator=orchestrator,
            project_id=project_id,
            query_focus=payload.research_goal,
            safe_error_message=safe_msg,
            diagnostics_json=failure_diagnostics,
            selected_paper_count=selected_paper_count,
            settings=settings,
        )
        raise AppError(
            safe_msg,
            status_code=exc.status_code,
            diagnostics=failure_diagnostics,
        ) from exc
    except Exception as exc:
        logger.exception(
            "Unhandled error in POST /api/v1/projects/%d/workflows (%s)",
            project_id,
            type(exc).__name__,
        )
        safe_msg = "An unexpected internal error occurred while executing the workflow."
        await run_in_threadpool(
            _persist_failure_sync,
            orchestrator=orchestrator,
            project_id=project_id,
            query_focus=payload.research_goal,
            safe_error_message=safe_msg,
            settings=settings,
        )
        raise WorkflowError(safe_msg, status_code=500) from exc

    persisted = await run_in_threadpool(
        _persist_success_sync,
        orchestrator=orchestrator,
        project_id=project_id,
        result=result,
        settings=settings,
    )
    sanitized_result = ResearchWorkflowResult.model_validate(persisted.result_json)
    return WorkflowRunExecuteResponse(
        workflow_id=persisted.id,
        project_id=persisted.project_id,
        status=sanitized_result.status,
        created_at=persisted.created_at,
        result=sanitized_result,
    )


@router.get(
    "/projects/{project_id}/workflows",
    response_model=WorkflowRunListResponse,
    summary="List persisted workflow runs for a research project",
    responses={
        404: {"model": WorkflowErrorResponse, "description": "ResearchProject not found."},
    },
)
def list_project_workflows(
    project_id: int = Path(..., ge=1),
    skip: int = Query(default=0, ge=0),
    limit: int = Query(default=20, ge=1, le=100),
    repo: WorkflowRepository = Depends(get_workflow_repo),
) -> WorkflowRunListResponse:
    """List paginated WorkflowRun summaries for a ResearchProject newest-first."""
    records, total = repo.list_by_project(project_id, skip=skip, limit=limit)
    return WorkflowRunListResponse(
        project_id=project_id,
        total=total,
        skip=skip,
        limit=limit,
        items=[WorkflowRunSummaryResponse.from_orm_record(rec) for rec in records],
    )


@router.get(
    "/workflows/{workflow_id}",
    response_model=WorkflowRunDetailResponse,
    summary="Retrieve a persisted workflow run and diagnostics",
    responses={
        404: {"model": WorkflowErrorResponse, "description": "WorkflowRun not found."},
    },
)
def get_workflow_run(
    workflow_id: int = Path(..., ge=1),
    repo: WorkflowRepository = Depends(get_workflow_repo),
) -> WorkflowRunDetailResponse:
    """Return a single persisted WorkflowRun with result payload and diagnostics."""
    record = repo.get_by_id(workflow_id)
    return WorkflowRunDetailResponse.from_orm_record(record)


@router.delete(
    "/workflows/{workflow_id}",
    status_code=status.HTTP_204_NO_CONTENT,
    summary="Delete a persisted workflow run record",
    responses={
        404: {"model": WorkflowErrorResponse, "description": "WorkflowRun not found."},
    },
)
def delete_workflow_run(
    workflow_id: int = Path(..., ge=1),
    repo: WorkflowRepository = Depends(get_workflow_repo),
) -> Response:
    """Delete only the WorkflowRun database row; projects, papers, PDFs, and vectors remain intact."""
    repo.delete_record(workflow_id)
    return Response(status_code=status.HTTP_204_NO_CONTENT)
