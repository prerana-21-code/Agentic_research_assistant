"""API routes for ResearchProject CRUD, SearchHistory, Paper Selection, and Reports."""

from fastapi import APIRouter, Body, Depends, HTTPException, Query, Response, status

from app.api.deps import (
    get_paper_collection_service,
    get_paper_ingestion_service,
    get_paper_repo,
    get_project_repo,
    get_report_repo,
)
from app.collectors.service import PaperCollectionService
from app.database.repositories import (
    PaperRepository,
    ProjectRepository,
    ReportRepository,
)
from app.ingestion.service import PaperIngestionService
from app.schemas.collector import PaperCollectResponse, ProjectCollectRequest
from app.schemas.ingestion import (
    ChunkListResponse,
    PaperDocumentResponse,
    PaperIngestRequest,
    PaperIngestResponse,
    ProjectIngestResponse,
)
from app.schemas.paper import (
    ProjectPaperAttach,
    ProjectPaperResponse,
    ProjectPaperSelectionUpdate,
)
from app.schemas.project import (
    ProjectCreate,
    ProjectDetailResponse,
    ProjectListResponse,
    ProjectResponse,
    ProjectUpdate,
    SearchHistoryCreate,
    SearchHistoryResponse,
)
from app.schemas.report import ReportCreate, ReportResponse

router = APIRouter(prefix="/api/v1/projects", tags=["Projects"])


@router.post(
    "",
    response_model=ProjectResponse,
    status_code=status.HTTP_201_CREATED,
    summary="Create a research project",
)
def create_project(
    payload: ProjectCreate,
    repo: ProjectRepository = Depends(get_project_repo),
) -> ProjectResponse:
    """Create and persist a new ResearchProject."""
    project = repo.create(**payload.model_dump())
    return ProjectResponse.model_validate(project)


@router.get(
    "",
    response_model=ProjectListResponse,
    summary="List research projects",
)
def list_projects(
    skip: int = Query(default=0, ge=0),
    limit: int = Query(default=50, ge=1, le=200),
    repo: ProjectRepository = Depends(get_project_repo),
) -> ProjectListResponse:
    """Return paginated research projects ordered from newest to oldest."""
    items, total = repo.list_projects(skip=skip, limit=limit)
    return ProjectListResponse(
        items=[ProjectResponse.model_validate(item) for item in items],
        total=total,
    )


@router.get(
    "/{project_id}",
    response_model=ProjectDetailResponse,
    summary="Get research project details",
)
def get_project(
    project_id: int,
    repo: ProjectRepository = Depends(get_project_repo),
) -> ProjectDetailResponse:
    """Return a single ResearchProject along with paper, search, and report counts."""
    project = repo.get_by_id(project_id)
    counts = repo.get_counts(project_id)
    base = ProjectResponse.model_validate(project)
    return ProjectDetailResponse(**base.model_dump(), **counts)


@router.patch(
    "/{project_id}",
    response_model=ProjectResponse,
    summary="Update a research project",
)
def update_project(
    project_id: int,
    payload: ProjectUpdate,
    repo: ProjectRepository = Depends(get_project_repo),
) -> ProjectResponse:
    """Apply partial updates to an existing ResearchProject."""
    updates = payload.model_dump(exclude_unset=True)
    if updates:
        existing = repo.get_by_id(project_id)
        effective_from = updates.get("year_from", existing.year_from)
        effective_to = updates.get("year_to", existing.year_to)
        if (
            effective_from is not None
            and effective_to is not None
            and effective_from > effective_to
        ):
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                detail="year_from must be less than or equal to year_to.",
            )
    updated = repo.update(project_id, updates)
    return ProjectResponse.model_validate(updated)


@router.delete(
    "/{project_id}",
    status_code=status.HTTP_204_NO_CONTENT,
    summary="Delete a research project",
)
def delete_project(
    project_id: int,
    repo: ProjectRepository = Depends(get_project_repo),
) -> Response:
    """Delete a project and its project-scoped records while keeping shared papers."""
    repo.delete(project_id)
    return Response(status_code=status.HTTP_204_NO_CONTENT)


@router.post(
    "/{project_id}/search-history",
    response_model=SearchHistoryResponse,
    status_code=status.HTTP_201_CREATED,
    summary="Record project search history",
)
def create_search_history(
    project_id: int,
    payload: SearchHistoryCreate,
    repo: ProjectRepository = Depends(get_project_repo),
) -> SearchHistoryResponse:
    """Store a search query execution entry under a ResearchProject."""
    entry = repo.add_search_history(project_id=project_id, **payload.model_dump())
    return SearchHistoryResponse.model_validate(entry)


@router.get(
    "/{project_id}/search-history",
    response_model=list[SearchHistoryResponse],
    summary="List project search history",
)
def list_search_history(
    project_id: int,
    skip: int = Query(default=0, ge=0),
    limit: int = Query(default=50, ge=1, le=200),
    repo: ProjectRepository = Depends(get_project_repo),
) -> list[SearchHistoryResponse]:
    """Retrieve search history records for a ResearchProject."""
    entries = repo.list_search_history(project_id, skip=skip, limit=limit)
    return [SearchHistoryResponse.model_validate(entry) for entry in entries]


@router.post(
    "/{project_id}/papers",
    response_model=ProjectPaperResponse,
    status_code=status.HTTP_201_CREATED,
    summary="Associate a paper with a project",
)
def attach_paper_to_project(
    project_id: int,
    payload: ProjectPaperAttach,
    repo: PaperRepository = Depends(get_paper_repo),
) -> ProjectPaperResponse:
    """Link an existing Paper from the global catalog to a ResearchProject."""
    link = repo.attach_to_project(
        project_id=project_id,
        paper_id=payload.paper_id,
        is_selected=payload.is_selected,
        notes=payload.notes,
    )
    loaded = repo.get_project_paper(project_id, link.paper_id)
    return ProjectPaperResponse.model_validate(loaded)


@router.get(
    "/{project_id}/papers",
    response_model=list[ProjectPaperResponse],
    summary="List papers associated with a project",
)
def list_project_papers(
    project_id: int,
    selected_only: bool = Query(default=False),
    repo: PaperRepository = Depends(get_paper_repo),
) -> list[ProjectPaperResponse]:
    """List project papers, optionally filtering to only is_selected=True."""
    links = repo.list_project_papers(project_id, selected_only=selected_only)
    return [ProjectPaperResponse.model_validate(link) for link in links]


@router.patch(
    "/{project_id}/papers/{paper_id}",
    response_model=ProjectPaperResponse,
    summary="Select, deselect, or annotate a project paper",
)
def update_project_paper_selection(
    project_id: int,
    paper_id: int,
    payload: ProjectPaperSelectionUpdate,
    repo: PaperRepository = Depends(get_paper_repo),
) -> ProjectPaperResponse:
    """Update is_selected (False to deselect, True to select) or notes."""
    updates = payload.model_dump(exclude_unset=True)
    updated = repo.update_selection(
        project_id=project_id,
        paper_id=paper_id,
        is_selected=updates.get("is_selected"),
        notes=updates.get("notes"),
        update_notes="notes" in updates,
    )
    loaded = repo.get_project_paper(project_id, updated.paper_id)
    return ProjectPaperResponse.model_validate(loaded)


@router.delete(
    "/{project_id}/papers/{paper_id}",
    status_code=status.HTTP_204_NO_CONTENT,
    summary="Remove a paper association from a project",
)
def remove_paper_from_project(
    project_id: int,
    paper_id: int,
    repo: PaperRepository = Depends(get_paper_repo),
) -> Response:
    """Delete only the SelectedPaper association; preserves the global Paper record."""
    repo.unlink_from_project(project_id, paper_id)
    return Response(status_code=status.HTTP_204_NO_CONTENT)


@router.post(
    "/{project_id}/reports",
    response_model=ReportResponse,
    status_code=status.HTTP_201_CREATED,
    summary="Create a report metadata record for a project",
)
def create_project_report(
    project_id: int,
    payload: ReportCreate,
    repo: ReportRepository = Depends(get_report_repo),
) -> ReportResponse:
    """Persist report metadata under a ResearchProject (PDF generation is Module 9)."""
    report = repo.create(project_id=project_id, **payload.model_dump())
    return ReportResponse.model_validate(report)


@router.get(
    "/{project_id}/reports",
    response_model=list[ReportResponse],
    summary="List report metadata records for a project",
)
def list_project_reports(
    project_id: int,
    repo: ReportRepository = Depends(get_report_repo),
) -> list[ReportResponse]:
    """Return report metadata records belonging to a ResearchProject."""
    reports = repo.list_by_project(project_id)
    return [ReportResponse.model_validate(report) for report in reports]


@router.post(
    "/{project_id}/collect",
    response_model=PaperCollectResponse,
    summary="Collect academic papers for a research project",
)
async def collect_project_papers(
    project_id: int,
    payload: ProjectCollectRequest = Body(default_factory=ProjectCollectRequest),
    service: PaperCollectionService = Depends(get_paper_collection_service),
) -> PaperCollectResponse:
    """Fetch papers from OpenAlex/Semantic Scholar, deduplicate, and save to project."""
    return await service.collect_for_project(project_id=project_id, request=payload)


@router.post(
    "/{project_id}/ingest",
    response_model=ProjectIngestResponse,
    summary="Ingest all selected papers for a research project",
)
async def ingest_project_selected_papers(
    project_id: int,
    payload: PaperIngestRequest = Body(default_factory=PaperIngestRequest),
    service: PaperIngestionService = Depends(get_paper_ingestion_service),
) -> ProjectIngestResponse:
    """Download, extract, clean, and chunk all selected papers, isolating per-paper failures."""
    return await service.ingest_project_selected_papers(
        project_id=project_id,
        force_redownload=payload.force_redownload,
        force_reprocess=payload.force_reprocess,
    )


@router.post(
    "/{project_id}/papers/{paper_id}/ingest",
    response_model=PaperIngestResponse,
    summary="Ingest a single selected paper for a research project",
)
async def ingest_project_paper(
    project_id: int,
    paper_id: int,
    payload: PaperIngestRequest = Body(default_factory=PaperIngestRequest),
    service: PaperIngestionService = Depends(get_paper_ingestion_service),
) -> PaperIngestResponse:
    """Run PDF download, PyMuPDF extraction, text cleaning, and sentence chunking."""
    return await service.ingest_paper(
        project_id=project_id,
        paper_id=paper_id,
        force_redownload=payload.force_redownload,
        force_reprocess=payload.force_reprocess,
    )


@router.get(
    "/{project_id}/papers/{paper_id}/document",
    response_model=PaperDocumentResponse,
    summary="Get document ingestion status for a project paper",
)
async def get_project_paper_document(
    project_id: int,
    paper_id: int,
    service: PaperIngestionService = Depends(get_paper_ingestion_service),
) -> PaperDocumentResponse:
    """Return download, extraction, cleaning, and chunking statuses for a project paper."""
    return await service.get_document_status(project_id=project_id, paper_id=paper_id)


@router.get(
    "/{project_id}/papers/{paper_id}/chunks",
    response_model=ChunkListResponse,
    summary="List processed text chunks for a project paper",
)
async def list_project_paper_chunks(
    project_id: int,
    paper_id: int,
    skip: int = Query(default=0, ge=0),
    limit: int = Query(default=50, ge=1, le=200),
    service: PaperIngestionService = Depends(get_paper_ingestion_service),
) -> ChunkListResponse:
    """Return paginated sentence-aware chunks with page ranges and paper metadata."""
    return await service.get_paper_chunks(
        project_id=project_id,
        paper_id=paper_id,
        skip=skip,
        limit=limit,
    )
