"""API routes for the globally shared Paper catalog."""

from fastapi import APIRouter, Depends, Query, status

from app.api.deps import get_paper_collection_service, get_paper_repo
from app.collectors.service import PaperCollectionService
from app.database.repositories import PaperRepository
from app.schemas.collector import PaperSearchRequest, PaperSearchResponse
from app.schemas.paper import PaperCreate, PaperListResponse, PaperResponse

router = APIRouter(prefix="/api/v1/papers", tags=["Papers"])


@router.post(
    "/search",
    response_model=PaperSearchResponse,
    summary="Stateless preview search across OpenAlex and Semantic Scholar",
)
async def search_papers(
    payload: PaperSearchRequest,
    service: PaperCollectionService = Depends(get_paper_collection_service),
) -> PaperSearchResponse:
    """Search external academic APIs without modifying the SQLite database."""
    return await service.search_preview(payload)


@router.post(
    "",
    response_model=PaperResponse,
    status_code=status.HTTP_201_CREATED,
    summary="Register or retrieve a paper in the global catalog",
)
def create_or_get_paper(
    payload: PaperCreate,
    repo: PaperRepository = Depends(get_paper_repo),
) -> PaperResponse:
    """Store a paper (normalizing DOI) or return an existing DOI/source-ID match."""
    paper, _created = repo.create_or_get_paper(**payload.model_dump())
    return PaperResponse.model_validate(paper)


@router.get(
    "",
    response_model=PaperListResponse,
    summary="List papers in the global catalog",
)
def list_papers(
    query: str | None = Query(default=None, description="Optional title filter"),
    skip: int = Query(default=0, ge=0),
    limit: int = Query(default=50, ge=1, le=200),
    repo: PaperRepository = Depends(get_paper_repo),
) -> PaperListResponse:
    """List globally stored papers with optional normalized-title filtering."""
    items, total = repo.list_papers(query=query, skip=skip, limit=limit)
    return PaperListResponse(
        items=[PaperResponse.model_validate(item) for item in items],
        total=total,
    )


@router.get(
    "/{paper_id}",
    response_model=PaperResponse,
    summary="Get paper details",
)
def get_paper(
    paper_id: int,
    repo: PaperRepository = Depends(get_paper_repo),
) -> PaperResponse:
    """Retrieve a Paper record by its database ID."""
    paper = repo.get_by_id(paper_id)
    return PaperResponse.model_validate(paper)
