"""API routes for Module 5 project vector indexing, index status, and semantic search."""

from fastapi import APIRouter, Body, Depends

from app.api.deps import (
    get_hybrid_search_service,
    get_project_bm25_service,
    get_vector_indexing_service,
)
from app.retrieval.bm25_project_service import ProjectBM25Service
from app.retrieval.hybrid_search import HybridSearchService
from app.retrieval.service import VectorIndexingService
from app.schemas.retrieval import (
    HybridSearchRequest,
    HybridSearchResponse,
    KeywordSearchRequest,
    KeywordSearchResponse,
    PaperIndexStatusResponse,
    ProjectIndexRequest,
    ProjectIndexResponse,
    ProjectIndexStatusResponse,
    SemanticSearchRequest,
    SemanticSearchResponse,
)

router = APIRouter(prefix="/api/v1/projects", tags=["Retrieval"])


@router.post(
    "/{project_id}/index",
    response_model=ProjectIndexResponse,
    summary="Embed and index selected papers for a research project",
)
async def index_project_papers(
    project_id: int,
    payload: ProjectIndexRequest = Body(default_factory=ProjectIndexRequest),
    service: VectorIndexingService = Depends(get_vector_indexing_service),
) -> ProjectIndexResponse:
    """Embed JSONL chunks for selected papers and upsert vectors into ChromaDB."""
    return await service.index_project_papers(
        project_id=project_id,
        force_reindex=payload.force_reindex,
    )


@router.get(
    "/{project_id}/index-status",
    response_model=ProjectIndexStatusResponse,
    summary="Get vector indexing status for a research project",
)
async def get_project_index_status(
    project_id: int,
    service: VectorIndexingService = Depends(get_vector_indexing_service),
) -> ProjectIndexStatusResponse:
    """Return aggregate and per-paper vector indexing statuses for a project."""
    return await service.get_project_index_status(project_id=project_id)


@router.get(
    "/{project_id}/papers/{paper_id}/index-status",
    response_model=PaperIndexStatusResponse,
    summary="Get vector indexing status for an individual project paper",
)
async def get_project_paper_index_status(
    project_id: int,
    paper_id: int,
    service: VectorIndexingService = Depends(get_vector_indexing_service),
) -> PaperIndexStatusResponse:
    """Return ChromaDB vector indexing state for one paper associated with a project."""
    return await service.get_paper_index_status(
        project_id=project_id,
        paper_id=paper_id,
    )


@router.post(
    "/{project_id}/search/semantic",
    response_model=SemanticSearchResponse,
    summary="Run cosine semantic search across selected project papers",
)
async def semantic_search_project(
    project_id: int,
    payload: SemanticSearchRequest,
    service: VectorIndexingService = Depends(get_vector_indexing_service),
) -> SemanticSearchResponse:
    """Search ChromaDB vectors scoped strictly to a project's selected papers."""
    return await service.semantic_search(project_id=project_id, request=payload)


@router.post(
    "/{project_id}/search/keyword",
    response_model=KeywordSearchResponse,
    summary="Run BM25 keyword search across selected project papers",
)
async def keyword_search_project(
    project_id: int,
    payload: KeywordSearchRequest,
    service: ProjectBM25Service = Depends(get_project_bm25_service),
) -> KeywordSearchResponse:
    """Search BM25 lexical index built from JSONL chunks of selected project papers."""
    return await service.keyword_search(project_id=project_id, request=payload)


@router.post(
    "/{project_id}/search/hybrid",
    response_model=HybridSearchResponse,
    summary="Run hybrid BM25 + Semantic search fused via Reciprocal Rank Fusion",
)
async def hybrid_search_project(
    project_id: int,
    payload: HybridSearchRequest,
    service: HybridSearchService = Depends(get_hybrid_search_service),
) -> HybridSearchResponse:
    """Execute concurrent project-scoped BM25 and semantic retrieval and fuse with RRF."""
    return await service.hybrid_search(project_id=project_id, request=payload)
