"""Shared FastAPI dependency providers."""

from fastapi import Depends, Request
from sqlalchemy.orm import Session

from app.agents import ResearchOrchestrator
from app.collectors.service import PaperCollectionService
from app.core.config import Settings, get_settings
from app.database.repositories import (
    PaperRepository,
    ProjectRepository,
    ReportRepository,
    ResearchResultRepository,
    WorkflowRepository,
)
from app.database.session import get_db
from app.ingestion.service import PaperIngestionService
from app.llm import BaseLLMProvider, create_llm_provider
from app.rag import RAGService
from app.retrieval.bm25_project_service import ProjectBM25Service
from app.retrieval.embeddings import EmbeddingService
from app.retrieval.hybrid_search import HybridSearchService
from app.retrieval.service import VectorIndexingService
from app.retrieval.vector_store import ChromaVectorStore
from app.synthesis import ResearchSynthesisService


def get_project_repo(db: Session = Depends(get_db)) -> ProjectRepository:
    """Provide a ProjectRepository bound to the current request session."""
    return ProjectRepository(db)


def get_paper_repo(db: Session = Depends(get_db)) -> PaperRepository:
    """Provide a PaperRepository bound to the current request session."""
    return PaperRepository(db)


def get_report_repo(db: Session = Depends(get_db)) -> ReportRepository:
    """Provide a ReportRepository bound to the current request session."""
    return ReportRepository(db)


def get_workflow_repo(db: Session = Depends(get_db)) -> WorkflowRepository:
    """Provide a WorkflowRepository bound to the current request session."""
    return WorkflowRepository(db)


def get_research_result_repo(db: Session = Depends(get_db)) -> ResearchResultRepository:
    """Provide a ResearchResultRepository bound to the current request session."""
    return ResearchResultRepository(db)


def get_paper_collection_service(
    settings: Settings = Depends(get_settings),
) -> PaperCollectionService:
    """Provide a PaperCollectionService configured from application settings."""
    return PaperCollectionService(settings=settings)


def get_paper_ingestion_service(
    settings: Settings = Depends(get_settings),
) -> PaperIngestionService:
    """Provide a PaperIngestionService configured from application settings."""
    return PaperIngestionService(settings=settings)


def get_embedding_service(request: Request) -> EmbeddingService:
    """Provide the app-scoped lazy EmbeddingService."""
    return request.app.state.embedding_service


def get_vector_store(request: Request) -> ChromaVectorStore:
    """Provide the app-scoped lazy ChromaVectorStore."""
    return request.app.state.vector_store


def get_vector_indexing_service(
    settings: Settings = Depends(get_settings),
    embedding_service: EmbeddingService = Depends(get_embedding_service),
    vector_store: ChromaVectorStore = Depends(get_vector_store),
) -> VectorIndexingService:
    """Provide a VectorIndexingService wired to lazy app-scoped ML/vector stores."""
    return VectorIndexingService(
        settings=settings,
        embedding_service=embedding_service,
        vector_store=vector_store,
    )


def get_project_bm25_service(request: Request) -> ProjectBM25Service:
    """Provide the app-scoped ProjectBM25Service managing bounded project BM25 indexes."""
    return request.app.state.bm25_service


def get_hybrid_search_service(
    settings: Settings = Depends(get_settings),
    bm25_service: ProjectBM25Service = Depends(get_project_bm25_service),
    semantic_service: VectorIndexingService = Depends(get_vector_indexing_service),
) -> HybridSearchService:
    """Provide a HybridSearchService composed from project BM25 and semantic services."""
    return HybridSearchService(
        settings=settings,
        bm25_service=bm25_service,
        semantic_service=semantic_service,
    )


def get_llm_provider(
    settings: Settings = Depends(get_settings),
) -> BaseLLMProvider:
    """Provide the configured LLM provider via factory (MockProvider in Phase 1)."""
    return create_llm_provider(settings=settings)


def get_rag_service(
    settings: Settings = Depends(get_settings),
    hybrid_search_service: HybridSearchService = Depends(get_hybrid_search_service),
    llm_provider: BaseLLMProvider = Depends(get_llm_provider),
) -> RAGService:
    """Provide an internal RAGService composed from hybrid search and LLM provider."""
    return RAGService(
        settings=settings,
        hybrid_search_service=hybrid_search_service,
        llm_provider=llm_provider,
    )


def get_research_orchestrator(
    settings: Settings = Depends(get_settings),
    hybrid_search_service: HybridSearchService = Depends(get_hybrid_search_service),
    llm_provider: BaseLLMProvider = Depends(get_llm_provider),
) -> ResearchOrchestrator:
    """Provide a ResearchOrchestrator wired to app retrieval services and configured LLM provider."""
    return ResearchOrchestrator(
        settings=settings,
        llm_provider=llm_provider,
        hybrid_search_service=hybrid_search_service,
    )


def get_research_synthesis_service(
    settings: Settings = Depends(get_settings),
    hybrid_search_service: HybridSearchService = Depends(get_hybrid_search_service),
    llm_provider: BaseLLMProvider = Depends(get_llm_provider),
) -> ResearchSynthesisService:
    """Provide a V1.0 ResearchSynthesisService wired to hybrid search and configured LLM provider."""
    return ResearchSynthesisService(
        settings=settings,
        llm_provider=llm_provider,
        hybrid_search_service=hybrid_search_service,
    )
