"""FastAPI application entry point and factory."""

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from app.api.routes import health, papers, projects, rag, reports, retrieval, synthesis, workflows
from app.core.config import Settings, get_settings
from app.core.exceptions import AppError
from app.core.logging import get_logger, setup_logging
from app.database.session import init_db
from app.retrieval.bm25_project_service import ProjectBM25Service
from app.retrieval.embeddings import EmbeddingService
from app.retrieval.vector_store import ChromaVectorStore


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    """Manage application startup and shutdown lifecycle events."""
    settings: Settings = app.state.settings
    logger = get_logger(__name__)
    logger.info(
        "Starting %s v%s (%s)",
        settings.app_name,
        settings.app_version,
        settings.environment,
    )
    init_db(database_url=settings.database_url)
    yield
    vector_store: ChromaVectorStore | None = getattr(app.state, "vector_store", None)
    if vector_store is not None:
        vector_store.close()
    bm25_service: ProjectBM25Service | None = getattr(app.state, "bm25_service", None)
    if bm25_service is not None:
        bm25_service.clear_cache()
    logger.info("Shutting down %s", settings.app_name)


def create_app(settings_override: Settings | None = None) -> FastAPI:
    """Create and configure the FastAPI application instance."""
    settings = settings_override or get_settings()
    setup_logging(settings.log_level, log_dir=settings.logs_dir)

    application = FastAPI(
        title=settings.app_name,
        version=settings.app_version,
        debug=settings.debug,
        lifespan=lifespan,
    )
    application.state.settings = settings
    application.state.embedding_service = EmbeddingService(settings=settings)
    application.state.vector_store = ChromaVectorStore(settings=settings)
    application.state.bm25_service = ProjectBM25Service(settings=settings)

    @application.exception_handler(AppError)
    def handle_app_error(_request: Request, exc: AppError) -> JSONResponse:
        return JSONResponse(
            status_code=exc.status_code,
            content={"detail": exc.message},
        )

    application.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_origins,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    application.include_router(health.router)
    application.include_router(projects.router)
    application.include_router(papers.router)
    application.include_router(reports.router)
    application.include_router(retrieval.router)
    application.include_router(rag.router)
    application.include_router(workflows.router)
    application.include_router(synthesis.router)

    return application


app = create_app()
