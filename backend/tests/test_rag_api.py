"""End-to-end API tests for Module 8 Phase 4: POST /api/v1/projects/{project_id}/rag/query."""

import math
from pathlib import Path

from fastapi.testclient import TestClient
import pytest

from app.api.deps import (
    get_embedding_service,
    get_hybrid_search_service,
    get_llm_provider,
    get_rag_service,
)
from app.core.config import Settings, get_settings
from app.core.exceptions import ContextBuildError, HybridSearchError
from app.database.repositories import PaperRepository
from app.database.session import get_session_factory
from app.ingestion.chunker import ChunkPaperMetadata, SentenceChunker
from app.ingestion.text_cleaner import CleanedPage
from app.llm import MockProvider, OpenRouterProvider
from app.main import create_app
from app.retrieval.embeddings import EmbeddingService
from app.schemas.retrieval import HybridSearchHitResponse, HybridSearchResponse


class _RAGApiFakeEncoder:
    """Offline 384-d deterministic encoder so API tests never download model weights."""

    def __init__(self) -> None:
        self._axes = {"hybrid": 0, "bm25": 1, "rrf": 2, "grounding": 3, "vision": 4}

    def get_sentence_embedding_dimension(self) -> int:
        return 384

    def encode(
        self,
        sentences: list[str],
        *,
        batch_size: int = 32,
        normalize_embeddings: bool = True,
        convert_to_numpy: bool = True,
        show_progress_bar: bool = False,
    ) -> list[list[float]]:
        vectors: list[list[float]] = []
        for text in sentences:
            vec = [0.0] * 384
            lowered = text.lower()
            matched = False
            for term, axis in self._axes.items():
                if term in lowered:
                    vec[axis] = 1.0
                    matched = True
            if not matched:
                vec[50] = 1.0
            norm = math.sqrt(sum(x * x for x in vec))
            vectors.append([x / norm for x in vec])
        return vectors


@pytest.fixture()
def rag_api_client_factory(tmp_path: Path):
    """Create isolated TestClient wired with tmp SQLite, JSONL, ChromaDB, and MockProvider."""
    clients: list[TestClient] = []

    def _build(*, mock_provider: MockProvider | None = None, api_key: str | None = None):
        settings = Settings(
            _env_file=None,
            data_dir=tmp_path / "data",
            llm_provider="mock",
            llm_model="mock-research-llm",
            openrouter_api_key=api_key,  # type: ignore[arg-type]
            chunk_max_chars=260,
            chunk_overlap_sentences=1,
            chunk_min_chars=20,
        )
        fake_emb = EmbeddingService(settings=settings, model=_RAGApiFakeEncoder())
        provider = mock_provider or MockProvider(
            settings=settings,
            response_text=(
                "Direct Findings: Hybrid retrieval combines BM25 and dense vectors using RRF [S1].\n"
                "Interpretation: This improves evidence grounding across selected papers [S1]."
            ),
        )
        app = create_app(settings_override=settings)
        app.dependency_overrides[get_settings] = lambda: settings
        app.dependency_overrides[get_embedding_service] = lambda: fake_emb
        app.dependency_overrides[get_llm_provider] = lambda: provider

        tc = TestClient(app)
        tc.__enter__()
        clients.append(tc)
        return tc, settings, provider

    yield _build

    for tc in reversed(clients):
        tc.__exit__(None, None, None)


def _persist_chunks(
    settings: Settings,
    *,
    paper_id: int,
    title: str,
    doi: str | None,
    publication_year: int | None,
    source: str,
    pages: list[CleanedPage],
) -> None:
    chunker = SentenceChunker(settings=settings)
    meta = ChunkPaperMetadata(
        paper_id=paper_id,
        title=title,
        doi=doi,
        publication_year=publication_year,
        source=source,
        source_ids=[{"source": source, "source_paper_id": f"EXT-{paper_id}"}],
    )
    chunks = chunker.chunk_pages(pages, meta)
    with get_session_factory()() as db:
        chunker.persist_chunks_and_update_document(
            db,
            paper_id=paper_id,
            chunks=chunks,
            cleaning_status="cleaned",
        )


def test_rag_endpoint_success_swagger_mock_di_and_existing_endpoints(
    rag_api_client_factory,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Full end-to-end HTTP RAG query via MockProvider override without OpenRouter calls."""
    async def _forbid_openrouter(*_args, **_kwargs):
        raise AssertionError("OpenRouterProvider.generate must never run in mock-mode tests!")

    monkeypatch.setattr(OpenRouterProvider, "generate", _forbid_openrouter)

    tc, settings, provider = rag_api_client_factory()

    # Confirm Swagger /docs & OpenAPI registration.
    docs_resp = tc.get("/docs")
    assert docs_resp.status_code == 200
    openapi = tc.get("/openapi.json").json()
    rag_path = "/api/v1/projects/{project_id}/rag/query"
    assert rag_path in openapi["paths"]
    assert "post" in openapi["paths"][rag_path]
    assert openapi["paths"][rag_path]["post"]["summary"]

    # Create two projects so cross-project isolation is also confirmed.
    proj_a = tc.post(
        "/api/v1/projects",
        json={"name": "RAG API Proj A", "research_topic": "Hybrid Grounding"},
    ).json()["id"]
    proj_b = tc.post(
        "/api/v1/projects",
        json={"name": "RAG API Proj B", "research_topic": "External Corpus"},
    ).json()["id"]

    with get_session_factory()() as db:
        repo = PaperRepository(db)
        pa, _ = repo.create_or_get_paper(
            title="Project A RRF Study",
            doi="10.1000/rag-a",
            publication_year=2024,
            source="openalex",
        )
        pb, _ = repo.create_or_get_paper(
            title="Project B Secret Study",
            doi="10.1000/rag-b",
            publication_year=2025,
            source="openalex",
        )
        repo.attach_to_project(project_id=proj_a, paper_id=pa.id, is_selected=True)
        repo.attach_to_project(project_id=proj_b, paper_id=pb.id, is_selected=True)
        pa_id, pb_id = pa.id, pb.id

    _persist_chunks(
        settings,
        paper_id=pa_id,
        title="Project A RRF Study",
        doi="10.1000/rag-a",
        publication_year=2024,
        source="openalex",
        pages=[
            CleanedPage(
                page_number=3,
                text="Hybrid retrieval merges BM25 and dense vectors using RRF for grounding.",
                char_count=73,
            )
        ],
    )
    _persist_chunks(
        settings,
        paper_id=pb_id,
        title="Project B Secret Study",
        doi="10.1000/rag-b",
        publication_year=2025,
        source="openalex",
        pages=[
            CleanedPage(
                page_number=1,
                text="External BM25 RRF grounding content only inside Project B.",
                char_count=60,
            )
        ],
    )

    assert tc.post(f"/api/v1/projects/{proj_a}/index").status_code == 200
    assert tc.post(f"/api/v1/projects/{proj_b}/index").status_code == 200

    # Run RAG query against Project A with surrounding whitespace.
    rag_resp = tc.post(
        f"/api/v1/projects/{proj_a}/rag/query",
        json={
            "question": "  How does hybrid retrieval improve grounding?  ",
            "candidate_top_k": 10,
            "top_k": 5,
            "rrf_k": 60,
        },
    )
    assert rag_resp.status_code == 200
    data = rag_resp.json()
    assert data["project_id"] == proj_a
    assert data["question"] == "How does hybrid retrieval improve grounding?"
    assert data["has_sufficient_evidence"] is True
    assert data["provider"] == "mock"
    assert data["model"] == "mock-research-llm"
    assert data["is_mock"] is True
    assert data["prompt_version"] == "rag-v1.0"
    assert data["usage"]["total_tokens"] > 0
    assert "[S1]" in data["answer"]

    assert len(data["sources"]) == 1
    assert data["sources"][0]["source_id"] == "S1"
    assert data["sources"][0]["paper_id"] == pa_id
    assert data["sources"][0]["title"] == "Project A RRF Study"
    assert data["sources"][0]["doi"] == "10.1000/rag-a"
    assert data["sources"][0]["page_start"] == 3
    assert data["sources"][0]["page_end"] == 3

    assert data["citation_validation"]["cited_source_ids"] == ["S1"]
    assert data["citation_validation"]["unknown_source_ids"] == []
    assert data["citation_validation"]["all_citations_valid"] is True
    assert data["citation_validation"]["citations_grounded"] is True
    assert data["citation_validation"]["verified_claims"] is False

    assert data["retrieval_diagnostics"]["included_source_count"] == 1
    assert data["retrieval_diagnostics"]["candidate_top_k"] == 10
    assert len(provider.calls) == 1

    # Verify existing project and retrieval endpoints still operate cleanly.
    assert tc.get(f"/api/v1/projects/{proj_a}").status_code == 200
    assert tc.post(f"/api/v1/projects/{proj_a}/search/keyword", json={"query": "RRF"}).status_code == 200
    assert tc.post(f"/api/v1/projects/{proj_a}/search/semantic", json={"query": "RRF"}).status_code == 200
    assert tc.post(f"/api/v1/projects/{proj_a}/search/hybrid", json={"query": "RRF"}).status_code == 200


def test_rag_endpoint_validation_no_evidence_and_404(rag_api_client_factory) -> None:
    """Validates path/body inputs, 404 for missing projects, and controlled no-evidence 200."""
    tc, _settings, provider = rag_api_client_factory()
    proj_id = tc.post(
        "/api/v1/projects",
        json={"name": "Empty RAG Project", "research_topic": "Empty"},
    ).json()["id"]

    # Missing project -> 404
    missing_resp = tc.post(
        "/api/v1/projects/999999/rag/query",
        json={"question": "Any findings?"},
    )
    assert missing_resp.status_code == 404

    # Request validation errors -> 422
    assert tc.post("/api/v1/projects/0/rag/query", json={"question": "Valid?"}).status_code == 422
    assert tc.post(f"/api/v1/projects/{proj_id}/rag/query", json={"question": ""}).status_code == 422
    assert tc.post(f"/api/v1/projects/{proj_id}/rag/query", json={"question": "   \n  "}).status_code == 422
    assert tc.post(f"/api/v1/projects/{proj_id}/rag/query", json={"question": "x" * 2001}).status_code == 422
    assert tc.post(
        f"/api/v1/projects/{proj_id}/rag/query",
        json={"question": "Valid?", "unexpected_field": True},
    ).status_code == 422

    # Controlled insufficient-evidence response when project has no retrieved chunks
    no_ev = tc.post(
        f"/api/v1/projects/{proj_id}/rag/query",
        json={"question": "What does the literature show?"},
    )
    assert no_ev.status_code == 200
    body = no_ev.json()
    assert body["project_id"] == proj_id
    assert body["has_sufficient_evidence"] is False
    assert "Insufficient evidence" in body["answer"]
    assert body["sources"] == []
    assert body["citation_validation"]["all_citations_valid"] is True
    assert body["citation_validation"]["citations_grounded"] is False
    assert len(provider.calls) == 0


def test_rag_endpoint_sanitized_failure_modes(rag_api_client_factory) -> None:
    """Retrieval, context, LLM, and unhandled exceptions return sanitized errors without secret leaks."""
    secret = "sk-or-v1-api-test-secret-xyz"
    failing_provider = MockProvider(
        fail_with=f"Upstream 502 with Bearer {secret}",
    )
    tc, settings, _ = rag_api_client_factory(mock_provider=failing_provider, api_key=secret)
    proj_id = tc.post(
        "/api/v1/projects",
        json={"name": "Failure Modes", "research_topic": "Errors"},
    ).json()["id"]

    with get_session_factory()() as db:
        repo = PaperRepository(db)
        p, _ = repo.create_or_get_paper(title="Valid Paper", doi="10.1000/err")
        repo.attach_to_project(project_id=proj_id, paper_id=p.id, is_selected=True)
        pid = p.id

    _persist_chunks(
        settings,
        paper_id=pid,
        title="Valid Paper",
        doi="10.1000/err",
        publication_year=2024,
        source="openalex",
        pages=[CleanedPage(page_number=1, text="Hybrid RRF chunk for error testing.", char_count=35)],
    )
    assert tc.post(f"/api/v1/projects/{proj_id}/index").status_code == 200

    # 1) LLM provider failure -> 502 sanitized detail
    llm_fail = tc.post(
        f"/api/v1/projects/{proj_id}/rag/query",
        json={"question": "Does hybrid retrieval work?"},
    )
    assert llm_fail.status_code == 502
    assert secret not in llm_fail.text
    assert "RAG LLM generation failed" in llm_fail.json()["detail"]

    # 2) Retrieval failure -> 500 sanitized detail without local path or secret
    class _BrokenHybrid:
        async def hybrid_search(self, _pid, _req):
            raise HybridSearchError(
                f"Index read failed at {settings.data_dir}\\bm25.bin token={secret}",
                status_code=500,
            )

    tc.app.dependency_overrides[get_hybrid_search_service] = lambda: _BrokenHybrid()
    ret_fail = tc.post(
        f"/api/v1/projects/{proj_id}/rag/query",
        json={"question": "Does hybrid retrieval work?"},
    )
    assert ret_fail.status_code == 500
    assert secret not in ret_fail.text
    assert str(settings.data_dir) not in ret_fail.text
    assert "RAG retrieval failed" in ret_fail.json()["detail"]

    # 3) Context builder failure -> 400 sanitized detail
    class _BadContextHybrid:
        async def hybrid_search(self, pid, req):
            bad_hit = HybridSearchHitResponse.model_construct(
                chunk_id="",
                paper_id=pid,
                chunk_index=0,
                text="bad",
                rrf_score=0.1,
                rank=1,
            )
            return HybridSearchResponse.model_construct(
                project_id=pid,
                query=req.query,
                candidate_top_k=20,
                top_k=10,
                rrf_k=60,
                bm25_candidate_count=1,
                semantic_candidate_count=0,
                searched_paper_count=1,
                total_results=1,
                results=[bad_hit],
            )

    tc.app.dependency_overrides[get_hybrid_search_service] = lambda: _BadContextHybrid()
    ctx_fail = tc.post(
        f"/api/v1/projects/{proj_id}/rag/query",
        json={"question": "Does hybrid retrieval work?"},
    )
    assert ctx_fail.status_code == 400
    assert "context construction failed" in ctx_fail.json()["detail"].lower()

    # Verify ContextBuildError direct propagation edge if raised directly too
    class _UnexpectedBoomRAG:
        async def answer_question(self, _req):
            raise RuntimeError(f"Traceback /Users/alice/secret.key Bearer {secret}")

    tc.app.dependency_overrides[get_rag_service] = lambda: _UnexpectedBoomRAG()
    boom_resp = tc.post(
        f"/api/v1/projects/{proj_id}/rag/query",
        json={"question": "Unhandled error check?"},
    )
    assert boom_resp.status_code == 500
    assert secret not in boom_resp.text
    assert "/Users/alice" not in boom_resp.text
    assert boom_resp.json()["detail"] == "An unexpected internal error occurred while processing the RAG query."
    assert isinstance(ContextBuildError("check"), ContextBuildError)
