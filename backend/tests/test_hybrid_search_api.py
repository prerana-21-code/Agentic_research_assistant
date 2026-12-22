"""End-to-end integration tests for Module 7 Phase 2 HybridSearchService and endpoint."""

import math
from pathlib import Path

from fastapi.testclient import TestClient
import pytest

from app.api.deps import (
    get_embedding_service,
    get_hybrid_search_service,
)
from app.core.config import Settings, get_settings
from app.core.exceptions import BM25Error, VectorStoreError
from app.database.repositories import PaperRepository
from app.database.session import get_session_factory
from app.ingestion.chunker import ChunkPaperMetadata, SentenceChunker
from app.ingestion.text_cleaner import CleanedPage
from app.main import create_app
from app.retrieval.embeddings import EmbeddingService
from app.retrieval.hybrid_search import HybridSearchService
from app.schemas.retrieval import (
    HybridSearchRequest,
    KeywordSearchRequest,
    KeywordSearchResponse,
    SemanticSearchRequest,
    SemanticSearchResponse,
)


class _HybridFakeEncoder:
    """Offline 384-d semantic encoder supporting distinct lexical vs dense-synonym axes."""

    def __init__(self) -> None:
        self._axes = {
            "sentiment": 0,
            "contextual": 0,  # Dense semantic synonym for sentiment
            "transformer": 1,
            "hybrid": 2,
            "bert": 3,
            "vision": 4,
        }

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
                vec[100] = 1.0
            norm = math.sqrt(sum(x * x for x in vec))
            vectors.append([x / norm for x in vec])
        return vectors


@pytest.fixture()
def hybrid_client_factory(tmp_path: Path):
    """Build an isolated TestClient wired with tmp SQLite, JSONL, ChromaDB, and fake embeddings."""
    clients: list[TestClient] = []

    def _build(*, default_top_k: int = 5):
        settings = Settings(
            data_dir=tmp_path / "data",
            chunk_max_chars=260,
            chunk_overlap_sentences=1,
            chunk_min_chars=20,
            retrieval_default_top_k=default_top_k,
            hybrid_default_candidate_top_k=20,
            hybrid_default_rrf_k=60,
        )
        fake_emb = EmbeddingService(settings=settings, model=_HybridFakeEncoder())
        app = create_app(settings_override=settings)
        app.dependency_overrides[get_settings] = lambda: settings
        app.dependency_overrides[get_embedding_service] = lambda: fake_emb

        tc = TestClient(app)
        tc.__enter__()
        clients.append(tc)
        return tc, settings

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
    """Create real JSONL chunks via SentenceChunker and update PaperDocument."""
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


def test_end_to_end_hybrid_merge_rrf_single_dual_and_existing_endpoints(hybrid_client_factory) -> None:
    """Fuses BM25 + Semantic concurrently via RRF while keeping keyword & semantic routes intact."""
    tc, settings = hybrid_client_factory(default_top_k=5)

    project_id = tc.post(
        "/api/v1/projects",
        json={"name": "Hybrid RRF Project", "research_topic": "BERT Sentiment Analysis"},
    ).json()["id"]

    with get_session_factory()() as db:
        repo = PaperRepository(db)
        p_both, _ = repo.create_or_get_paper(
            title="BERT Transformer Sentiment",
            doi="10.1000/both-1",
            publication_year=2024,
            source="openalex",
        )
        p_sem_only, _ = repo.create_or_get_paper(
            title="Dense Contextual Embeddings",
            doi="10.1000/sem-2",
            publication_year=2023,
            source="semantic_scholar",
        )
        p_bm25_only, _ = repo.create_or_get_paper(
            title="Exact Lexical Scoring",
            doi="10.1000/bm25-3",
            publication_year=2022,
            source="openalex",
        )
        for p in (p_both, p_sem_only, p_bm25_only):
            repo.attach_to_project(project_id=project_id, paper_id=p.id, is_selected=True)
        both_id, sem_id, bm25_id = p_both.id, p_sem_only.id, p_bm25_only.id

    _persist_chunks(
        settings,
        paper_id=both_id,
        title="BERT Transformer Sentiment",
        doi="10.1000/both-1",
        publication_year=2024,
        source="openalex",
        pages=[
            CleanedPage(
                page_number=2,
                text="BERT sentiment classification leverages transformer bidirectional encoding.",
                char_count=73,
            ),
        ],
    )
    _persist_chunks(
        settings,
        paper_id=sem_id,
        title="Dense Contextual Embeddings",
        doi="10.1000/sem-2",
        publication_year=2023,
        source="semantic_scholar",
        pages=[
            CleanedPage(
                page_number=4,
                text="Contextual representations capture nuanced affective polarity cleanly.",
                char_count=70,
            ),
        ],
    )
    _persist_chunks(
        settings,
        paper_id=bm25_id,
        title="Exact Lexical Scoring",
        doi="10.1000/bm25-3",
        publication_year=2022,
        source="openalex",
        pages=[
            CleanedPage(
                page_number=1,
                text="Baseline accuracy metrics reported across standard evaluation splits.",
                char_count=68,
            ),
        ],
    )

    # Index vectors into ChromaDB for semantic search.
    assert tc.post(f"/api/v1/projects/{project_id}/index").status_code == 200

    # Query "BERT sentiment accuracy":
    # - both_id matches BM25 ("bert", "sentiment") AND Semantic (axes 0 + 3)
    # - bm25_id matches BM25 ONLY ("accuracy")
    # - sem_id matches Semantic ONLY (axis 0 via "contextual", no BM25 literal overlap!)
    resp = tc.post(
        f"/api/v1/projects/{project_id}/search/hybrid",
        json={
            "query": "BERT sentiment accuracy",
            "candidate_top_k": 10,
            "top_k": 5,
            "rrf_k": 60,
        },
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["project_id"] == project_id
    assert body["query"] == "BERT sentiment accuracy"
    assert body["candidate_top_k"] == 10
    assert body["top_k"] == 5
    assert body["rrf_k"] == 60
    assert body["bm25_candidate_count"] == 2
    assert body["semantic_candidate_count"] == 3
    assert body["searched_paper_count"] == 3
    assert body["total_results"] == 3

    results = body["results"]
    assert results[0]["paper_id"] == both_id
    assert results[0]["rank"] == 1
    assert results[0]["bm25_rank"] == 1
    assert results[0]["semantic_rank"] == 1
    assert results[0]["bm25_score"] is not None
    assert results[0]["semantic_score"] is not None
    assert results[0]["rrf_score"] == pytest.approx((1.0 / 61.0) + (1.0 / 61.0))
    assert results[0]["page_start"] == 2
    assert results[0]["page_end"] == 2
    assert results[0]["title"] == "BERT Transformer Sentiment"
    assert results[0]["doi"] == "10.1000/both-1"

    by_pid = {item["paper_id"]: item for item in results}
    assert by_pid[bm25_id]["bm25_rank"] is not None
    assert by_pid[sem_id]["bm25_rank"] is None
    assert by_pid[sem_id]["semantic_rank"] is not None

    # Candidate top_k, final top_k, and custom rrf_k (k=10).
    custom_resp = tc.post(
        f"/api/v1/projects/{project_id}/search/hybrid",
        json={"query": "BERT sentiment accuracy", "candidate_top_k": 1, "top_k": 1, "rrf_k": 10},
    )
    assert custom_resp.status_code == 200
    custom = custom_resp.json()
    assert custom["bm25_candidate_count"] == 1
    assert custom["semantic_candidate_count"] == 1
    assert custom["total_results"] == 1
    assert custom["results"][0]["rrf_score"] == pytest.approx((1.0 / 11.0) + (1.0 / 11.0))

    # Existing keyword and semantic endpoints remain fully functional.
    assert tc.post(
        f"/api/v1/projects/{project_id}/search/keyword",
        json={"query": "BERT"},
    ).status_code == 200
    assert tc.post(
        f"/api/v1/projects/{project_id}/search/semantic",
        json={"query": "BERT"},
    ).status_code == 200


def test_empty_single_retriever_empty_both_project_isolation_and_deselection(hybrid_client_factory) -> None:
    """Handles empty BM25/Semantic lists cleanly, enforces project isolation & deselection."""
    tc, settings = hybrid_client_factory()

    proj_a = tc.post("/api/v1/projects", json={"name": "Proj A", "research_topic": "A"}).json()["id"]
    proj_b = tc.post("/api/v1/projects", json={"name": "Proj B", "research_topic": "B"}).json()["id"]

    with get_session_factory()() as db:
        repo = PaperRepository(db)
        pa, _ = repo.create_or_get_paper(title="A: Hybrid Paper", doi="10.1000/ha")
        pb, _ = repo.create_or_get_paper(title="B: External Paper", doi="10.1000/hb")
        repo.attach_to_project(project_id=proj_a, paper_id=pa.id, is_selected=True)
        repo.attach_to_project(project_id=proj_b, paper_id=pb.id, is_selected=True)
        pa_id, pb_id = pa.id, pb.id

    _persist_chunks(
        settings,
        paper_id=pa_id,
        title="A: Hybrid Paper",
        doi="10.1000/ha",
        publication_year=2024,
        source="openalex",
        pages=[CleanedPage(page_number=1, text="Contextual representations without literal keyword match.", char_count=58)],
    )
    _persist_chunks(
        settings,
        paper_id=pb_id,
        title="B: External Paper",
        doi="10.1000/hb",
        publication_year=2025,
        source="openalex",
        pages=[CleanedPage(page_number=1, text="Sentiment BERT transformer in Project B only.", char_count=45)],
    )

    # 1) Before indexing Chroma: Semantic returns 0 hits, BM25 returns pa_id -> valid BM25-only hybrid hits.
    bm25_only = tc.post(
        f"/api/v1/projects/{proj_a}/search/hybrid",
        json={"query": "representations"},
    ).json()
    assert bm25_only["bm25_candidate_count"] == 1
    assert bm25_only["semantic_candidate_count"] == 0
    assert bm25_only["total_results"] == 1
    assert bm25_only["results"][0]["semantic_rank"] is None

    # Index both projects into shared ChromaDB.
    assert tc.post(f"/api/v1/projects/{proj_a}/index").status_code == 200
    assert tc.post(f"/api/v1/projects/{proj_b}/index").status_code == 200

    # 2) Query "sentiment": BM25 returns 0 hits for proj_a, Semantic matches "contextual" -> valid Semantic-only hit!
    sem_only = tc.post(
        f"/api/v1/projects/{proj_a}/search/hybrid",
        json={"query": "sentiment"},
    ).json()
    assert sem_only["bm25_candidate_count"] == 0
    assert sem_only["semantic_candidate_count"] == 1
    assert sem_only["total_results"] == 1
    assert sem_only["results"][0]["paper_id"] == pa_id
    assert sem_only["results"][0]["bm25_rank"] is None
    assert sem_only["results"][0]["semantic_rank"] == 1

    # 3) Explicit paper_ids from Project B cannot leak into Project A -> both lists empty cleanly.
    cross_attempt = tc.post(
        f"/api/v1/projects/{proj_a}/search/hybrid",
        json={"query": "BERT sentiment", "paper_ids": [pb_id]},
    ).json()
    assert cross_attempt["bm25_candidate_count"] == 0
    assert cross_attempt["semantic_candidate_count"] == 0
    assert cross_attempt["total_results"] == 0

    # 4) Deselecting pa excludes it from BOTH BM25 and Semantic inside hybrid search.
    tc.patch(f"/api/v1/projects/{proj_a}/papers/{pa_id}", json={"is_selected": False})
    after_deselect = tc.post(
        f"/api/v1/projects/{proj_a}/search/hybrid",
        json={"query": "contextual representations"},
    ).json()
    assert after_deselect["total_results"] == 0
    assert after_deselect["searched_paper_count"] == 0


def test_fail_closed_retriever_errors_metadata_conflict_and_validation(hybrid_client_factory) -> None:
    """Enforces fail-closed policy when a retriever fails, catches RRF metadata conflicts, and validates inputs."""
    tc, settings = hybrid_client_factory()
    project_id = tc.post(
        "/api/v1/projects",
        json={"name": "Fail Closed Test", "research_topic": "Reliability"},
    ).json()["id"]

    with get_session_factory()() as db:
        repo = PaperRepository(db)
        paper, _ = repo.create_or_get_paper(title="Valid Paper", doi="10.1000/fc")
        repo.attach_to_project(project_id=project_id, paper_id=paper.id, is_selected=True)
        paper_id = paper.id

    _persist_chunks(
        settings,
        paper_id=paper_id,
        title="Valid Paper",
        doi="10.1000/fc",
        publication_year=2024,
        source="openalex",
        pages=[CleanedPage(page_number=1, text="BERT hybrid search vector chunk.", char_count=32)],
    )
    assert tc.post(f"/api/v1/projects/{project_id}/index").status_code == 200

    # Missing project -> 404.
    assert tc.post("/api/v1/projects/999999/search/hybrid", json={"query": "BERT"}).status_code == 404

    # Invalid request schemas -> 422.
    assert tc.post(f"/api/v1/projects/{project_id}/search/hybrid", json={"query": "   "}).status_code == 422
    assert tc.post(f"/api/v1/projects/{project_id}/search/hybrid", json={"query": "BERT", "candidate_top_k": 0}).status_code == 422
    assert tc.post(f"/api/v1/projects/{project_id}/search/hybrid", json={"query": "BERT", "top_k": 0}).status_code == 422
    assert tc.post(f"/api/v1/projects/{project_id}/search/hybrid", json={"query": "BERT", "rrf_k": 0}).status_code == 422

    # 1) Fail-closed policy when Semantic Search raises VectorStoreError while BM25 succeeds.
    class _BrokenSemantic:
        async def semantic_search(self, _pid, _req):
            raise VectorStoreError(f"ChromaDB locked at {settings.chroma_dir}")

    failing_sem_svc = HybridSearchService(
        settings=settings,
        bm25_service=tc.app.state.bm25_service,
        semantic_service=_BrokenSemantic(),  # type: ignore[arg-type]
    )
    tc.app.dependency_overrides[get_hybrid_search_service] = lambda: failing_sem_svc
    sem_fail_resp = tc.post(
        f"/api/v1/projects/{project_id}/search/hybrid",
        json={"query": "BERT"},
    )
    assert sem_fail_resp.status_code == 500
    assert "fail-closed" in sem_fail_resp.json()["detail"].lower()
    assert str(settings.data_dir) not in sem_fail_resp.text

    # 2) Fail-closed policy when BM25 raises BM25Error while Semantic succeeds.
    class _BrokenBM25:
        async def keyword_search(self, _pid, _req):
            raise BM25Error("BM25 corpus error")

    class _OkSemantic:
        async def semantic_search(self, pid, req):
            return SemanticSearchResponse(
                project_id=pid,
                query=req.query,
                top_k=req.top_k or 10,
                searched_paper_count=1,
                total_hits=0,
                hits=[],
            )

    failing_bm25_svc = HybridSearchService(
        settings=settings,
        bm25_service=_BrokenBM25(),  # type: ignore[arg-type]
        semantic_service=_OkSemantic(),  # type: ignore[arg-type]
    )
    tc.app.dependency_overrides[get_hybrid_search_service] = lambda: failing_bm25_svc
    bm25_fail_resp = tc.post(
        f"/api/v1/projects/{project_id}/search/hybrid",
        json={"query": "BERT"},
    )
    assert bm25_fail_resp.status_code == 500
    assert "bm25" in bm25_fail_resp.json()["detail"].lower()

    # 3) RRF metadata inconsistency between BM25 and Semantic -> 409 conflict error.
    tc.app.dependency_overrides.pop(get_hybrid_search_service, None)
    # Overwrite JSONL text on disk without re-indexing ChromaDB -> same chunk_id?
    # Note: deterministic chunk_id changes when text changes, so simulate stale drift with services returning conflicting text for identical chunk_id.
    class _DriftBM25:
        async def keyword_search(self, pid, req):
            from app.schemas.retrieval import KeywordSearchHitResponse
            return KeywordSearchResponse(
                project_id=pid,
                query=req.query,
                top_k=req.top_k or 10,
                searched_paper_count=1,
                total_results=1,
                results=[
                    KeywordSearchHitResponse(
                        chunk_id="same_id",
                        paper_id=1,
                        chunk_index=0,
                        text="Updated text in JSONL",
                        score=3.0,
                        rank=1,
                        page_start=1,
                        page_end=1,
                        title="Paper A",
                    )
                ],
            )

    class _DriftSemantic:
        async def semantic_search(self, pid, req):
            from app.schemas.retrieval import SemanticSearchHitResponse
            return SemanticSearchResponse(
                project_id=pid,
                query=req.query,
                top_k=req.top_k or 10,
                searched_paper_count=1,
                total_hits=1,
                hits=[
                    SemanticSearchHitResponse(
                        chunk_id="same_id",
                        paper_id=1,
                        chunk_index=0,
                        text="Stale text in ChromaDB",
                        similarity_score=0.9,
                        distance=0.1,
                        page_start=1,
                        page_end=1,
                        title="Paper A",
                    )
                ],
            )

    drift_svc = HybridSearchService(
        settings=settings,
        bm25_service=_DriftBM25(),  # type: ignore[arg-type]
        semantic_service=_DriftSemantic(),  # type: ignore[arg-type]
    )
    tc.app.dependency_overrides[get_hybrid_search_service] = lambda: drift_svc
    drift_resp = tc.post(
        f"/api/v1/projects/{project_id}/search/hybrid",
        json={"query": "BERT"},
    )
    assert drift_resp.status_code == 409
    assert "rrf fusion" in drift_resp.json()["detail"].lower()
