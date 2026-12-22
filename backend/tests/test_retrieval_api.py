"""End-to-end integration tests for Module 5 Phase 3 VectorIndexingService and APIs."""

import math
from pathlib import Path
from typing import Any

from fastapi.testclient import TestClient
import pytest

from app.api.deps import get_embedding_service
from app.core.config import Settings, get_settings
from app.database.repositories import DocumentRepository, PaperRepository, ProjectRepository
from app.database.session import get_session_factory
from app.ingestion.chunker import ChunkPaperMetadata, SentenceChunker
from app.ingestion.text_cleaner import CleanedPage
from app.main import create_app
from app.retrieval.embeddings import EmbeddingService


class _KeywordFakeEncoder:
    """Deterministic offline 384-d semantic test double with optional failure injection."""

    def __init__(self, *, fail_on_substring: str | None = None) -> None:
        self.fail_on_substring = fail_on_substring
        self.calls: list[list[str]] = []
        self._topic_axes = {
            "fusion": 0,
            "bm25": 1,
            "reciprocal": 2,
            "chromadb": 3,
            "attention": 4,
            "transformer": 5,
            "convolution": 6,
            "vision": 7,
            "citation": 8,
            "svm": 9,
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
        self.calls.append(list(sentences))
        vectors: list[list[float]] = []
        for text in sentences:
            if self.fail_on_substring and self.fail_on_substring in text:
                raise RuntimeError(f"Simulated inference crash at C:\\secret\\weights.bin")
            vec = [0.0] * 384
            lowered = text.lower()
            matched = False
            for keyword, axis in self._topic_axes.items():
                if keyword in lowered:
                    vec[axis] = 1.0
                    matched = True
            if not matched:
                vec[50] = 1.0
            norm = math.sqrt(sum(x * x for x in vec))
            vectors.append([x / norm for x in vec])
        return vectors


@pytest.fixture()
def retrieval_client_factory(tmp_path: Path):
    """Build an isolated TestClient wired to tmp SQLite, tmp ChromaDB, and fake embeddings."""
    clients: list[TestClient] = []

    def _build(*, encoder: _KeywordFakeEncoder | None = None):
        settings = Settings(
            data_dir=tmp_path / "data",
            chunk_max_chars=240,
            chunk_overlap_sentences=1,
            chunk_min_chars=20,
            retrieval_default_top_k=5,
        )
        fake_encoder = encoder or _KeywordFakeEncoder()
        embedding_service = EmbeddingService(settings=settings, model=fake_encoder)

        app = create_app(settings_override=settings)
        app.dependency_overrides[get_settings] = lambda: settings
        app.dependency_overrides[get_embedding_service] = lambda: embedding_service

        tc = TestClient(app)
        tc.__enter__()
        clients.append(tc)
        return tc, settings, fake_encoder

    yield _build

    for tc in reversed(clients):
        tc.__exit__(None, None, None)


def _persist_paper_chunks(
    settings: Settings,
    *,
    paper_id: int,
    title: str,
    doi: str | None,
    publication_year: int | None,
    source: str,
    pages: list[CleanedPage],
) -> int:
    """Create real JSONL chunks via Module 4 SentenceChunker and update PaperDocument."""
    chunker = SentenceChunker(settings=settings)
    metadata = ChunkPaperMetadata(
        paper_id=paper_id,
        title=title,
        doi=doi,
        publication_year=publication_year,
        source=source,
        source_ids=[{"source": source, "source_paper_id": f"EXT-{paper_id}"}],
    )
    chunks = chunker.chunk_pages(pages, metadata)
    with get_session_factory()() as db:
        _, _, doc = chunker.persist_chunks_and_update_document(
            db,
            paper_id=paper_id,
            chunks=chunks,
            cleaning_status="cleaned",
        )
        return doc.chunk_count


def test_end_to_end_indexing_skipping_idempotency_and_reindex(retrieval_client_factory) -> None:
    """Verify JSONL->Embedding->Chroma indexing, skip_no_chunks, idempotency, and chunk updates."""
    tc, settings, encoder = retrieval_client_factory()

    project = tc.post(
        "/api/v1/projects",
        json={"name": "Hybrid Retrieval", "research_topic": "RRF & Dense Search"},
    ).json()
    project_id = project["id"]

    with get_session_factory()() as db:
        paper_repo = PaperRepository(db)
        doc_repo = DocumentRepository(db)

        p_ready_1, _ = paper_repo.create_or_get_paper(
            title="Hybrid BM25 and ChromaDB",
            doi="10.1000/rrf-1",
            publication_year=2024,
            source="openalex",
        )
        p_ready_2, _ = paper_repo.create_or_get_paper(
            title="Attention Vision Survey",
            doi="10.1000/attn-2",
            publication_year=2023,
            source="semantic_scholar",
        )
        p_no_chunks, _ = paper_repo.create_or_get_paper(
            title="Scanned Paper Needing OCR",
            doi="10.1000/ocr-3",
            publication_year=2022,
            source="openalex",
        )
        p_unselected, _ = paper_repo.create_or_get_paper(
            title="Unselected Background Paper",
            doi="10.1000/unsel-4",
            publication_year=2021,
            source="openalex",
        )

        for pid, sel in [
            (p_ready_1.id, True),
            (p_ready_2.id, True),
            (p_no_chunks.id, True),
            (p_unselected.id, False),
        ]:
            paper_repo.attach_to_project(project_id=project_id, paper_id=pid, is_selected=sel)

        # Mark p_no_chunks as needs_ocr without chunking.
        doc_repo.update_stage_states(
            p_no_chunks.id,
            download_status="downloaded",
            extraction_status="needs_ocr",
            needs_ocr=True,
            cleaning_status="skipped",
            chunking_status="skipped",
        )

        p1_id, p2_id, p3_id, p4_id = p_ready_1.id, p_ready_2.id, p_no_chunks.id, p_unselected.id

    c1_count = _persist_paper_chunks(
        settings,
        paper_id=p1_id,
        title="Hybrid BM25 and ChromaDB",
        doi="10.1000/rrf-1",
        publication_year=2024,
        source="openalex",
        pages=[
            CleanedPage(
                page_number=1,
                text="Reciprocal Rank Fusion merges BM25 sparse scores with ChromaDB vectors.",
                char_count=73,
            ),
            CleanedPage(
                page_number=2,
                text="Citation verification ensures every research claim remains traceable.",
                char_count=69,
            ),
        ],
    )
    c2_count = _persist_paper_chunks(
        settings,
        paper_id=p2_id,
        title="Attention Vision Survey",
        doi="10.1000/attn-2",
        publication_year=2023,
        source="semantic_scholar",
        pages=[
            CleanedPage(
                page_number=1,
                text="Transformer self-attention replaces convolution layers in vision models.",
                char_count=72,
            ),
        ],
    )
    _persist_paper_chunks(
        settings,
        paper_id=p4_id,
        title="Unselected Background Paper",
        doi="10.1000/unsel-4",
        publication_year=2021,
        source="openalex",
        pages=[
            CleanedPage(
                page_number=1,
                text="Unselected papers must not be indexed during project indexing.",
                char_count=63,
            ),
        ],
    )

    # Check pre-index status.
    pre_status = tc.get(f"/api/v1/projects/{project_id}/index-status")
    assert pre_status.status_code == 200
    assert pre_status.json()["total_papers"] == 4
    assert pre_status.json()["selected_papers"] == 3
    assert pre_status.json()["pending_papers"] == 4

    # Run project indexing.
    idx_resp = tc.post(f"/api/v1/projects/{project_id}/index", json={})
    assert idx_resp.status_code == 200
    body = idx_resp.json()
    assert body["project_id"] == project_id
    assert body["total_selected"] == 3
    assert body["indexed_count"] == 2
    assert body["skipped_no_chunks_count"] == 1
    assert body["failed_count"] == 0

    by_pid = {item["paper_id"]: item for item in body["results"]}
    assert by_pid[p1_id]["status"] == "indexed"
    assert by_pid[p1_id]["reused_existing_index"] is False
    assert by_pid[p1_id]["upserted_count"] == c1_count
    assert by_pid[p2_id]["status"] == "indexed"
    assert by_pid[p2_id]["upserted_count"] == c2_count
    assert by_pid[p3_id]["status"] == "skipped_no_chunks"
    assert by_pid[p3_id]["vector_index"]["indexed_chunk_count"] == 0
    assert p4_id not in by_pid

    # Verify individual status endpoints.
    p1_status = tc.get(f"/api/v1/projects/{project_id}/papers/{p1_id}/index-status")
    assert p1_status.status_code == 200
    assert p1_status.json()["embedding_status"] == "indexed"
    assert p1_status.json()["vector_index"]["indexed_chunk_count"] == c1_count
    assert p1_status.json()["vector_index"]["indexed_at"] is not None

    post_status = tc.get(f"/api/v1/projects/{project_id}/index-status").json()
    assert post_status["indexed_papers"] == 2
    assert post_status["skipped_no_chunks_papers"] == 1
    assert post_status["pending_papers"] == 1  # unselected paper remains pending

    # Verify ChromaDB contains only selected indexed chunks.
    vector_store = tc.app.state.vector_store
    assert vector_store.count() == c1_count + c2_count
    assert vector_store.get_paper_chunk_ids(p4_id) == []

    # Repeat indexing immediately -> idempotent reuse without calling encoder.
    encode_calls_before = len(encoder.calls)
    repeat_resp = tc.post(f"/api/v1/projects/{project_id}/index")
    assert repeat_resp.status_code == 200
    assert len(encoder.calls) == encode_calls_before
    repeat_by_pid = {item["paper_id"]: item for item in repeat_resp.json()["results"]}
    assert repeat_by_pid[p1_id]["reused_existing_index"] is True
    assert repeat_by_pid[p1_id]["upserted_count"] == 0

    # Update chunks for p1 and re-run indexing -> obsolete chunks pruned automatically.
    new_c1_count = _persist_paper_chunks(
        settings,
        paper_id=p1_id,
        title="Hybrid BM25 and ChromaDB",
        doi="10.1000/rrf-1",
        publication_year=2024,
        source="openalex",
        pages=[
            CleanedPage(
                page_number=1,
                text="Updated Reciprocal Rank Fusion pipeline using SVM filtering.",
                char_count=61,
            ),
        ],
    )
    reindex_resp = tc.post(f"/api/v1/projects/{project_id}/index", json={})
    assert reindex_resp.status_code == 200
    reindex_by_pid = {item["paper_id"]: item for item in reindex_resp.json()["results"]}
    assert reindex_by_pid[p1_id]["reused_existing_index"] is False
    assert reindex_by_pid[p1_id]["upserted_count"] == new_c1_count
    assert reindex_by_pid[p1_id]["deleted_obsolete_count"] == c1_count
    assert vector_store.count() == new_c1_count + c2_count

    # force_reindex=True re-embeds even when chunks are unchanged.
    calls_before_force = len(encoder.calls)
    force_resp = tc.post(
        f"/api/v1/projects/{project_id}/index",
        json={"force_reindex": True},
    )
    assert force_resp.status_code == 200
    assert len(encoder.calls) > calls_before_force
    force_by_pid = {item["paper_id"]: item for item in force_resp.json()["results"]}
    assert force_by_pid[p1_id]["reused_existing_index"] is False
    assert force_by_pid[p1_id]["deleted_obsolete_count"] == 0


def test_per_paper_failure_isolation_and_prior_index_preservation(retrieval_client_factory) -> None:
    """Failure on one selected paper leaves siblings indexed, sanitizes error, and keeps old vectors."""
    tc, settings, encoder = retrieval_client_factory(
        encoder=_KeywordFakeEncoder(fail_on_substring="TRIGGER_FAIL")
    )

    project_id = tc.post(
        "/api/v1/projects",
        json={"name": "Failure Isolation", "research_topic": "Fault Tolerance"},
    ).json()["id"]

    with get_session_factory()() as db:
        paper_repo = PaperRepository(db)
        p_ok, _ = paper_repo.create_or_get_paper(title="Healthy Paper", doi="10.1000/ok")
        p_bad, _ = paper_repo.create_or_get_paper(title="Failing Paper", doi="10.1000/bad")
        paper_repo.attach_to_project(project_id=project_id, paper_id=p_ok.id, is_selected=True)
        paper_repo.attach_to_project(project_id=project_id, paper_id=p_bad.id, is_selected=True)
        ok_id, bad_id = p_ok.id, p_bad.id

    _persist_paper_chunks(
        settings,
        paper_id=ok_id,
        title="Healthy Paper",
        doi="10.1000/ok",
        publication_year=2024,
        source="openalex",
        pages=[CleanedPage(page_number=1, text="Healthy chunk about BM25.", char_count=25)],
    )
    _persist_paper_chunks(
        settings,
        paper_id=bad_id,
        title="Failing Paper",
        doi="10.1000/bad",
        publication_year=2024,
        source="openalex",
        pages=[CleanedPage(page_number=1, text="Initial valid text about attention.", char_count=35)],
    )

    # First index succeeds for both (TRIGGER_FAIL not present yet).
    first = tc.post(f"/api/v1/projects/{project_id}/index").json()
    assert first["indexed_count"] == 2
    assert first["failed_count"] == 0

    vector_store = tc.app.state.vector_store
    prior_bad_ids = vector_store.get_paper_chunk_ids(bad_id)
    assert len(prior_bad_ids) == 1

    # Inject a failing chunk on bad_id, keeping ok_id healthy.
    _persist_paper_chunks(
        settings,
        paper_id=bad_id,
        title="Failing Paper",
        doi="10.1000/bad",
        publication_year=2024,
        source="openalex",
        pages=[CleanedPage(page_number=1, text="Contains TRIGGER_FAIL marker.", char_count=29)],
    )

    second = tc.post(f"/api/v1/projects/{project_id}/index", json={"force_reindex": True}).json()
    assert second["indexed_count"] == 1
    assert second["failed_count"] == 1

    by_pid = {item["paper_id"]: item for item in second["results"]}
    assert by_pid[ok_id]["status"] == "indexed"
    assert by_pid[bad_id]["status"] == "failed"
    err = by_pid[bad_id]["vector_index"]["error_message"] or ""
    assert "EmbeddingError" in err
    assert "C:\\secret" not in err

    # Previous valid vectors for bad_id remain intact in ChromaDB.
    assert vector_store.get_paper_chunk_ids(bad_id) == prior_bad_ids


def test_semantic_search_project_isolation_selection_and_validation(retrieval_client_factory) -> None:
    """Semantic search enforces project isolation, selected filtering, metadata filters, and 404/422."""
    tc, settings, _ = retrieval_client_factory()

    proj_a = tc.post(
        "/api/v1/projects",
        json={"name": "Project A", "research_topic": "Hybrid RAG"},
    ).json()["id"]
    proj_b = tc.post(
        "/api/v1/projects",
        json={"name": "Project B", "research_topic": "Competing Corpus"},
    ).json()["id"]

    with get_session_factory()() as db:
        repo = PaperRepository(db)
        p_a_rrf, _ = repo.create_or_get_paper(
            title="A: Reciprocal Rank Fusion",
            doi="10.1000/a-rrf",
            publication_year=2024,
            source="openalex",
        )
        p_a_vision, _ = repo.create_or_get_paper(
            title="A: Vision Kernels",
            doi="10.1000/a-vis",
            publication_year=2021,
            source="openalex",
        )
        p_b_rrf, _ = repo.create_or_get_paper(
            title="B: External RRF Paper",
            doi="10.1000/b-rrf",
            publication_year=2024,
            source="semantic_scholar",
        )
        repo.attach_to_project(project_id=proj_a, paper_id=p_a_rrf.id, is_selected=True)
        repo.attach_to_project(project_id=proj_a, paper_id=p_a_vision.id, is_selected=True)
        repo.attach_to_project(project_id=proj_b, paper_id=p_b_rrf.id, is_selected=True)
        pa_rrf_id, pa_vis_id, pb_rrf_id = p_a_rrf.id, p_a_vision.id, p_b_rrf.id

    _persist_paper_chunks(
        settings,
        paper_id=pa_rrf_id,
        title="A: Reciprocal Rank Fusion",
        doi="10.1000/a-rrf",
        publication_year=2024,
        source="openalex",
        pages=[
            CleanedPage(
                page_number=2,
                text="Reciprocal Rank Fusion combines BM25 and ChromaDB rankings.",
                char_count=60,
            ),
        ],
    )
    _persist_paper_chunks(
        settings,
        paper_id=pa_vis_id,
        title="A: Vision Kernels",
        doi="10.1000/a-vis",
        publication_year=2021,
        source="openalex",
        pages=[
            CleanedPage(
                page_number=1,
                text="Convolution architectures for image vision tasks.",
                char_count=49,
            ),
        ],
    )
    _persist_paper_chunks(
        settings,
        paper_id=pb_rrf_id,
        title="B: External RRF Paper",
        doi="10.1000/b-rrf",
        publication_year=2024,
        source="semantic_scholar",
        pages=[
            CleanedPage(
                page_number=1,
                text="Reciprocal Rank Fusion BM25 ChromaDB exact match in Project B.",
                char_count=62,
            ),
        ],
    )

    # Searching before indexing returns clean empty hits.
    empty_hits = tc.post(
        f"/api/v1/projects/{proj_a}/search/semantic",
        json={"query": "Reciprocal Rank Fusion"},
    )
    assert empty_hits.status_code == 200
    assert empty_hits.json()["total_hits"] == 0
    assert empty_hits.json()["hits"] == []

    # Index both projects into shared Chroma collection.
    assert tc.post(f"/api/v1/projects/{proj_a}/index").status_code == 200
    assert tc.post(f"/api/v1/projects/{proj_b}/index").status_code == 200

    # Search Project A: returns Project A hits ranked with pa_rrf first, zero Project B leakage.
    search_a = tc.post(
        f"/api/v1/projects/{proj_a}/search/semantic",
        json={"query": "Reciprocal Rank Fusion BM25", "top_k": 5},
    )
    assert search_a.status_code == 200
    data_a = search_a.json()
    assert data_a["searched_paper_count"] == 2
    assert data_a["total_hits"] == 2
    assert data_a["hits"][0]["paper_id"] == pa_rrf_id
    assert data_a["hits"][0]["title"] == "A: Reciprocal Rank Fusion"
    assert data_a["hits"][0]["page_start"] == 2
    assert data_a["hits"][0]["page_end"] == 2
    assert data_a["hits"][0]["doi"] == "10.1000/a-rrf"
    assert all(hit["paper_id"] != pb_rrf_id for hit in data_a["hits"])

    # Publication year filter inside Project A.
    year_filtered = tc.post(
        f"/api/v1/projects/{proj_a}/search/semantic",
        json={"query": "vision convolution", "publication_year": 2021},
    ).json()
    assert [hit["paper_id"] for hit in year_filtered["hits"]] == [pa_vis_id]

    # Passing a paper_id from Project B inside Project A yields 0 hits (strict intersection).
    cross_leak_attempt = tc.post(
        f"/api/v1/projects/{proj_a}/search/semantic",
        json={"query": "Reciprocal Rank Fusion", "paper_ids": [pb_rrf_id]},
    ).json()
    assert cross_leak_attempt["searched_paper_count"] == 0
    assert cross_leak_attempt["total_hits"] == 0

    # Deselecting pa_rrf immediately excludes it from Project A semantic search.
    tc.patch(
        f"/api/v1/projects/{proj_a}/papers/{pa_rrf_id}",
        json={"is_selected": False},
    )
    after_deselect = tc.post(
        f"/api/v1/projects/{proj_a}/search/semantic",
        json={"query": "Reciprocal Rank Fusion BM25"},
    ).json()
    assert after_deselect["searched_paper_count"] == 1
    assert all(hit["paper_id"] != pa_rrf_id for hit in after_deselect["hits"])

    # Deselecting the remaining paper gives an empty search cleanly.
    tc.patch(
        f"/api/v1/projects/{proj_a}/papers/{pa_vis_id}",
        json={"is_selected": False},
    )
    none_selected = tc.post(
        f"/api/v1/projects/{proj_a}/search/semantic",
        json={"query": "Reciprocal Rank Fusion"},
    ).json()
    assert none_selected["searched_paper_count"] == 0
    assert none_selected["total_hits"] == 0

    # Validation & 404 error cases.
    assert (
        tc.post(
            f"/api/v1/projects/{proj_a}/search/semantic",
            json={"query": "   "},
        ).status_code
        == 422
    )
    assert (
        tc.post(
            f"/api/v1/projects/{proj_a}/search/semantic",
            json={"query": "valid", "top_k": 0},
        ).status_code
        == 422
    )
    assert tc.post("/api/v1/projects/999999/index").status_code == 404
    assert tc.get("/api/v1/projects/999999/index-status").status_code == 404
    assert tc.get(f"/api/v1/projects/{proj_a}/papers/{pb_rrf_id}/index-status").status_code == 404
    assert (
        tc.post(
            "/api/v1/projects/999999/search/semantic",
            json={"query": "valid"},
        ).status_code
        == 404
    )


def test_missing_paper_document_and_missing_jsonl_skip_cleanly(retrieval_client_factory) -> None:
    """Papers with no PaperDocument row or missing JSONL files are reported as skipped_no_chunks."""
    tc, settings, encoder = retrieval_client_factory()

    project_id = tc.post(
        "/api/v1/projects",
        json={"name": "Missing Chunks Check", "research_topic": "Edge Cases"},
    ).json()["id"]

    with get_session_factory()() as db:
        paper_repo = PaperRepository(db)
        doc_repo = DocumentRepository(db)

        p_no_doc, _ = paper_repo.create_or_get_paper(title="No Document Yet", doi="10.1000/nodoc")
        p_missing_file, _ = paper_repo.create_or_get_paper(
            title="Deleted Chunks File", doi="10.1000/missingfile"
        )
        paper_repo.attach_to_project(project_id=project_id, paper_id=p_no_doc.id, is_selected=True)
        paper_repo.attach_to_project(
            project_id=project_id, paper_id=p_missing_file.id, is_selected=True
        )
        doc_repo.update_stage_states(
            p_missing_file.id,
            chunking_status="chunked",
            chunks_file_path="processed/chunks/paper_ghost_chunks.jsonl",
            chunk_count=3,
        )
        p_no_doc_id, p_missing_file_id = p_no_doc.id, p_missing_file.id

    resp = tc.post(f"/api/v1/projects/{project_id}/index")
    assert resp.status_code == 200
    body = resp.json()
    assert body["total_selected"] == 2
    assert body["indexed_count"] == 0
    assert body["skipped_no_chunks_count"] == 2
    assert body["failed_count"] == 0
    assert len(encoder.calls) == 0

    by_pid = {item["paper_id"]: item for item in body["results"]}
    assert by_pid[p_no_doc_id]["status"] == "skipped_no_chunks"
    assert by_pid[p_missing_file_id]["status"] == "skipped_no_chunks"
