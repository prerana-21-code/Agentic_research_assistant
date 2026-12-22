"""Integration tests for Module 6 Phase 3: ProjectBM25Service, bounded cache, and FastAPI endpoint."""

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from fastapi.testclient import TestClient
import pytest

from app.core.config import Settings, get_settings
from app.database.repositories import DocumentRepository, PaperRepository
from app.database.session import get_session_factory
from app.ingestion.chunker import ChunkPaperMetadata, SentenceChunker
from app.ingestion.text_cleaner import CleanedPage
from app.main import create_app
from app.retrieval.bm25_index import BM25IndexBuilder
from app.retrieval.bm25_project_service import ProjectBM25Service


@pytest.fixture()
def bm25_client_factory(tmp_path: Path):
    """Build an isolated TestClient wired to tmp SQLite and JSONL chunk directories."""
    clients: list[TestClient] = []

    def _build(
        *,
        default_top_k: int = 5,
        cache_max_projects: int = 16,
        spied_builder: BM25IndexBuilder | None = None,
    ):
        settings = Settings(
            data_dir=tmp_path / "data",
            chunk_max_chars=240,
            chunk_overlap_sentences=1,
            chunk_min_chars=20,
            retrieval_default_top_k=default_top_k,
            bm25_index_cache_max_projects=cache_max_projects,
        )
        app = create_app(settings_override=settings)
        app.dependency_overrides[get_settings] = lambda: settings
        if spied_builder is not None:
            app.state.bm25_service = ProjectBM25Service(
                settings=settings,
                index_builder=spied_builder,
            )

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
) -> tuple[Path, int]:
    """Persist real JSONL chunks via SentenceChunker and update PaperDocument."""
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
        path, _, doc = chunker.persist_chunks_and_update_document(
            db,
            paper_id=paper_id,
            chunks=chunks,
            cleaning_status="cleaned",
        )
        return path, doc.chunk_count


def test_keyword_search_multiple_papers_isolation_and_selection(bm25_client_factory) -> None:
    """Tests ranked multi-paper search, metadata fidelity, deselection, and project isolation."""
    tc, settings = bm25_client_factory()

    proj_a = tc.post(
        "/api/v1/projects",
        json={"name": "BM25 Project A", "research_topic": "Hybrid Search"},
    ).json()["id"]
    proj_b = tc.post(
        "/api/v1/projects",
        json={"name": "BM25 Project B", "research_topic": "Competing Search"},
    ).json()["id"]

    with get_session_factory()() as db:
        repo = PaperRepository(db)
        doc_repo = DocumentRepository(db)

        pa_1, _ = repo.create_or_get_paper(
            title="A1: TF-IDF & BERT Reranking",
            doi="10.1000/bm25-a1",
            publication_year=2024,
            source="openalex",
        )
        pa_2, _ = repo.create_or_get_paper(
            title="A2: Vision C++ Kernels",
            doi="10.1000/bm25-a2",
            publication_year=2023,
            source="semantic_scholar",
        )
        pa_unselected, _ = repo.create_or_get_paper(
            title="A3: Unselected Paper",
            doi="10.1000/bm25-a3",
            publication_year=2022,
            source="openalex",
        )
        pa_pending, _ = repo.create_or_get_paper(
            title="A4: Unchunked OCR Paper",
            doi="10.1000/bm25-a4",
            publication_year=2022,
            source="openalex",
        )
        pb_1, _ = repo.create_or_get_paper(
            title="B1: External YOLOv8 Corpus",
            doi="10.1000/bm25-b1",
            publication_year=2025,
            source="openalex",
        )

        repo.attach_to_project(project_id=proj_a, paper_id=pa_1.id, is_selected=True)
        repo.attach_to_project(project_id=proj_a, paper_id=pa_2.id, is_selected=True)
        repo.attach_to_project(project_id=proj_a, paper_id=pa_unselected.id, is_selected=False)
        repo.attach_to_project(project_id=proj_a, paper_id=pa_pending.id, is_selected=True)
        repo.attach_to_project(project_id=proj_b, paper_id=pb_1.id, is_selected=True)

        doc_repo.update_stage_states(
            pa_pending.id,
            download_status="downloaded",
            extraction_status="needs_ocr",
            needs_ocr=True,
            cleaning_status="skipped",
            chunking_status="skipped",
        )
        pa1_id, pa2_id, pa_unsel_id, pb1_id = pa_1.id, pa_2.id, pa_unselected.id, pb_1.id

    _persist_chunks(
        settings,
        paper_id=pa1_id,
        title="A1: TF-IDF & BERT Reranking",
        doi="10.1000/bm25-a1",
        publication_year=2024,
        source="openalex",
        pages=[
            CleanedPage(
                page_number=2,
                text="TF-IDF weights rare terms alongside BERT to raise F1-score cleanly.",
                char_count=67,
            ),
        ],
    )
    _persist_chunks(
        settings,
        paper_id=pa2_id,
        title="A2: Vision C++ Kernels",
        doi="10.1000/bm25-a2",
        publication_year=2023,
        source="semantic_scholar",
        pages=[
            CleanedPage(
                page_number=4,
                text="YOLOv8 uses C++ optimization while TF-IDF handles caption tags.",
                char_count=63,
            ),
        ],
    )
    _persist_chunks(
        settings,
        paper_id=pa_unsel_id,
        title="A3: Unselected Paper",
        doi="10.1000/bm25-a3",
        publication_year=2022,
        source="openalex",
        pages=[
            CleanedPage(
                page_number=1,
                text="TF-IDF TF-IDF BERT should remain excluded while unselected.",
                char_count=59,
            ),
        ],
    )
    _persist_chunks(
        settings,
        paper_id=pb1_id,
        title="B1: External YOLOv8 Corpus",
        doi="10.1000/bm25-b1",
        publication_year=2025,
        source="openalex",
        pages=[
            CleanedPage(
                page_number=1,
                text="External Project B paper matching BERT and TF-IDF repeatedly TF-IDF.",
                char_count=68,
            ),
        ],
    )

    # Search Project A: returns pa1 & pa2 ranked, excludes unselected pa_unsel and Project B's pb1.
    resp = tc.post(
        f"/api/v1/projects/{proj_a}/search/keyword",
        json={"query": "TF-IDF BERT", "top_k": 5},
    )
    assert resp.status_code == 200
    data = resp.json()
    assert data["project_id"] == proj_a
    assert data["query"] == "TF-IDF BERT"
    assert data["top_k"] == 5
    assert data["searched_paper_count"] == 2
    assert data["total_results"] == 2
    assert [r["paper_id"] for r in data["results"]] == [pa1_id, pa2_id]

    top = data["results"][0]
    assert top["score"] > data["results"][1]["score"] > 0.0
    assert top["title"] == "A1: TF-IDF & BERT Reranking"
    assert top["page_start"] == 2
    assert top["page_end"] == 2
    assert top["text"] == "TF-IDF weights rare terms alongside BERT to raise F1-score cleanly."
    assert top["doi"] == "10.1000/bm25-a1"

    # Optional paper_ids filter cannot leak Project B's paper into Project A.
    cross_leak = tc.post(
        f"/api/v1/projects/{proj_a}/search/keyword",
        json={"query": "TF-IDF", "paper_ids": [pb1_id]},
    )
    assert cross_leak.status_code == 200
    assert cross_leak.json()["total_results"] == 0
    assert cross_leak.json()["searched_paper_count"] == 0

    # Project B sees only Project B's paper.
    resp_b = tc.post(
        f"/api/v1/projects/{proj_b}/search/keyword",
        json={"query": "BERT"},
    )
    assert resp_b.status_code == 200
    assert [r["paper_id"] for r in resp_b.json()["results"]] == [pb1_id]

    # Deselect pa1 in Project A -> pa1 disappears immediately on next keyword search.
    tc.patch(
        f"/api/v1/projects/{proj_a}/papers/{pa1_id}",
        json={"is_selected": False},
    )
    after_deselect = tc.post(
        f"/api/v1/projects/{proj_a}/search/keyword",
        json={"query": "TF-IDF"},
    ).json()
    assert after_deselect["searched_paper_count"] == 1
    assert [r["paper_id"] for r in after_deselect["results"]] == [pa2_id]


def test_missing_corrupt_and_unsafe_chunk_files_no_selected_and_validation(bm25_client_factory) -> None:
    """Missing/corrupt/unsafe chunk files and empty projects never crash or leak file paths."""
    tc, settings = bm25_client_factory()

    empty_proj = tc.post(
        "/api/v1/projects",
        json={"name": "Empty Project", "research_topic": "Nothing Selected"},
    ).json()["id"]
    empty_resp = tc.post(
        f"/api/v1/projects/{empty_proj}/search/keyword",
        json={"query": "BERT"},
    )
    assert empty_resp.status_code == 200
    assert empty_resp.json()["total_results"] == 0
    assert empty_resp.json()["results"] == []

    # Project with missing file, corrupt JSONL, unsafe path traversal, and one valid sibling.
    fault_proj = tc.post(
        "/api/v1/projects",
        json={"name": "Fault Tolerant BM25", "research_topic": "Resilience"},
    ).json()["id"]

    with get_session_factory()() as db:
        repo = PaperRepository(db)
        doc_repo = DocumentRepository(db)

        p_ok, _ = repo.create_or_get_paper(title="Valid Paper", doi="10.1000/fault-ok")
        p_missing, _ = repo.create_or_get_paper(title="Missing Chunk File", doi="10.1000/fault-miss")
        p_corrupt, _ = repo.create_or_get_paper(title="Corrupt Chunk File", doi="10.1000/fault-bad")
        p_unsafe, _ = repo.create_or_get_paper(title="Unsafe Path File", doi="10.1000/fault-esc")

        for p in (p_ok, p_missing, p_corrupt, p_unsafe):
            repo.attach_to_project(project_id=fault_proj, paper_id=p.id, is_selected=True)

        doc_repo.update_stage_states(
            p_missing.id,
            chunking_status="chunked",
            chunks_file_path="processed/chunks/does_not_exist.jsonl",
            chunk_count=2,
        )
        doc_repo.update_stage_states(
            p_unsafe.id,
            chunking_status="chunked",
            chunks_file_path="../../outside_secret.jsonl",
            chunk_count=1,
        )
        corrupt_path = settings.processed_chunks_dir / f"paper_{p_corrupt.id}_chunks.jsonl"
        corrupt_path.parent.mkdir(parents=True, exist_ok=True)
        corrupt_path.write_text("{not valid json\n", encoding="utf-8")
        doc_repo.update_stage_states(
            p_corrupt.id,
            chunking_status="chunked",
            chunks_file_path=settings.to_relative_data_path(corrupt_path),
            chunk_count=1,
        )
        ok_id = p_ok.id

    _persist_chunks(
        settings,
        paper_id=ok_id,
        title="Valid Paper",
        doi="10.1000/fault-ok",
        publication_year=2024,
        source="openalex",
        pages=[CleanedPage(page_number=1, text="BERT remains searchable despite sibling file errors.", char_count=54)],
    )

    resp = tc.post(
        f"/api/v1/projects/{fault_proj}/search/keyword",
        json={"query": "BERT"},
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["searched_paper_count"] == 1
    assert body["total_results"] == 1
    assert body["results"][0]["paper_id"] == ok_id
    # Never expose internal filesystem paths.
    assert str(settings.data_dir) not in resp.text
    assert "processed/chunks" not in resp.text

    # Project missing, blank query, and invalid top_k HTTP validation.
    assert tc.post("/api/v1/projects/999999/search/keyword", json={"query": "BERT"}).status_code == 404
    assert tc.post(f"/api/v1/projects/{fault_proj}/search/keyword", json={"query": ""}).status_code == 422
    assert tc.post(f"/api/v1/projects/{fault_proj}/search/keyword", json={"query": "   "}).status_code == 422
    assert tc.post(f"/api/v1/projects/{fault_proj}/search/keyword", json={"query": "BERT", "top_k": 0}).status_code == 422
    assert tc.post(f"/api/v1/projects/{fault_proj}/search/keyword", json={"query": "BERT", "top_k": 51}).status_code == 422


def test_bounded_cache_reuse_invalidation_eviction_and_concurrency(bm25_client_factory) -> None:
    """Cache avoids redundant rebuilds, invalidates on selection/chunk edits, evicts LRU, and is thread-safe."""
    build_calls = {"count": 0}

    class _SpyBuilder(BM25IndexBuilder):
        def build(self, chunks):
            build_calls["count"] += 1
            return super().build(chunks)

    tc, settings = bm25_client_factory(cache_max_projects=2, spied_builder=_SpyBuilder())
    bm25_service: ProjectBM25Service = tc.app.state.bm25_service

    project_ids: list[int] = []
    paper_ids: list[int] = []
    for idx in range(3):
        proj_id = tc.post(
            "/api/v1/projects",
            json={"name": f"Cache Proj {idx}", "research_topic": f"Topic {idx}"},
        ).json()["id"]
        project_ids.append(proj_id)

        with get_session_factory()() as db:
            repo = PaperRepository(db)
            p, _ = repo.create_or_get_paper(title=f"Paper {idx}", doi=f"10.1000/cache-{idx}")
            repo.attach_to_project(project_id=proj_id, paper_id=p.id, is_selected=True)
            paper_ids.append(p.id)

        _persist_chunks(
            settings,
            paper_id=p.id,
            title=f"Paper {idx}",
            doi=f"10.1000/cache-{idx}",
            publication_year=2024,
            source="openalex",
            pages=[CleanedPage(page_number=1, text=f"BERT hybrid search doc {idx}.", char_count=26)],
        )

    p0 = project_ids[0]

    # Concurrent cold requests for p0 build the index once and return consistent hits.
    with ThreadPoolExecutor(max_workers=4) as pool:
        futures = [
            pool.submit(
                tc.post,
                f"/api/v1/projects/{p0}/search/keyword",
                json={"query": "BERT"},
            )
            for _ in range(4)
        ]
        responses = [f.result() for f in futures]

    assert all(r.status_code == 200 and r.json()["total_results"] == 1 for r in responses)
    assert build_calls["count"] == 1
    assert bm25_service.cache_size == 1

    # Repeated search hits warm cache -> no rebuild.
    assert tc.post(f"/api/v1/projects/{p0}/search/keyword", json={"query": "hybrid"}).status_code == 200
    assert build_calls["count"] == 1

    # Updating chunk JSONL invalidates fingerprint -> rebuilds automatically with new token!
    _persist_chunks(
        settings,
        paper_id=paper_ids[0],
        title="Paper 0",
        doi="10.1000/cache-0",
        publication_year=2024,
        source="openalex",
        pages=[CleanedPage(page_number=1, text="YOLOv8 replaces BERT here.", char_count=26)],
    )
    updated_resp = tc.post(
        f"/api/v1/projects/{p0}/search/keyword",
        json={"query": "YOLOv8"},
    )
    assert updated_resp.status_code == 200
    assert updated_resp.json()["total_results"] == 1
    assert build_calls["count"] == 2

    # Explicit invalidate_project forces rebuild on next query.
    assert bm25_service.invalidate_project(p0) is True
    assert tc.post(f"/api/v1/projects/{p0}/search/keyword", json={"query": "YOLOv8"}).status_code == 200
    assert build_calls["count"] == 3

    # Query projects 1 and 2 with cache_max_projects=2 -> evicts LRU project 0 cleanly.
    tc.post(f"/api/v1/projects/{project_ids[1]}/search/keyword", json={"query": "BERT"})
    tc.post(f"/api/v1/projects/{project_ids[2]}/search/keyword", json={"query": "BERT"})
    assert bm25_service.cache_size == 2
    assert build_calls["count"] == 5

    # Project 0 was evicted from cache -> querying it triggers rebuild.
    tc.post(f"/api/v1/projects/{p0}/search/keyword", json={"query": "YOLOv8"})
    assert bm25_service.cache_size == 2
    assert build_calls["count"] == 6
