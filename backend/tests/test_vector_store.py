"""Tests for Module 5 Phase 2: ChromaVectorStore, metadata adapter, and PaperVectorIndex."""

import math
from pathlib import Path
from typing import Any

import pytest
from sqlalchemy import inspect, text
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from app.core.config import Settings
from app.core.exceptions import NotFoundError, VectorStoreError
from app.database.models import Paper, PaperVectorIndex
from app.database.repositories import (
    DocumentRepository,
    PaperRepository,
    ProjectRepository,
    VectorIndexRepository,
)
from app.database.session import get_session_factory, init_db
from app.ingestion.chunker import ChunkRecord, make_stable_chunk_id
from app.retrieval.vector_store import (
    ChromaVectorStore,
    chunk_to_chroma_metadata,
)


def _basis_vec(primary_idx: int, secondary_idx: int | None = None, weight: float = 0.0) -> list[float]:
    """Build a normalized 384-d unit vector without invoking an embedding model."""
    vec = [0.0] * 384
    vec[primary_idx] = 1.0
    if secondary_idx is not None and weight != 0.0:
        vec[secondary_idx] = weight
    norm = math.sqrt(sum(x * x for x in vec))
    return [x / norm for x in vec]


def _make_chunk(
    *,
    paper_id: int,
    chunk_index: int,
    text_body: str,
    page_start: int = 1,
    page_end: int = 1,
    title: str = "Sample Paper",
    doi: str | None = "10.1000/sample",
    publication_year: int | None = 2024,
    source: str | None = "openalex",
    source_ids: list[dict[str, str]] | None = None,
) -> ChunkRecord:
    """Create a deterministic Module 4 ChunkRecord for vector store tests."""
    return ChunkRecord(
        chunk_id=make_stable_chunk_id(paper_id, chunk_index, text_body),
        paper_id=paper_id,
        chunk_index=chunk_index,
        text=text_body,
        page_start=page_start,
        page_end=page_end,
        char_count=len(text_body),
        word_count=len(text_body.split()),
        title=title,
        doi=doi,
        publication_year=publication_year,
        source=source,
        source_ids=(
            source_ids
            if source_ids is not None
            else [{"source": "openalex", "source_paper_id": f"W{paper_id}"}]
        ),
    )


def test_metadata_adapter_scalars_and_omits_none_and_nested() -> None:
    """Metadata adapter keeps scalars, omits None fields, and excludes list/dict fields."""
    full_chunk = _make_chunk(
        paper_id=7,
        chunk_index=2,
        text_body="Attention mechanisms improve sequence modeling.",
        page_start=3,
        page_end=4,
        title="  Attention Study  ",
        doi=" 10.1000/attn ",
        publication_year=2023,
        source="semantic_scholar",
        source_ids=[{"source": "semantic_scholar", "source_paper_id": "S2-7"}],
    )
    meta = chunk_to_chroma_metadata(full_chunk)
    assert meta == {
        "paper_id": 7,
        "chunk_index": 2,
        "page_start": 3,
        "page_end": 4,
        "char_count": full_chunk.char_count,
        "word_count": full_chunk.word_count,
        "chunk_version": "1.0",
        "title": "Attention Study",
        "doi": "10.1000/attn",
        "publication_year": 2023,
        "source": "semantic_scholar",
    }
    assert "source_ids" not in meta

    sparse_chunk = _make_chunk(
        paper_id=8,
        chunk_index=0,
        text_body="Chunk missing optional metadata.",
        doi=None,
        publication_year=None,
        source=None,
        source_ids=[],
    )
    sparse_meta = chunk_to_chroma_metadata(sparse_chunk)
    assert "doi" not in sparse_meta
    assert "publication_year" not in sparse_meta
    assert "source" not in sparse_meta
    assert "source_ids" not in sparse_meta
    assert all(isinstance(v, (str, int, float, bool)) for v in sparse_meta.values())


def test_chroma_persistence_cosine_similarity_and_filters(tmp_path: Path) -> None:
    """ChromaVectorStore persists on disk with cosine space and supports metadata filters."""
    settings = Settings(data_dir=tmp_path / "data")
    store = ChromaVectorStore(settings=settings)

    c1 = _make_chunk(
        paper_id=1,
        chunk_index=0,
        text_body="Transformer attention captures long-range token dependencies.",
        title="Transformers Survey",
        publication_year=2024,
        source="openalex",
    )
    c2 = _make_chunk(
        paper_id=2,
        chunk_index=0,
        text_body="Convolutional kernels extract local spatial image features.",
        title="Vision Backbones",
        publication_year=2022,
        source="semantic_scholar",
    )
    v1 = _basis_vec(0, 1, 0.05)
    v2 = _basis_vec(5)

    try:
        upserted = store.upsert_chunks([c1, c2], [v1, v2])
        assert upserted == [c1.chunk_id, c2.chunk_id]
        assert store.count() == 2
        assert settings.chroma_dir.exists()

        col_meta = store._get_collection().metadata
        assert col_meta["hnsw:space"] == "cosine"
    finally:
        store.close()

    # Re-open a fresh store instance pointing to the same persisted directory.
    reopened = ChromaVectorStore(settings=settings)
    try:
        assert reopened.count() == 2

        # Cosine query close to v1 ranks c1 first with similarity ~1.0.
        hits = reopened.query_by_embedding(_basis_vec(0), top_k=2, include_embeddings=True)
        assert len(hits) == 2
        assert hits[0].chunk_id == c1.chunk_id
        assert hits[0].similarity_score > hits[1].similarity_score
        assert hits[0].similarity_score > 0.99
        assert hits[0].embedding is not None and len(hits[0].embedding) == 384

        # Filter by paper_ids and additional metadata where clause.
        p2_hits = reopened.query_by_embedding(_basis_vec(0), paper_ids=[2], top_k=5)
        assert [h.chunk_id for h in p2_hits] == [c2.chunk_id]

        multi_filter_hits = reopened.query_by_embedding(
            _basis_vec(0),
            paper_ids=[1, 2],
            where={"publication_year": 2024},
            top_k=5,
        )
        assert [h.chunk_id for h in multi_filter_hits] == [c1.chunk_id]

        assert reopened.query_by_embedding(_basis_vec(0), paper_ids=[]) == []
        assert reopened.get_chunks(paper_id=1)[0].metadata["title"] == "Transformers Survey"
    finally:
        reopened.close()


def test_chroma_safe_replace_idempotency_and_deletion(tmp_path: Path) -> None:
    """replace_paper_chunks inserts/verifies before pruning obsolete IDs and is idempotent."""
    settings = Settings(data_dir=tmp_path / "data")
    store = ChromaVectorStore(settings=settings)

    try:
        p1_old_0 = _make_chunk(paper_id=1, chunk_index=0, text_body="Shared intro chunk.")
        p1_old_1 = _make_chunk(paper_id=1, chunk_index=1, text_body="Obsolete methods paragraph.")
        p2_keep = _make_chunk(paper_id=2, chunk_index=0, text_body="Other paper chunk stays untouched.")

        store.upsert_chunks(
            [p1_old_0, p1_old_1, p2_keep],
            [_basis_vec(0), _basis_vec(1), _basis_vec(2)],
        )

        # Replace paper 1 with p1_old_0 (unchanged deterministic ID) + new chunk 1.
        p1_new_1 = _make_chunk(paper_id=1, chunk_index=1, text_body="Updated methods paragraph.")
        result = store.replace_paper_chunks(
            1,
            [p1_old_0, p1_new_1],
            [_basis_vec(0), _basis_vec(3)],
        )
        assert result.upserted_count == 2
        assert result.deleted_obsolete_count == 1
        assert set(store.get_paper_chunk_ids(1)) == {p1_old_0.chunk_id, p1_new_1.chunk_id}
        assert store.get_paper_chunk_ids(2) == [p2_keep.chunk_id]

        # Repeating replacement with identical chunks is idempotent (0 obsolete deleted).
        repeat = store.replace_paper_chunks(
            1,
            [p1_old_0, p1_new_1],
            [_basis_vec(0), _basis_vec(3)],
        )
        assert repeat.upserted_count == 2
        assert repeat.deleted_obsolete_count == 0
        assert store.count() == 3

        # Delete paper 1 chunks only.
        assert store.delete_paper_chunks(1) == 2
        assert store.delete_paper_chunks(1) == 0
        assert store.get_paper_chunk_ids(1) == []
        assert store.get_paper_chunk_ids(2) == [p2_keep.chunk_id]
    finally:
        store.close()


def test_chroma_validation_and_failed_replacement_preserves_index(tmp_path: Path) -> None:
    """Validation errors and mid-replacement failures never delete valid existing vectors."""
    settings = Settings(data_dir=tmp_path / "data")
    store = ChromaVectorStore(settings=settings)

    try:
        orig_chunk = _make_chunk(paper_id=10, chunk_index=0, text_body="Original valid vector.")
        store.upsert_chunks([orig_chunk], [_basis_vec(4)])

        # Invalid dimension, NaN, bool component, paper mismatch, count mismatch, empty replace:
        new_chunk = _make_chunk(paper_id=10, chunk_index=0, text_body="Replacement candidate.")
        with pytest.raises(VectorStoreError, match="dimension mismatch"):
            store.replace_paper_chunks(10, [new_chunk], [[0.1, 0.2, 0.3]])

        bad_nan = [float("nan")] + [0.0] * 383
        with pytest.raises(VectorStoreError, match="NaN or Inf"):
            store.replace_paper_chunks(10, [new_chunk], [bad_nan])

        with pytest.raises(VectorStoreError, match="expected paper 10"):
            store.replace_paper_chunks(
                10,
                [_make_chunk(paper_id=99, chunk_index=0, text_body="Wrong owner.")],
                [_basis_vec(1)],
            )

        with pytest.raises(VectorStoreError, match="empty chunk list"):
            store.replace_paper_chunks(10, [], [])

        with pytest.raises(VectorStoreError, match="does not match"):
            store.upsert_chunks([new_chunk], [])

        with pytest.raises(VectorStoreError, match="top_k"):
            store.query_by_embedding(_basis_vec(4), top_k=0)

        # Simulate collection verification failure during replace_paper_chunks -> existing stays!
        class _FailingVerifyCollection:
            def __init__(self, inner: Any) -> None:
                self._inner = inner

            @property
            def metadata(self) -> dict[str, Any]:
                return self._inner.metadata

            def get(self, **kwargs: Any) -> Any:
                # Let initial get_paper_chunk_ids pass; fail verification get(ids=..., include=[]).
                if "ids" in kwargs:
                    return {"ids": []}
                return self._inner.get(**kwargs)

            def upsert(self, **kwargs: Any) -> Any:
                raise RuntimeError("disk full during upsert")

        real_col = store._get_collection()
        store._collection = _FailingVerifyCollection(real_col)
        new_chunk_diff_id = _make_chunk(paper_id=10, chunk_index=1, text_body="Second chunk.")
        with pytest.raises(VectorStoreError, match="Failed during vector upsert"):
            store.replace_paper_chunks(10, [new_chunk_diff_id], [_basis_vec(6)])

        # Restore real collection and confirm original valid chunk is completely preserved.
        store._collection = real_col
        assert store.get_paper_chunk_ids(10) == [orig_chunk.chunk_id]
        assert store.get_chunks(paper_id=10)[0].text == "Original valid vector."
    finally:
        store.close()


def test_chroma_distance_space_mismatch_raises(tmp_path: Path) -> None:
    """Opening a collection configured with non-cosine space raises VectorStoreError."""
    import chromadb

    chroma_dir = tmp_path / "data" / "indexes" / "chroma"
    chroma_dir.mkdir(parents=True, exist_ok=True)
    raw_client = chromadb.PersistentClient(path=str(chroma_dir))
    raw_client.get_or_create_collection(name="research_chunks", metadata={"hnsw:space": "l2"})

    settings = Settings(data_dir=tmp_path / "data")
    store = ChromaVectorStore(settings=settings, client=raw_client)
    with pytest.raises(VectorStoreError, match="distance space 'l2'"):
        store.count()
    store.close()


@pytest.mark.anyio
async def test_chroma_async_wrappers(tmp_path: Path) -> None:
    """Async ChromaVectorStore methods execute cleanly off the event loop."""
    settings = Settings(data_dir=tmp_path / "data")
    store = ChromaVectorStore(settings=settings)
    chunk = _make_chunk(paper_id=5, chunk_index=0, text_body="Async vector store check.")
    try:
        ids = await store.aupsert_chunks([chunk], [_basis_vec(9)])
        assert ids == [chunk.chunk_id]

        fetched = await store.aget_chunks(paper_id=5)
        assert len(fetched) == 1
        assert fetched[0].text == chunk.text

        hits = await store.aquery_by_embedding(_basis_vec(9), paper_ids=[5], top_k=3)
        assert len(hits) == 1
        assert hits[0].chunk_id == chunk.chunk_id

        rep = await store.areplace_paper_chunks(5, [chunk], [_basis_vec(9)])
        assert rep.deleted_obsolete_count == 0

        deleted = await store.adelete_paper_chunks(5)
        assert deleted == 1
    finally:
        store.close()


def test_paper_vector_index_repository_and_additive_init(db_session: Session, tmp_path: Path) -> None:
    """PaperVectorIndex tracks status, sanitizes errors, cascades on Paper delete, and inits additively."""
    project_repo = ProjectRepository(db_session)
    paper_repo = PaperRepository(db_session)
    vector_repo = VectorIndexRepository(db_session)

    project = project_repo.create(name="RAG Index Test", research_topic="Vector Retrieval")
    p1, _ = paper_repo.create_or_get_paper(title="Selected Indexed Paper", doi="10.1000/sel-vec")
    p2, _ = paper_repo.create_or_get_paper(title="Unselected Paper", doi="10.1000/unsel-vec")
    paper_repo.attach_to_project(project_id=project.id, paper_id=p1.id, is_selected=True)
    paper_repo.attach_to_project(project_id=project.id, paper_id=p2.id, is_selected=False)

    with pytest.raises(NotFoundError):
        vector_repo.get_or_create_for_paper(999999)

    rec, created = vector_repo.get_or_create_for_paper(p1.id)
    assert created is True
    assert rec.embedding_status == "pending"
    assert rec.indexed_chunk_count == 0
    assert rec.indexed_at is None

    # 1-to-1 unique constraint prevents duplicate PaperVectorIndex rows per Paper.
    db_session.add(PaperVectorIndex(paper_id=p1.id))
    with pytest.raises(IntegrityError):
        db_session.commit()
    db_session.rollback()

    # Error status sanitizes absolute filesystem paths.
    failed = vector_repo.update_status(
        p1.id,
        embedding_status="failed",
        error_message=r"Failed reading C:\Users\alice\data\chunks.jsonl or /home/alice/secret.txt",
    )
    assert failed.embedding_status == "failed"
    assert r"C:\Users" not in (failed.error_message or "")
    assert "/home/alice" not in (failed.error_message or "")
    assert "<path>" in (failed.error_message or "")

    # Successful status clears previous error and timestamps indexed_at.
    indexed = vector_repo.update_status(
        p1.id,
        embedding_status="indexed",
        indexed_chunk_count=12,
        embedding_model="sentence-transformers/all-MiniLM-L6-v2",
        clear_error=True,
        mark_indexed=True,
    )
    assert indexed.embedding_status == "indexed"
    assert indexed.indexed_chunk_count == 12
    assert indexed.error_message is None
    assert indexed.indexed_at is not None

    vector_repo.update_status(
        p2.id,
        embedding_status="skipped_no_chunks",
        indexed_chunk_count=0,
    )

    selected_rows = vector_repo.list_by_project(project.id, selected_only=True)
    assert [row.paper_id for row in selected_rows] == [p1.id]
    all_rows = vector_repo.list_by_project(project.id, selected_only=False)
    assert [row.paper_id for row in all_rows] == [p1.id, p2.id]

    # Deleting project keeps Paper and PaperVectorIndex intact.
    project_repo.delete(project.id)
    assert vector_repo.get_by_paper_id(p1.id) is not None

    # Deleting canonical Paper cascades to PaperVectorIndex.
    persisted_p1 = db_session.get(Paper, p1.id)
    db_session.delete(persisted_p1)
    db_session.commit()
    assert vector_repo.get_by_paper_id(p1.id) is None

    # Additive init_db on pre-existing DB preserves existing tables/rows and adds paper_vector_indexes.
    legacy_db_path = tmp_path / "legacy_mod4.db"
    engine = init_db(database_url=f"sqlite:///{legacy_db_path.as_posix()}")
    factory = get_session_factory()
    with factory() as s:
        p = PaperRepository(s).create_or_get_paper(title="Existing Paper", doi="10.1000/pre")[0]
        DocumentRepository(s).get_or_create_for_paper(p.id)
        existing_id = p.id

    with engine.begin() as conn:
        conn.execute(text("DROP TABLE paper_vector_indexes"))
    assert "paper_vector_indexes" not in inspect(engine).get_table_names()

    engine_after = init_db(database_url=f"sqlite:///{legacy_db_path.as_posix()}")
    assert "paper_vector_indexes" in inspect(engine_after).get_table_names()
    with get_session_factory()() as s:
        assert s.get(Paper, existing_id) is not None
        assert DocumentRepository(s).get_by_paper_id(existing_id) is not None
