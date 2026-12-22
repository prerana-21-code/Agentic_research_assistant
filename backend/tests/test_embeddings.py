"""Unit tests for Module 5 Phase 1: Settings defaults and lazy EmbeddingService."""

import asyncio
import hashlib
import math
from pathlib import Path

import pytest

from app.core.config import Settings
from app.core.exceptions import EmbeddingError
from app.retrieval.embeddings import EmbeddingService


class _FakeEncoder:
    """Deterministic offline encoder producing 384-d vectors without Hugging Face weights."""

    def __init__(self, *, dim: int = 384, normalize_output: bool = False) -> None:
        self.dim = dim
        self.normalize_output = normalize_output
        self.calls: list[list[str]] = []

    def get_sentence_embedding_dimension(self) -> int:
        return self.dim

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
            digest = hashlib.sha256(text.encode("utf-8")).digest()
            raw = [
                ((digest[i % len(digest)] + (i % 17)) / 255.0) + 0.05
                for i in range(self.dim)
            ]
            if self.normalize_output and normalize_embeddings:
                norm = math.sqrt(sum(x * x for x in raw))
                raw = [x / norm for x in raw]
            vectors.append(raw)
        return vectors


def test_module5_settings_defaults(tmp_path: Path, monkeypatch) -> None:
    """Settings must expose Module 5 defaults for all-MiniLM-L6-v2 and ChromaDB."""
    monkeypatch.setenv("EMBEDDING_DEVICE", "   ")
    settings = Settings(data_dir=tmp_path / "data")

    assert settings.embedding_model_name == "sentence-transformers/all-MiniLM-L6-v2"
    assert settings.embedding_dimension == 384
    assert settings.embedding_batch_size == 32
    assert settings.embedding_normalize is True
    assert settings.embedding_device is None
    assert settings.chroma_collection_name == "research_chunks"
    assert settings.chroma_distance_space == "cosine"
    assert settings.chroma_dir == tmp_path / "data" / "indexes" / "chroma"


def test_embedding_service_lazy_loading_and_empty_input(tmp_path: Path) -> None:
    """Model loader must not run on init or empty batches, and should load once on use."""
    load_count = {"count": 0}
    encoder = _FakeEncoder(dim=384)

    def loader() -> _FakeEncoder:
        load_count["count"] += 1
        return encoder

    service = EmbeddingService(
        settings=Settings(data_dir=tmp_path / "data"),
        model_loader=loader,
    )

    assert service.is_loaded is False
    assert service.embed_texts([]) == []
    assert load_count["count"] == 0
    assert service.is_loaded is False

    vecs = service.embed_texts(["Hybrid retrieval with BM25 and dense vectors."])
    assert load_count["count"] == 1
    assert service.is_loaded is True
    assert len(vecs) == 1

    # Subsequent calls reuse the already-loaded instance.
    service.embed_query("What is Reciprocal Rank Fusion?")
    assert load_count["count"] == 1


def test_embedding_service_batching_384d_and_l2_normalization(tmp_path: Path) -> None:
    """Produces unit-normalized 384-d vectors in configured batches preserving order."""
    encoder = _FakeEncoder(dim=384, normalize_output=False)
    service = EmbeddingService(
        settings=Settings(
            data_dir=tmp_path / "data",
            embedding_batch_size=2,
            embedding_normalize=True,
        ),
        model=encoder,
    )

    texts = [
        "Chunk zero on dense retrieval.",
        "Chunk one on sparse BM25 scoring.",
        "Chunk two on Reciprocal Rank Fusion.",
        "Chunk three on RAG grounding.",
        "Chunk four on citation verification.",
    ]
    vectors = service.embed_texts(texts)

    assert len(vectors) == 5
    assert [len(batch) for batch in encoder.calls] == [2, 2, 1]
    assert [item for batch in encoder.calls for item in batch] == texts

    for vec in vectors:
        assert len(vec) == 384
        norm = math.sqrt(sum(x * x for x in vec))
        assert math.isclose(norm, 1.0, rel_tol=1e-6)

    q_vec = service.embed_query("Reciprocal Rank Fusion")
    assert len(q_vec) == 384
    assert math.isclose(math.sqrt(sum(x * x for x in q_vec)), 1.0, rel_tol=1e-6)


def test_embedding_service_async_wrappers(tmp_path: Path) -> None:
    """Async wrappers execute inference off the event loop and return normalized vectors."""
    service = EmbeddingService(
        settings=Settings(data_dir=tmp_path / "data"),
        model=_FakeEncoder(dim=384, normalize_output=True),
    )

    async def run() -> tuple[list[list[float]], list[float]]:
        docs = await service.aembed_texts(["Doc A", "Doc B"])
        q = await service.aembed_query("Query C")
        return docs, q

    docs_vecs, q_vec = asyncio.run(run())
    assert len(docs_vecs) == 2
    assert len(docs_vecs[0]) == 384
    assert len(q_vec) == 384


def test_embedding_service_validation_and_error_handling(tmp_path: Path) -> None:
    """Invalid inputs, dimension mismatches, zero vectors, and encoder errors raise EmbeddingError."""
    service = EmbeddingService(
        settings=Settings(data_dir=tmp_path / "data"),
        model=_FakeEncoder(dim=384),
    )

    with pytest.raises(EmbeddingError, match="empty"):
        service.embed_query("   ")

    with pytest.raises(EmbeddingError, match="batch index 1"):
        service.embed_texts(["Valid text", "   "])

    # Dimension mismatch reported by model loader
    bad_dim_service = EmbeddingService(
        settings=Settings(data_dir=tmp_path / "data", embedding_dimension=384),
        model_loader=lambda: _FakeEncoder(dim=768),
    )
    with pytest.raises(EmbeddingError, match="dimension mismatch"):
        bad_dim_service.embed_query("test")

    # Zero-norm vector when normalization is required
    class _ZeroEncoder:
        def encode(self, sentences, **_kwargs):
            return [[0.0] * 384 for _ in sentences]

    zero_service = EmbeddingService(
        settings=Settings(data_dir=tmp_path / "data"),
        model=_ZeroEncoder(),
    )
    with pytest.raises(EmbeddingError, match="zero-norm"):
        zero_service.embed_query("test")

    # Unexpected runtime exception wrapped cleanly in EmbeddingError
    class _BrokenEncoder:
        def encode(self, _sentences, **_kwargs):
            raise RuntimeError("boom")

    broken_service = EmbeddingService(
        settings=Settings(data_dir=tmp_path / "data"),
        model=_BrokenEncoder(),
    )
    with pytest.raises(EmbeddingError, match="RuntimeError"):
        broken_service.embed_query("test")
