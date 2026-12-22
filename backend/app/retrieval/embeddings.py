"""Lazy-loaded Sentence Transformers embedding service with batching and normalization."""

from collections.abc import Callable, Sequence
import math
import threading
from typing import Any, Protocol

from starlette.concurrency import run_in_threadpool

from app.core.config import Settings, get_settings
from app.core.exceptions import EmbeddingError
from app.core.logging import get_logger

logger = get_logger(__name__)


class SentenceEncoderProtocol(Protocol):
    """Minimal protocol satisfied by SentenceTransformer and offline test doubles."""

    def encode(
        self,
        sentences: list[str],
        *,
        batch_size: int = 32,
        normalize_embeddings: bool = True,
        convert_to_numpy: bool = True,
        show_progress_bar: bool = False,
    ) -> Any:
        """Encode a list of input strings into dense vectors."""


def _l2_normalize_vector(raw_vector: Sequence[float]) -> list[float]:
    """Convert a vector to float list and L2-normalize it to unit length."""
    floats = [float(x) for x in raw_vector]
    if any(math.isnan(x) or math.isinf(x) for x in floats):
        raise EmbeddingError("Embedding model produced NaN or infinite values.")

    norm = math.sqrt(sum(x * x for x in floats))
    if norm == 0.0:
        raise EmbeddingError("Embedding model produced a zero-norm vector.")

    # Skip rescaling if already unit-length within floating-point tolerance.
    if abs(norm - 1.0) <= 1e-6:
        return floats
    return [x / norm for x in floats]


class EmbeddingService:
    """Generates normalized 384-dimensional embeddings lazily via Sentence Transformers."""

    def __init__(
        self,
        settings: Settings | None = None,
        *,
        model: SentenceEncoderProtocol | None = None,
        model_loader: Callable[[], SentenceEncoderProtocol] | None = None,
    ) -> None:
        self.settings = settings or get_settings()
        self._model: SentenceEncoderProtocol | None = model
        self._model_loader = model_loader
        self._load_lock = threading.Lock()

    @property
    def is_loaded(self) -> bool:
        """Return True once the underlying embedding model has been initialized."""
        return self._model is not None

    @property
    def model_name(self) -> str:
        """Return configured embedding model identifier."""
        return self.settings.embedding_model_name

    @property
    def dimension(self) -> int:
        """Return configured embedding dimensionality."""
        return self.settings.embedding_dimension

    def _default_model_loader(self) -> SentenceEncoderProtocol:
        """Lazily import SentenceTransformer and load configured model weights."""
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as exc:
            raise EmbeddingError(
                "sentence-transformers is not installed in the active environment."
            ) from exc

        logger.info(
            "Loading embedding model '%s' (device=%s)",
            self.settings.embedding_model_name,
            self.settings.embedding_device or "auto",
        )
        kwargs: dict[str, Any] = {}
        if self.settings.embedding_device:
            kwargs["device"] = self.settings.embedding_device

        return SentenceTransformer(self.settings.embedding_model_name, **kwargs)

    def _get_or_load_model(self) -> SentenceEncoderProtocol:
        """Thread-safe lazy initialization and dimension check for the encoder model."""
        if self._model is not None:
            return self._model

        with self._load_lock:
            if self._model is None:
                loader = self._model_loader or self._default_model_loader
                try:
                    loaded = loader()
                except EmbeddingError:
                    raise
                except Exception as exc:
                    raise EmbeddingError(
                        f"Failed to load embedding model '{self.settings.embedding_model_name}': {type(exc).__name__}"
                    ) from exc

                get_dim = getattr(loaded, "get_sentence_embedding_dimension", None)
                if callable(get_dim):
                    reported_dim = get_dim()
                    if (
                        isinstance(reported_dim, int)
                        and reported_dim != self.settings.embedding_dimension
                    ):
                        raise EmbeddingError(
                            f"Embedding model dimension mismatch: expected {self.settings.embedding_dimension}, "
                            f"got {reported_dim}."
                        )

                self._model = loaded
        return self._model

    def embed_texts(self, texts: Sequence[str]) -> list[list[float]]:
        """Encode a sequence of non-empty strings into validated embedding vectors."""
        if not texts:
            return []

        cleaned_texts: list[str] = []
        for idx, item in enumerate(texts):
            if not isinstance(item, str) or not item.strip():
                raise EmbeddingError(
                    f"Cannot embed empty or non-string text at batch index {idx}."
                )
            cleaned_texts.append(item.strip())

        model = self._get_or_load_model()
        batch_size = self.settings.embedding_batch_size
        expected_dim = self.settings.embedding_dimension
        should_normalize = self.settings.embedding_normalize

        all_vectors: list[list[float]] = []
        for start in range(0, len(cleaned_texts), batch_size):
            batch = cleaned_texts[start : start + batch_size]
            try:
                raw_output = model.encode(
                    batch,
                    batch_size=batch_size,
                    normalize_embeddings=should_normalize,
                    convert_to_numpy=True,
                    show_progress_bar=False,
                )
            except EmbeddingError:
                raise
            except Exception as exc:
                raise EmbeddingError(
                    f"Embedding inference failed ({type(exc).__name__})."
                ) from exc

            rows = raw_output.tolist() if hasattr(raw_output, "tolist") else list(raw_output)
            if len(rows) != len(batch):
                raise EmbeddingError(
                    f"Embedding batch count mismatch: expected {len(batch)}, got {len(rows)}."
                )

            for row in rows:
                vec = (
                    _l2_normalize_vector(row)
                    if should_normalize
                    else [float(x) for x in row]
                )
                if len(vec) != expected_dim:
                    raise EmbeddingError(
                        f"Embedding vector dimension mismatch: expected {expected_dim}, got {len(vec)}."
                    )
                all_vectors.append(vec)

        return all_vectors

    def embed_query(self, query: str) -> list[float]:
        """Encode a single non-empty search query into a validated embedding vector."""
        if not isinstance(query, str) or not query.strip():
            raise EmbeddingError("Search query cannot be empty.")
        return self.embed_texts([query])[0]

    async def aembed_texts(self, texts: Sequence[str]) -> list[list[float]]:
        """Non-blocking async wrapper running embed_texts in a worker threadpool."""
        return await run_in_threadpool(self.embed_texts, texts)

    async def aembed_query(self, query: str) -> list[float]:
        """Non-blocking async wrapper running embed_query in a worker threadpool."""
        return await run_in_threadpool(self.embed_query, query)
