"""Persistent ChromaDB vector store and ChunkRecord scalar metadata adapter."""

from collections.abc import Sequence
from dataclasses import dataclass
import math
from pathlib import Path
import threading
from typing import Any

from starlette.concurrency import run_in_threadpool

from app.core.config import Settings, get_settings
from app.core.exceptions import VectorStoreError
from app.core.logging import get_logger
from app.ingestion.chunker import ChunkRecord

logger = get_logger(__name__)

ChromaScalar = str | int | float | bool


@dataclass(frozen=True)
class StoredVectorRecord:
    """Chunk text and metadata retrieved from ChromaDB (with optional vector)."""

    chunk_id: str
    text: str
    metadata: dict[str, ChromaScalar]
    embedding: list[float] | None = None


@dataclass(frozen=True)
class VectorSearchHit:
    """Similarity search hit returned by ChromaDB cosine-distance query."""

    chunk_id: str
    text: str
    distance: float
    similarity_score: float
    metadata: dict[str, ChromaScalar]
    embedding: list[float] | None = None


@dataclass(frozen=True)
class VectorReplaceResult:
    """Outcome summary of safe idempotent paper chunk replacement in ChromaDB."""

    paper_id: int
    upserted_count: int
    deleted_obsolete_count: int
    chunk_ids: list[str]


def chunk_to_chroma_metadata(chunk: ChunkRecord) -> dict[str, ChromaScalar]:
    """Adapt a Module 4 ChunkRecord into ChromaDB-compatible scalar metadata.

    - Preserves scalar provenance fields (paper_id, chunk_index, title,
      page_start, page_end, doi, publication_year, source, char_count,
      word_count, chunk_version).
    - Omits None or empty optional values.
    - Excludes non-scalar fields (such as source_ids list/dict structures),
      leaving the Module 4 JSONL file as the full source of truth.
    """
    metadata: dict[str, ChromaScalar] = {
        "paper_id": int(chunk.paper_id),
        "chunk_index": int(chunk.chunk_index),
        "page_start": int(chunk.page_start),
        "page_end": int(chunk.page_end),
        "char_count": int(chunk.char_count),
        "word_count": int(chunk.word_count),
        "chunk_version": str(chunk.chunk_version),
    }

    if chunk.title and chunk.title.strip():
        metadata["title"] = chunk.title.strip()
    if chunk.doi and chunk.doi.strip():
        metadata["doi"] = chunk.doi.strip()
    if chunk.publication_year is not None:
        metadata["publication_year"] = int(chunk.publication_year)
    if chunk.source and chunk.source.strip():
        metadata["source"] = chunk.source.strip()

    for key, value in metadata.items():
        if value is None or not isinstance(value, (str, int, float, bool)):
            raise VectorStoreError(
                f"Invalid metadata type for key '{key}': {type(value).__name__}"
            )
    return metadata


def _build_where_filter(
    *,
    paper_ids: Sequence[int] | None = None,
    where: dict[str, Any] | None = None,
) -> tuple[dict[str, Any] | None, bool]:
    """Merge optional paper_ids filter with an arbitrary Chroma where clause.

    Returns `(combined_where, is_empty_selection)`.
    """
    paper_clause: dict[str, Any] | None = None
    if paper_ids is not None:
        unique_ids = list(dict.fromkeys(int(pid) for pid in paper_ids))
        if not unique_ids:
            return None, True
        if len(unique_ids) == 1:
            paper_clause = {"paper_id": unique_ids[0]}
        else:
            paper_clause = {"paper_id": {"$in": unique_ids}}

    if paper_clause is not None and where is not None:
        return {"$and": [paper_clause, where]}, False
    if paper_clause is not None:
        return paper_clause, False
    return where, False


def _extract_optional_embedding(raw_embeddings: Any, index: int) -> list[float] | None:
    """Safely extract an embedding row from Chroma's list or numpy array output."""
    if raw_embeddings is None or len(raw_embeddings) <= index:
        return None
    row = raw_embeddings[index]
    return [float(x) for x in row]


class ChromaVectorStore:
    """Manages persistent ChromaDB vector storage with cosine similarity."""

    def __init__(
        self,
        settings: Settings | None = None,
        *,
        persist_directory: Path | None = None,
        collection_name: str | None = None,
        expected_dimension: int | None = None,
        client: Any | None = None,
    ) -> None:
        self.settings = settings or get_settings()
        self.persist_directory = persist_directory or self.settings.chroma_dir
        self.collection_name = collection_name or self.settings.chroma_collection_name
        self.expected_dimension = (
            expected_dimension
            if expected_dimension is not None
            else self.settings.embedding_dimension
        )
        self.distance_space = self.settings.chroma_distance_space
        self._client: Any | None = client
        self._collection: Any | None = None
        self._init_lock = threading.Lock()

    @property
    def is_initialized(self) -> bool:
        """Return True once the persistent Chroma client and collection are open."""
        return self._collection is not None

    def _get_collection(self) -> Any:
        """Lazily initialize PersistentClient and open the cosine-configured collection."""
        if self._collection is not None:
            return self._collection

        with self._init_lock:
            if self._collection is None:
                try:
                    if self._client is None:
                        import chromadb

                        self.persist_directory.mkdir(parents=True, exist_ok=True)
                        self._client = chromadb.PersistentClient(
                            path=str(self.persist_directory)
                        )

                    collection = self._client.get_or_create_collection(
                        name=self.collection_name,
                        metadata={"hnsw:space": self.distance_space},
                    )
                    col_meta = getattr(collection, "metadata", None) or {}
                    configured_space = col_meta.get("hnsw:space")
                    if configured_space and configured_space != self.distance_space:
                        raise VectorStoreError(
                            f"Chroma collection '{self.collection_name}' uses distance space "
                            f"'{configured_space}', expected '{self.distance_space}'."
                        )
                    self._collection = collection
                except VectorStoreError:
                    raise
                except Exception as exc:
                    raise VectorStoreError(
                        f"Failed to initialize ChromaDB collection '{self.collection_name}': {type(exc).__name__}"
                    ) from exc

        return self._collection

    def _validate_vector(self, raw_vector: Sequence[float], index_label: str) -> list[float]:
        """Validate embedding dimensionality and finite numeric values."""
        if isinstance(raw_vector, (str, bytes)):
            raise VectorStoreError(f"Invalid embedding type for {index_label}.")

        if len(raw_vector) != self.expected_dimension:
            raise VectorStoreError(
                f"Embedding dimension mismatch for {index_label}: "
                f"expected {self.expected_dimension}, got {len(raw_vector)}."
            )

        floats: list[float] = []
        for component in raw_vector:
            if isinstance(component, bool):
                raise VectorStoreError(f"Embedding for {index_label} contains non-numeric bool value.")
            value = float(component)
            if not math.isfinite(value):
                raise VectorStoreError(f"Embedding for {index_label} contains NaN or Inf.")
            floats.append(value)
        return floats

    def _prepare_upsert_payload(
        self,
        chunks: Sequence[ChunkRecord],
        embeddings: Sequence[Sequence[float]],
        *,
        expected_paper_id: int | None = None,
    ) -> tuple[list[str], list[list[float]], list[str], list[dict[str, ChromaScalar]]]:
        """Validate chunks, embeddings, IDs, and scalar metadata before Chroma writes."""
        if len(chunks) != len(embeddings):
            raise VectorStoreError(
                f"Chunk count ({len(chunks)}) does not match embedding count ({len(embeddings)})."
            )

        ids: list[str] = []
        vectors: list[list[float]] = []
        documents: list[str] = []
        metadatas: list[dict[str, ChromaScalar]] = []
        seen_ids: set[str] = set()

        for idx, (chunk, embedding) in enumerate(zip(chunks, embeddings)):
            if expected_paper_id is not None and chunk.paper_id != expected_paper_id:
                raise VectorStoreError(
                    f"Chunk '{chunk.chunk_id}' belongs to paper {chunk.paper_id}, "
                    f"expected paper {expected_paper_id}."
                )
            if not chunk.chunk_id or not chunk.chunk_id.strip():
                raise VectorStoreError(f"Chunk at index {idx} has an empty chunk_id.")
            if chunk.chunk_id in seen_ids:
                raise VectorStoreError(f"Duplicate chunk_id in batch: '{chunk.chunk_id}'.")
            if not chunk.text or not chunk.text.strip():
                raise VectorStoreError(f"Chunk '{chunk.chunk_id}' has empty text.")

            seen_ids.add(chunk.chunk_id)
            ids.append(chunk.chunk_id)
            vectors.append(self._validate_vector(embedding, f"chunk '{chunk.chunk_id}'"))
            documents.append(chunk.text)
            metadatas.append(chunk_to_chroma_metadata(chunk))

        return ids, vectors, documents, metadatas

    def count(self) -> int:
        """Return total number of stored chunk vectors in the collection."""
        collection = self._get_collection()
        try:
            return int(collection.count())
        except Exception as exc:
            raise VectorStoreError(f"Failed to count ChromaDB records: {type(exc).__name__}") from exc

    def upsert_chunks(
        self,
        chunks: Sequence[ChunkRecord],
        embeddings: Sequence[Sequence[float]],
    ) -> list[str]:
        """Validate and upsert chunk records, vectors, and scalar metadata."""
        if not chunks:
            if embeddings:
                raise VectorStoreError(
                    f"Chunk count (0) does not match embedding count ({len(embeddings)})."
                )
            return []

        ids, vectors, documents, metadatas = self._prepare_upsert_payload(chunks, embeddings)
        collection = self._get_collection()
        try:
            collection.upsert(
                ids=ids,
                embeddings=vectors,
                documents=documents,
                metadatas=metadatas,
            )
            return ids
        except Exception as exc:
            raise VectorStoreError(
                f"Failed to upsert {len(ids)} chunks into ChromaDB: {type(exc).__name__}"
            ) from exc

    def get_paper_chunk_ids(self, paper_id: int) -> list[str]:
        """Return all chunk IDs currently stored in ChromaDB for a paper."""
        collection = self._get_collection()
        try:
            result = collection.get(where={"paper_id": int(paper_id)}, include=[])
            return [str(cid) for cid in (result.get("ids") or [])]
        except Exception as exc:
            raise VectorStoreError(
                f"Failed to list chunk IDs for paper {paper_id}: {type(exc).__name__}"
            ) from exc

    def get_chunks(
        self,
        *,
        ids: Sequence[str] | None = None,
        paper_id: int | None = None,
        where: dict[str, Any] | None = None,
        include_embeddings: bool = False,
    ) -> list[StoredVectorRecord]:
        """Retrieve chunk documents, scalar metadata, and optional vectors from ChromaDB."""
        combined_where, is_empty = _build_where_filter(
            paper_ids=[paper_id] if paper_id is not None else None,
            where=where,
        )
        if is_empty:
            return []
        if ids is not None and len(ids) == 0:
            return []

        include_fields = ["metadatas", "documents"]
        if include_embeddings:
            include_fields.append("embeddings")

        collection = self._get_collection()
        try:
            kwargs: dict[str, Any] = {"include": include_fields}
            if ids is not None:
                kwargs["ids"] = list(ids)
            if combined_where is not None:
                kwargs["where"] = combined_where
            result = collection.get(**kwargs)
        except Exception as exc:
            raise VectorStoreError(
                f"Failed to fetch chunks from ChromaDB: {type(exc).__name__}"
            ) from exc

        res_ids = result.get("ids") or []
        res_docs = result.get("documents") or []
        res_metas = result.get("metadatas") or []
        res_embs = result.get("embeddings")

        records: list[StoredVectorRecord] = []
        for idx, chunk_id in enumerate(res_ids):
            text = res_docs[idx] if idx < len(res_docs) and res_docs[idx] is not None else ""
            raw_meta = res_metas[idx] if idx < len(res_metas) and res_metas[idx] is not None else {}
            records.append(
                StoredVectorRecord(
                    chunk_id=str(chunk_id),
                    text=str(text),
                    metadata=dict(raw_meta),
                    embedding=(
                        _extract_optional_embedding(res_embs, idx)
                        if include_embeddings
                        else None
                    ),
                )
            )
        return records

    def delete_paper_chunks(self, paper_id: int) -> int:
        """Delete all indexed chunks belonging to paper_id and return deleted count."""
        existing_ids = self.get_paper_chunk_ids(paper_id)
        if not existing_ids:
            return 0

        collection = self._get_collection()
        try:
            collection.delete(ids=existing_ids)
            return len(existing_ids)
        except Exception as exc:
            raise VectorStoreError(
                f"Failed to delete chunks for paper {paper_id}: {type(exc).__name__}"
            ) from exc

    def replace_paper_chunks(
        self,
        paper_id: int,
        chunks: Sequence[ChunkRecord],
        embeddings: Sequence[Sequence[float]],
    ) -> VectorReplaceResult:
        """Safely replace a paper's indexed vectors: upsert first, verify, then prune obsolete IDs.

        Never deletes valid existing vectors before replacement vectors are validated,
        inserted, and verified in ChromaDB.
        """
        if not chunks:
            raise VectorStoreError(
                f"Cannot replace vectors for paper {paper_id} with an empty chunk list."
            )

        # Step 1: Validate all chunks, dimensions, and metadata before touching ChromaDB.
        ids, vectors, documents, metadatas = self._prepare_upsert_payload(
            chunks,
            embeddings,
            expected_paper_id=paper_id,
        )

        # Step 2: Snapshot existing chunk IDs before inserting new ones.
        previous_ids = set(self.get_paper_chunk_ids(paper_id))
        collection = self._get_collection()

        # Step 3: Upsert replacement vectors first (existing chunks stay intact if this fails).
        try:
            collection.upsert(
                ids=ids,
                embeddings=vectors,
                documents=documents,
                metadatas=metadatas,
            )
        except Exception as exc:
            raise VectorStoreError(
                f"Failed during vector upsert for paper {paper_id}: {type(exc).__name__}"
            ) from exc

        # Step 4: Verify all replacement chunk IDs exist in ChromaDB before pruning obsolete IDs.
        try:
            verified = collection.get(ids=ids, include=[])
            verified_ids = set(str(cid) for cid in (verified.get("ids") or []))
        except Exception as exc:
            raise VectorStoreError(
                f"Failed to verify inserted chunks for paper {paper_id}: {type(exc).__name__}"
            ) from exc

        if verified_ids != set(ids):
            raise VectorStoreError(
                f"Vector verification failed for paper {paper_id}: "
                f"expected {len(ids)} chunks, verified {len(verified_ids)}."
            )

        # Step 5: Remove only obsolete IDs that are no longer part of the new chunk set.
        obsolete_ids = sorted(previous_ids - set(ids))
        if obsolete_ids:
            try:
                collection.delete(ids=obsolete_ids)
            except Exception as exc:
                raise VectorStoreError(
                    f"Replaced vectors for paper {paper_id}, but failed removing {len(obsolete_ids)} "
                    f"obsolete chunk(s): {type(exc).__name__}"
                ) from exc

        return VectorReplaceResult(
            paper_id=paper_id,
            upserted_count=len(ids),
            deleted_obsolete_count=len(obsolete_ids),
            chunk_ids=ids,
        )

    def query_by_embedding(
        self,
        query_embedding: Sequence[float],
        *,
        top_k: int | None = None,
        where: dict[str, Any] | None = None,
        paper_ids: Sequence[int] | None = None,
        include_embeddings: bool = False,
    ) -> list[VectorSearchHit]:
        """Run cosine-distance nearest-neighbor search with optional metadata filters."""
        validated_query = self._validate_vector(query_embedding, "query_embedding")
        resolved_top_k = (
            top_k if top_k is not None else self.settings.retrieval_default_top_k
        )
        if resolved_top_k < 1:
            raise VectorStoreError("top_k must be at least 1.")

        combined_where, is_empty = _build_where_filter(paper_ids=paper_ids, where=where)
        if is_empty:
            return []

        collection = self._get_collection()
        try:
            total = int(collection.count())
            if total == 0:
                return []

            include_fields = ["metadatas", "documents", "distances"]
            if include_embeddings:
                include_fields.append("embeddings")

            kwargs: dict[str, Any] = {
                "query_embeddings": [validated_query],
                "n_results": min(resolved_top_k, total),
                "include": include_fields,
            }
            if combined_where is not None:
                kwargs["where"] = combined_where

            result = collection.query(**kwargs)
        except Exception as exc:
            raise VectorStoreError(
                f"ChromaDB similarity query failed: {type(exc).__name__}"
            ) from exc

        batch_ids = (result.get("ids") or [[]])[0]
        batch_docs = (result.get("documents") or [[]])[0]
        batch_metas = (result.get("metadatas") or [[]])[0]
        batch_dists = (result.get("distances") or [[]])[0]
        raw_embs = result.get("embeddings")
        batch_embs = raw_embs[0] if raw_embs is not None and len(raw_embs) > 0 else None

        hits: list[VectorSearchHit] = []
        for idx, chunk_id in enumerate(batch_ids):
            distance = float(batch_dists[idx]) if idx < len(batch_dists) else 1.0
            similarity = 1.0 - distance
            text = batch_docs[idx] if idx < len(batch_docs) and batch_docs[idx] is not None else ""
            meta = batch_metas[idx] if idx < len(batch_metas) and batch_metas[idx] is not None else {}
            hits.append(
                VectorSearchHit(
                    chunk_id=str(chunk_id),
                    text=str(text),
                    distance=distance,
                    similarity_score=similarity,
                    metadata=dict(meta),
                    embedding=(
                        _extract_optional_embedding(batch_embs, idx)
                        if include_embeddings
                        else None
                    ),
                )
            )
        return hits

    def close(self) -> None:
        """Close the ChromaDB client cleanly using its official refcounted close()."""
        with self._init_lock:
            client = self._client
            self._collection = None
            self._client = None
            if client is not None and callable(getattr(client, "close", None)):
                try:
                    client.close()
                except Exception:
                    pass

    async def aupsert_chunks(
        self,
        chunks: Sequence[ChunkRecord],
        embeddings: Sequence[Sequence[float]],
    ) -> list[str]:
        """Non-blocking async wrapper running upsert_chunks in a worker threadpool."""
        return await run_in_threadpool(self.upsert_chunks, chunks, embeddings)

    async def aget_chunks(
        self,
        *,
        ids: Sequence[str] | None = None,
        paper_id: int | None = None,
        where: dict[str, Any] | None = None,
        include_embeddings: bool = False,
    ) -> list[StoredVectorRecord]:
        """Non-blocking async wrapper running get_chunks in a worker threadpool."""
        return await run_in_threadpool(
            self.get_chunks,
            ids=ids,
            paper_id=paper_id,
            where=where,
            include_embeddings=include_embeddings,
        )

    async def adelete_paper_chunks(self, paper_id: int) -> int:
        """Non-blocking async wrapper running delete_paper_chunks in a worker threadpool."""
        return await run_in_threadpool(self.delete_paper_chunks, paper_id)

    async def areplace_paper_chunks(
        self,
        paper_id: int,
        chunks: Sequence[ChunkRecord],
        embeddings: Sequence[Sequence[float]],
    ) -> VectorReplaceResult:
        """Non-blocking async wrapper running replace_paper_chunks in a worker threadpool."""
        return await run_in_threadpool(
            self.replace_paper_chunks,
            paper_id,
            chunks,
            embeddings,
        )

    async def aquery_by_embedding(
        self,
        query_embedding: Sequence[float],
        *,
        top_k: int | None = None,
        where: dict[str, Any] | None = None,
        paper_ids: Sequence[int] | None = None,
        include_embeddings: bool = False,
    ) -> list[VectorSearchHit]:
        """Non-blocking async wrapper running query_by_embedding in a worker threadpool."""
        return await run_in_threadpool(
            self.query_by_embedding,
            query_embedding,
            top_k=top_k,
            where=where,
            paper_ids=paper_ids,
            include_embeddings=include_embeddings,
        )
