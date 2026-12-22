"""BM25Okapi index builder mapping tokenized chunk positions back to original ChunkRecords."""

from collections.abc import Sequence
from dataclasses import dataclass

from rank_bm25 import BM25Okapi

from app.core.exceptions import BM25Error
from app.ingestion.chunker import ChunkRecord
from app.retrieval.bm25_tokenizer import BM25Tokenizer

_MIN_POSITIVE_IDF = 1e-2


@dataclass(frozen=True)
class BM25Index:
    """In-memory BM25Okapi index paired with immutable positional mappings to ChunkRecords."""

    chunks: tuple[ChunkRecord, ...]
    tokenized_corpus: tuple[list[str], ...]
    chunk_index_by_id: dict[str, int]
    tokenizer: BM25Tokenizer
    bm25: BM25Okapi | None

    @property
    def size(self) -> int:
        """Return total number of indexed ChunkRecord entries."""
        return len(self.chunks)

    @property
    def is_empty(self) -> bool:
        """Return True when the index contains no chunks or no searchable tokens."""
        return self.bm25 is None or len(self.chunks) == 0

    @property
    def chunk_ids(self) -> tuple[str, ...]:
        """Return ordered chunk IDs aligned 1:1 with BM25 corpus indices."""
        return tuple(chunk.chunk_id for chunk in self.chunks)

    def get_chunk(self, corpus_pos: int) -> ChunkRecord:
        """Return the original ChunkRecord at a given BM25 corpus position."""
        return self.chunks[corpus_pos]

    def get_chunk_by_id(self, chunk_id: str) -> ChunkRecord | None:
        """Look up an indexed ChunkRecord by deterministic chunk_id if present."""
        pos = self.chunk_index_by_id.get(chunk_id)
        if pos is None:
            return None
        return self.chunks[pos]


class BM25IndexBuilder:
    """Constructs validated BM25Okapi indexes from ChunkRecords without copying text."""

    def __init__(
        self,
        *,
        tokenizer: BM25Tokenizer | None = None,
        k1: float = 1.5,
        b: float = 0.75,
        epsilon: float = 0.25,
        floor_non_positive_idf: bool = True,
    ) -> None:
        if isinstance(k1, bool) or not isinstance(k1, (int, float)) or k1 < 0:
            raise BM25Error("BM25 parameter k1 must be a non-negative number.")
        if isinstance(b, bool) or not isinstance(b, (int, float)) or not (0.0 <= float(b) <= 1.0):
            raise BM25Error("BM25 parameter b must be between 0.0 and 1.0 inclusive.")
        if isinstance(epsilon, bool) or not isinstance(epsilon, (int, float)) or epsilon < 0:
            raise BM25Error("BM25 parameter epsilon must be a non-negative number.")

        self.tokenizer = tokenizer or BM25Tokenizer()
        self.k1 = float(k1)
        self.b = float(b)
        self.epsilon = float(epsilon)
        self.floor_non_positive_idf = floor_non_positive_idf

    @staticmethod
    def _validate_chunk(chunk: ChunkRecord, position: int) -> None:
        """Validate chunk structure, required IDs, and page provenance."""
        if not isinstance(chunk, ChunkRecord):
            raise BM25Error(
                f"BM25 corpus item at index {position} must be a ChunkRecord, "
                f"got {type(chunk).__name__}."
            )
        if not isinstance(chunk.chunk_id, str) or not chunk.chunk_id.strip():
            raise BM25Error(f"Chunk at index {position} is missing a valid chunk_id.")
        if not isinstance(chunk.text, str):
            raise BM25Error(f"Chunk '{chunk.chunk_id}' has non-string text.")
        if chunk.page_end < chunk.page_start:
            raise BM25Error(
                f"Chunk '{chunk.chunk_id}' has invalid page range "
                f"({chunk.page_start}..{chunk.page_end})."
            )
        if not isinstance(chunk.title, str) or not chunk.title.strip():
            raise BM25Error(f"Chunk '{chunk.chunk_id}' is missing a valid paper title.")

    def build(self, chunks: Sequence[ChunkRecord]) -> BM25Index:
        """Build a BM25Index from ChunkRecords while preserving 1:1 chunk references."""
        if chunks is None or isinstance(chunks, (str, bytes)):
            raise BM25Error("BM25IndexBuilder.build expects a sequence of ChunkRecord items.")

        chunk_list: list[ChunkRecord] = []
        tokenized_docs: list[list[str]] = []
        chunk_index_by_id: dict[str, int] = {}
        total_tokens = 0

        for pos, chunk in enumerate(chunks):
            self._validate_chunk(chunk, pos)
            if chunk.chunk_id in chunk_index_by_id:
                raise BM25Error(
                    f"Duplicate chunk_id '{chunk.chunk_id}' found at corpus position {pos}."
                )

            try:
                tokens = self.tokenizer.tokenize(chunk.text)
            except BM25Error:
                raise
            except Exception as exc:
                raise BM25Error(
                    f"Tokenizer failed for chunk '{chunk.chunk_id}': {exc}"
                ) from exc

            chunk_index_by_id[chunk.chunk_id] = pos
            chunk_list.append(chunk)
            tokenized_docs.append(tokens)
            total_tokens += len(tokens)

        if not chunk_list or total_tokens == 0:
            return BM25Index(
                chunks=tuple(chunk_list),
                tokenized_corpus=tuple(tokenized_docs),
                chunk_index_by_id=chunk_index_by_id,
                tokenizer=self.tokenizer,
                bm25=None,
            )

        # Pass pre-tokenized lists directly so rank_bm25 does not spawn multiprocessing pools.
        bm25 = BM25Okapi(
            tokenized_docs,
            tokenizer=None,
            k1=self.k1,
            b=self.b,
            epsilon=self.epsilon,
        )

        # Guard tiny 1-2 doc or 50%-df cases where ATIRE BM25Okapi assigns 0 or negative IDF
        # even to valid matching terms. Distinct terms in multi-doc corpora remain untouched.
        if self.floor_non_positive_idf:
            for term, idf_val in bm25.idf.items():
                if idf_val <= 0.0:
                    bm25.idf[term] = _MIN_POSITIVE_IDF

        return BM25Index(
            chunks=tuple(chunk_list),
            tokenized_corpus=tuple(tokenized_docs),
            chunk_index_by_id=chunk_index_by_id,
            tokenizer=self.tokenizer,
            bm25=bm25,
        )
