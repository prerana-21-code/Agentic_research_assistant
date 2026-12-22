"""Sentence-aware character-bounded chunking and atomic JSONL persistence."""

from dataclasses import dataclass
import hashlib
import os
from pathlib import Path
import re
from typing import Any

from pydantic import BaseModel, Field
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session

from app.core.config import Settings, get_settings
from app.core.exceptions import IngestionError
from app.core.logging import get_logger
from app.database.models import PaperDocument
from app.database.repositories.document_repo import DocumentRepository
from app.ingestion.text_cleaner import CleanedPage

logger = get_logger(__name__)

CHUNK_FORMAT_VERSION = "1.0"

# Abbreviations and patterns that end with '.' without ending a sentence.
_ABBREVIATIONS = {
    "al.",
    "approx.",
    "cf.",
    "ch.",
    "dr.",
    "e.g.",
    "eq.",
    "eqs.",
    "et al.",
    "etc.",
    "fig.",
    "figs.",
    "i.e.",
    "mr.",
    "mrs.",
    "ms.",
    "no.",
    "pp.",
    "prof.",
    "ref.",
    "refs.",
    "sec.",
    "tab.",
    "vol.",
    "vs.",
}
_TWO_WORD_ABBREV_RE = re.compile(r"\bet\s+al\.$", re.IGNORECASE)
_SINGLE_INITIAL_RE = re.compile(r"(?:^|\s)[A-Z]\.$")
_DECIMAL_OR_URL_DOT_RE = re.compile(r"(?:\d\.\d|https?://|doi\.org)", re.IGNORECASE)
_CANDIDATE_BOUNDARY_RE = re.compile(r"([.!?]+(?:[\"'\)\]]+)?)\s+(?=[A-Z0-9(\[\"'])")
_TOKEN_WHITESPACE_RE = re.compile(r"\S+")


class ChunkPaperMetadata(BaseModel):
    """Canonical paper metadata embedded into every persisted JSONL chunk record."""

    paper_id: int = Field(..., ge=1)
    title: str
    doi: str | None = None
    publication_year: int | None = None
    source: str | None = None
    source_ids: list[dict[str, str]] = Field(default_factory=list)


class ChunkRecord(BaseModel):
    """Versioned JSONL chunk record preserving text, page span, and paper metadata."""

    chunk_version: str = Field(default=CHUNK_FORMAT_VERSION)
    chunk_id: str
    paper_id: int = Field(..., ge=1)
    chunk_index: int = Field(..., ge=0)
    text: str
    page_start: int = Field(..., ge=1)
    page_end: int = Field(..., ge=1)
    char_count: int = Field(..., ge=0)
    word_count: int = Field(..., ge=0)
    title: str
    doi: str | None = None
    publication_year: int | None = None
    source: str | None = None
    source_ids: list[dict[str, str]] = Field(default_factory=list)


@dataclass(frozen=True)
class _SentenceUnit:
    """Internal sentence unit retaining 1-based page_start and page_end provenance."""

    text: str
    page_start: int
    page_end: int


def make_stable_chunk_id(paper_id: int, chunk_index: int, text: str) -> str:
    """Create a deterministic chunk identifier from paper ID, index, and text."""
    digest = hashlib.sha256(
        f"{CHUNK_FORMAT_VERSION}:{paper_id}:{chunk_index}:{text}".encode("utf-8")
    ).hexdigest()[:12]
    return f"paper_{paper_id}_c{chunk_index:04d}_{digest}"


def _is_non_terminal_period(preceding_text: str) -> bool:
    """Return True when a trailing period belongs to an abbreviation, initial, or decimal."""
    trimmed = preceding_text.rstrip()
    if not trimmed.endswith("."):
        return False
    if _TWO_WORD_ABBREV_RE.search(trimmed):
        return True
    if _SINGLE_INITIAL_RE.search(trimmed):
        return True
    last_token = trimmed.rsplit(None, 1)[-1].lower()
    if last_token in _ABBREVIATIONS:
        return True
    # Common lowercase shorthand like "e.g." / "i.e." / "u.s."
    if re.fullmatch(r"(?:[a-z]\.){2,}", last_token):
        return True
    return False


def split_sentences(text: str) -> list[str]:
    """Split text into sentences while respecting scientific abbreviations and decimals."""
    cleaned = text.strip()
    if not cleaned:
        return []

    sentences: list[str] = []
    for paragraph in re.split(r"\n{2,}", cleaned):
        para = paragraph.strip()
        if not para:
            continue

        start = 0
        for match in _CANDIDATE_BOUNDARY_RE.finditer(para):
            end_punct = match.group(1)
            candidate_end = match.end(1)
            fragment = para[start:candidate_end]

            if end_punct == "." and _is_non_terminal_period(fragment):
                continue

            # Guard against splitting inside inline URLs or version strings ending in '.'.
            next_char_idx = match.end()
            if next_char_idx < len(para) and _DECIMAL_OR_URL_DOT_RE.search(
                fragment[-24:]
            ) and para[candidate_end - 1 : candidate_end + 1] == "..":
                continue

            piece = fragment.strip()
            if piece:
                sentences.append(piece)
            start = match.end()

        tail = para[start:].strip()
        if tail:
            sentences.append(tail)

    return sentences


def _split_oversized_sentence(
    unit: _SentenceUnit,
    *,
    max_chars: int,
) -> list[_SentenceUnit]:
    """Split a single sentence exceeding max_chars cleanly at word boundaries."""
    if len(unit.text) <= max_chars:
        return [unit]

    words = unit.text.split()
    pieces: list[_SentenceUnit] = []
    current_words: list[str] = []
    current_len = 0

    for word in words:
        if len(word) > max_chars:
            if current_words:
                pieces.append(
                    _SentenceUnit(
                        text=" ".join(current_words),
                        page_start=unit.page_start,
                        page_end=unit.page_end,
                    )
                )
                current_words = []
                current_len = 0
            for idx in range(0, len(word), max_chars):
                pieces.append(
                    _SentenceUnit(
                        text=word[idx : idx + max_chars],
                        page_start=unit.page_start,
                        page_end=unit.page_end,
                    )
                )
            continue

        added_len = len(word) + (1 if current_words else 0)
        if current_len + added_len > max_chars and current_words:
            pieces.append(
                _SentenceUnit(
                    text=" ".join(current_words),
                    page_start=unit.page_start,
                    page_end=unit.page_end,
                )
            )
            current_words = [word]
            current_len = len(word)
        else:
            current_words.append(word)
            current_len += added_len

    if current_words:
        pieces.append(
            _SentenceUnit(
                text=" ".join(current_words),
                page_start=unit.page_start,
                page_end=unit.page_end,
            )
        )

    return pieces


class SentenceChunker:
    """Builds sentence-aware, character-bounded chunks with multi-page traceability."""

    def __init__(self, settings: Settings | None = None) -> None:
        self.settings = settings or get_settings()

    def _build_sentence_units(self, pages: list[CleanedPage]) -> list[_SentenceUnit]:
        """Extract ordered sentence units across pages, merging split cross-page sentences."""
        raw_units: list[_SentenceUnit] = []

        for page in sorted(pages, key=lambda p: p.page_number):
            if not page.text.strip():
                continue
            page_sentences = split_sentences(page.text)
            for idx, sent in enumerate(page_sentences):
                if (
                    idx == 0
                    and raw_units
                    and not raw_units[-1].text.rstrip().endswith((".", "!", "?", ":"))
                    and sent
                    and sent[0].islower()
                ):
                    prev = raw_units[-1]
                    raw_units[-1] = _SentenceUnit(
                        text=f"{prev.text} {sent}",
                        page_start=prev.page_start,
                        page_end=page.page_number,
                    )
                else:
                    raw_units.append(
                        _SentenceUnit(
                            text=sent,
                            page_start=page.page_number,
                            page_end=page.page_number,
                        )
                    )

        max_chars = self.settings.chunk_max_chars
        bounded_units: list[_SentenceUnit] = []
        for unit in raw_units:
            bounded_units.extend(_split_oversized_sentence(unit, max_chars=max_chars))
        return bounded_units

    def chunk_pages(
        self,
        pages: list[CleanedPage],
        metadata: ChunkPaperMetadata,
    ) -> list[ChunkRecord]:
        """Chunk cleaned pages into ordered, character-bounded ChunkRecord items."""
        units = self._build_sentence_units(pages)
        if not units:
            return []

        max_chars = self.settings.chunk_max_chars
        min_chars = self.settings.chunk_min_chars
        overlap_count = self.settings.chunk_overlap_sentences

        raw_chunks: list[list[_SentenceUnit]] = []
        current: list[_SentenceUnit] = []
        current_len = 0
        idx = 0

        while idx < len(units):
            unit = units[idx]
            added_len = len(unit.text) + (1 if current else 0)

            if current and current_len + added_len > max_chars:
                raw_chunks.append(current)
                overlap: list[_SentenceUnit] = []
                if overlap_count > 0:
                    candidate_overlap = current[-overlap_count:]
                    overlap_text_len = sum(len(u.text) for u in candidate_overlap) + max(
                        0, len(candidate_overlap) - 1
                    )
                    # Only carry overlap sentences that leave room for the next sentence.
                    if overlap_text_len + 1 + len(unit.text) <= max_chars:
                        overlap = list(candidate_overlap)
                current = overlap
                current_len = sum(len(u.text) for u in current) + max(0, len(current) - 1)
                continue

            current.append(unit)
            current_len += added_len
            idx += 1

        if current:
            # Avoid emitting a trailing chunk composed solely of overlap from the prior chunk.
            is_duplicate_overlap_tail = bool(
                raw_chunks
                and len(current) <= len(raw_chunks[-1])
                and raw_chunks[-1][-len(current) :] == current
            )
            if not is_duplicate_overlap_tail:
                if raw_chunks:
                    # Identify new non-overlapping tail units.
                    prev = raw_chunks[-1]
                    shared_prefix = 0
                    max_k = min(len(prev), len(current), overlap_count)
                    for k in range(max_k, 0, -1):
                        if prev[-k:] == current[:k]:
                            shared_prefix = k
                            break
                    new_tail_units = current[shared_prefix:]
                    tail_text = " ".join(u.text for u in current)
                    if len(tail_text) < min_chars and new_tail_units:
                        merged = prev + new_tail_units
                        merged_text = " ".join(u.text for u in merged)
                        if len(merged_text) <= max_chars:
                            raw_chunks[-1] = merged
                        else:
                            raw_chunks.append(current)
                    else:
                        raw_chunks.append(current)
                else:
                    raw_chunks.append(current)

        records: list[ChunkRecord] = []
        for chunk_idx, chunk_units in enumerate(raw_chunks):
            text = " ".join(u.text for u in chunk_units).strip()
            if not text:
                continue
            page_start = min(u.page_start for u in chunk_units)
            page_end = max(u.page_end for u in chunk_units)
            word_count = len(_TOKEN_WHITESPACE_RE.findall(text))
            records.append(
                ChunkRecord(
                    chunk_version=CHUNK_FORMAT_VERSION,
                    chunk_id=make_stable_chunk_id(metadata.paper_id, len(records), text),
                    paper_id=metadata.paper_id,
                    chunk_index=len(records),
                    text=text,
                    page_start=page_start,
                    page_end=page_end,
                    char_count=len(text),
                    word_count=word_count,
                    title=metadata.title,
                    doi=metadata.doi,
                    publication_year=metadata.publication_year,
                    source=metadata.source,
                    source_ids=metadata.source_ids,
                )
            )

        return records

    def target_chunks_path(self, paper_id: int) -> Path:
        """Return canonical JSONL path for a paper under processed_chunks_dir."""
        self.settings.processed_chunks_dir.mkdir(parents=True, exist_ok=True)
        candidate = (self.settings.processed_chunks_dir / f"paper_{paper_id}.jsonl").resolve()
        if not candidate.is_relative_to(self.settings.processed_chunks_dir.resolve()):
            raise ValueError("Resolved chunks target escaped processed_chunks_dir.")
        return candidate

    def cleanup_stale_chunk_files(self, paper_id: int, keep_path: Path) -> None:
        """Remove any legacy/stale suffixed chunk files for paper_id."""
        chunks_dir = self.settings.processed_chunks_dir
        if not chunks_dir.exists():
            return
        resolved_keep = keep_path.resolve()
        for candidate in chunks_dir.glob(f"paper_{paper_id}_*.jsonl"):
            if candidate.resolve() != resolved_keep:
                try:
                    candidate.unlink()
                except OSError:
                    pass

    def write_chunks_jsonl(
        self,
        paper_id: int,
        chunks: list[ChunkRecord],
    ) -> tuple[Path, str]:
        """Write chunks to a temporary file, validate JSONL, and atomically replace target."""
        target_path = self.target_chunks_path(paper_id)
        tmp_path = target_path.with_suffix(".jsonl.tmp")

        try:
            with tmp_path.open("w", encoding="utf-8", newline="\n") as handle:
                for record in chunks:
                    handle.write(record.model_dump_json() + "\n")

            validated = self.read_chunks_jsonl(tmp_path)
            if len(validated) != len(chunks):
                raise IngestionError(
                    f"Chunk JSONL validation mismatch: expected {len(chunks)}, read {len(validated)}."
                )

            os.replace(tmp_path, target_path)
            self.cleanup_stale_chunk_files(paper_id, keep_path=target_path)
            relative_path = self.settings.to_relative_data_path(target_path)
            return target_path, relative_path
        except Exception as exc:
            if tmp_path.exists():
                try:
                    tmp_path.unlink()
                except OSError:
                    pass
            if isinstance(exc, IngestionError):
                raise
            raise IngestionError(
                f"Failed to write validated chunks JSONL for paper_id={paper_id}: {exc}"
            ) from exc

    @staticmethod
    def read_chunks_jsonl(path: Path) -> list[ChunkRecord]:
        """Read and validate ChunkRecord entries from a JSONL file."""
        records: list[ChunkRecord] = []
        with path.open("r", encoding="utf-8") as handle:
            for line_num, raw_line in enumerate(handle, start=1):
                stripped = raw_line.strip()
                if not stripped:
                    continue
                try:
                    records.append(ChunkRecord.model_validate_json(stripped))
                except Exception as exc:
                    raise IngestionError(
                        f"Invalid chunk JSONL at {path.name}:{line_num}: {exc}"
                    ) from exc
        return records

    def persist_chunks_and_update_document(
        self,
        db: Session,
        *,
        paper_id: int,
        chunks: list[ChunkRecord],
        cleaning_status: str = "cleaned",
    ) -> tuple[Path, str, PaperDocument]:
        """Write JSONL atomically and update SQLite PaperDocument, rolling back files on DB error."""
        target_path = self.target_chunks_path(paper_id)
        prior_bytes = target_path.read_bytes() if target_path.is_file() else None

        written_path, relative_path = self.write_chunks_jsonl(paper_id, chunks)
        doc_repo = DocumentRepository(db)

        try:
            doc = doc_repo.update_stage_states(
                paper_id,
                cleaning_status=cleaning_status,
                chunking_status="chunked",
                chunks_file_path=relative_path,
                chunk_count=len(chunks),
                clear_error=True,
                mark_processed=True,
            )
            return written_path, relative_path, doc
        except (SQLAlchemyError, Exception):
            # Restore prior file state or remove newly created file so disk and DB match.
            if prior_bytes is not None:
                written_path.write_bytes(prior_bytes)
            elif written_path.exists():
                try:
                    written_path.unlink()
                except OSError:
                    pass
            raise
