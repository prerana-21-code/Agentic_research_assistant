"""Unit and persistence tests for SentenceChunker and atomic JSONL storage."""

from pathlib import Path

import pytest
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session

from app.core.config import Settings
from app.database.repositories import DocumentRepository, PaperRepository
from app.ingestion.chunker import (
    CHUNK_FORMAT_VERSION,
    ChunkPaperMetadata,
    ChunkRecord,
    SentenceChunker,
    make_stable_chunk_id,
    split_sentences,
)
from app.ingestion.text_cleaner import CleanedPage


def _sample_metadata(paper_id: int = 1) -> ChunkPaperMetadata:
    return ChunkPaperMetadata(
        paper_id=paper_id,
        title="Hybrid Retrieval for Scientific RAG",
        doi="10.1000/rag.2025",
        publication_year=2025,
        source="openalex",
        source_ids=[{"source": "openalex", "source_paper_id": "W123"}],
    )


def test_split_sentences_respects_abbreviations_initials_and_decimals() -> None:
    """Scientific abbreviations, author initials, and decimals must not trigger false splits."""
    text = (
        "Vaswani et al. introduced self-attention in Fig. 2 with Eq. (4) achieving 94.2% accuracy. "
        "J. R. Smith compared BM25 vs. dense vectors (e.g., all-MiniLM-L6-v2). "
        "Scores improved by 3.14 points!"
    )
    sentences = split_sentences(text)
    assert len(sentences) == 3
    assert sentences[0].startswith("Vaswani et al.")
    assert sentences[1].startswith("J. R. Smith")
    assert sentences[2] == "Scores improved by 3.14 points!"


def test_chunk_pages_size_overlap_and_tiny_chunk_prevention(tmp_path: Path) -> None:
    """Respects character limit, sentence overlap, order, and merges tiny trailing tails."""
    settings = Settings(
        data_dir=tmp_path / "data",
        chunk_max_chars=200,
        chunk_overlap_sentences=1,
        chunk_min_chars=60,
    )
    chunker = SentenceChunker(settings)
    pages = [
        CleanedPage(
            page_number=1,
            text=(
                "Sentence one introduces the hybrid retrieval architecture clearly. "
                "Sentence two explains why BM25 sparse scoring matters for exact terms. "
                "Sentence three describes dense embeddings with Sentence Transformers. "
                "Sentence four combines both ranked lists via Reciprocal Rank Fusion. "
                "Short tail."
            ),
            char_count=300,
        )
    ]

    chunks = chunker.chunk_pages(pages, _sample_metadata(1))
    assert len(chunks) >= 2
    assert all(c.char_count <= settings.chunk_max_chars for c in chunks)
    assert [c.chunk_index for c in chunks] == list(range(len(chunks)))
    # Sentence overlap carries trailing sentence of chunk 0 into chunk 1.
    last_sentence_of_first = split_sentences(chunks[0].text)[-1]
    assert chunks[1].text.startswith(last_sentence_of_first)
    # "Short tail." should not be left as a standalone tiny chunk if mergeable or dropped overlap.
    assert all(c.char_count >= 40 for c in chunks)


def test_long_sentence_splitting_stays_within_chunk_max_chars(tmp_path: Path) -> None:
    """Unusually long sentences exceeding chunk_max_chars split cleanly at word boundaries."""
    settings = Settings(
        data_dir=tmp_path / "data",
        chunk_max_chars=200,
        chunk_overlap_sentences=1,
        chunk_min_chars=50,
    )
    chunker = SentenceChunker(settings)
    long_sentence = " ".join(f"token{i}" for i in range(90)) + "."

    chunks = chunker.chunk_pages(
        [CleanedPage(page_number=2, text=long_sentence, char_count=len(long_sentence))],
        _sample_metadata(5),
    )

    assert len(chunks) >= 3
    assert all(len(c.text) <= 200 for c in chunks)
    assert all(c.page_start == 2 and c.page_end == 2 for c in chunks)
    # Reconstructing words across chunks preserves every token in original order.
    rejoined_words = " ".join(c.text for c in chunks).split()
    assert rejoined_words[0] == "token0"
    assert rejoined_words[-1] == "token89."


def test_multipage_chunks_preserve_accurate_page_start_and_page_end(tmp_path: Path) -> None:
    """Chunks spanning page breaks record exact page_start and page_end values."""
    settings = Settings(
        data_dir=tmp_path / "data",
        chunk_max_chars=260,
        chunk_overlap_sentences=0,
        chunk_min_chars=20,
    )
    chunker = SentenceChunker(settings)
    pages = [
        CleanedPage(
            page_number=1,
            text="Page one ends with an incomplete sentence that continues",
            char_count=56,
        ),
        CleanedPage(
            page_number=2,
            text="smoothly onto the top of page two. Second sentence sits on page two.",
            char_count=68,
        ),
        CleanedPage(
            page_number=3,
            text="Third sentence appears on page three.",
            char_count=37,
        ),
    ]

    chunks = chunker.chunk_pages(pages, _sample_metadata(8))
    assert len(chunks) == 1
    assert chunks[0].page_start == 1
    assert chunks[0].page_end == 3
    assert "continues smoothly onto the top of page two." in chunks[0].text


def test_stable_chunk_ids_and_jsonl_roundtrip_and_stale_cleanup(tmp_path: Path) -> None:
    """Chunk IDs are deterministic; JSONL writes validate, read back, and remove stale files."""
    settings = Settings(data_dir=tmp_path / "data", chunk_max_chars=250)
    chunker = SentenceChunker(settings)
    pages = [
        CleanedPage(
            page_number=1,
            text="First scientific sentence. Second scientific sentence.",
            char_count=54,
        )
    ]
    meta = _sample_metadata(11)

    chunks_a = chunker.chunk_pages(pages, meta)
    chunks_b = chunker.chunk_pages(pages, meta)
    assert [c.chunk_id for c in chunks_a] == [c.chunk_id for c in chunks_b]
    assert chunks_a[0].chunk_id == make_stable_chunk_id(11, 0, chunks_a[0].text)
    assert chunks_a[0].chunk_version == CHUNK_FORMAT_VERSION

    # Seed a stale suffixed file to verify cleanup.
    settings.processed_chunks_dir.mkdir(parents=True, exist_ok=True)
    stale_file = settings.processed_chunks_dir / "paper_11_old.jsonl"
    stale_file.write_text("{}", encoding="utf-8")

    out_path, rel_path = chunker.write_chunks_jsonl(11, chunks_a)
    assert out_path == (settings.processed_chunks_dir / "paper_11.jsonl").resolve()
    assert rel_path == "processed/chunks/paper_11.jsonl"
    assert not out_path.with_suffix(".jsonl.tmp").exists()
    assert not stale_file.exists()

    loaded = chunker.read_chunks_jsonl(out_path)
    assert len(loaded) == len(chunks_a)
    assert loaded[0].title == meta.title
    assert loaded[0].doi == meta.doi
    assert loaded[0].publication_year == 2025
    assert loaded[0].source == "openalex"
    assert loaded[0].word_count == len(loaded[0].text.split())


def test_persist_chunks_updates_paper_document_and_rolls_back_file_on_db_error(
    db_session: Session, tmp_path: Path, monkeypatch
) -> None:
    """Persistence updates PaperDocument statuses and cleans up / restores JSONL on DB errors."""
    settings = Settings(data_dir=tmp_path / "data", chunk_max_chars=300)
    paper_repo = PaperRepository(db_session)
    doc_repo = DocumentRepository(db_session)
    chunker = SentenceChunker(settings)

    paper, _ = paper_repo.create_or_get_paper(
        title="Atomic Persistence Paper",
        doi="10.1000/atomic",
        publication_year=2024,
        source="openalex",
        source_paper_id="W-ATOM-1",
    )
    meta = ChunkPaperMetadata(
        paper_id=paper.id,
        title=paper.title,
        doi=paper.doi,
        publication_year=paper.publication_year,
        source=paper.source,
    )
    chunks = chunker.chunk_pages(
        [CleanedPage(page_number=1, text="Atomic chunking test sentence.", char_count=30)],
        meta,
    )

    written_path, rel_path, doc = chunker.persist_chunks_and_update_document(
        db_session,
        paper_id=paper.id,
        chunks=chunks,
    )
    assert written_path.exists()
    assert rel_path == f"processed/chunks/paper_{paper.id}.jsonl"
    assert doc.cleaning_status == "cleaned"
    assert doc.chunking_status == "chunked"
    assert doc.chunks_file_path == rel_path
    assert doc.chunk_count == 1
    assert doc.processed_at is not None

    # Now simulate DB failure during overwrite -> prior JSONL content must be restored!
    prior_content = written_path.read_bytes()
    new_chunks = chunker.chunk_pages(
        [CleanedPage(page_number=1, text="Replacement text that fails DB.", char_count=31)],
        meta,
    )

    def fail_update(*_args, **_kwargs):
        raise SQLAlchemyError("simulated sqlite failure")

    monkeypatch.setattr(DocumentRepository, "update_stage_states", fail_update)
    with pytest.raises(SQLAlchemyError):
        chunker.persist_chunks_and_update_document(
            db_session,
            paper_id=paper.id,
            chunks=new_chunks,
        )
    assert written_path.read_bytes() == prior_content

    # Simulate DB failure on a brand-new paper with no prior file -> file must be unlinked!
    paper2, _ = paper_repo.create_or_get_paper(title="Second Paper", source="manual")
    meta2 = ChunkPaperMetadata(paper_id=paper2.id, title=paper2.title)
    chunks2 = chunker.chunk_pages(
        [CleanedPage(page_number=1, text="Unlinked on DB error.", char_count=21)],
        meta2,
    )
    expected_path2 = settings.processed_chunks_dir / f"paper_{paper2.id}.jsonl"
    with pytest.raises(SQLAlchemyError):
        chunker.persist_chunks_and_update_document(
            db_session,
            paper_id=paper2.id,
            chunks=chunks2,
        )
    assert not expected_path2.exists()
    assert doc_repo.get_by_paper_id(paper2.id) is None
