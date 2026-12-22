"""Unit tests for Module 6 Phase 2: BM25IndexBuilder and BM25SearchService."""

from pathlib import Path

import pytest

from app.core.config import Settings
from app.core.exceptions import BM25Error
from app.ingestion.chunker import ChunkRecord, make_stable_chunk_id
from app.retrieval.bm25_index import BM25Index, BM25IndexBuilder
from app.retrieval.bm25_search import BM25SearchHit, BM25SearchService
from app.retrieval.bm25_tokenizer import BM25Tokenizer


def _make_chunk(
    *,
    paper_id: int,
    chunk_index: int,
    text: str,
    page_start: int = 1,
    page_end: int = 1,
    title: str = "Academic Paper",
    doi: str | None = "10.1000/test",
    publication_year: int | None = 2024,
    source: str | None = "openalex",
    chunk_id: str | None = None,
) -> ChunkRecord:
    """Create a deterministic Module 4 ChunkRecord for BM25 tests."""
    return ChunkRecord(
        chunk_id=chunk_id or make_stable_chunk_id(paper_id, chunk_index, text),
        paper_id=paper_id,
        chunk_index=chunk_index,
        text=text,
        page_start=page_start,
        page_end=page_end,
        char_count=len(text),
        word_count=len(text.split()),
        title=title,
        doi=doi,
        publication_year=publication_year,
        source=source,
        source_ids=[{"source": source or "manual", "source_paper_id": f"ID-{paper_id}"}],
    )


def _sample_corpus() -> list[ChunkRecord]:
    """Return a realistic multi-paper technical research chunk corpus."""
    return [
        _make_chunk(
            paper_id=1,
            chunk_index=0,
            page_start=1,
            page_end=2,
            title="Sparse and Dense Hybrid Retrieval",
            doi="10.1000/hybrid-1",
            publication_year=2024,
            source="openalex",
            text="BERT reranking combined with TF-IDF and BM25 improves scientific retrieval F1-score.",
        ),
        _make_chunk(
            paper_id=1,
            chunk_index=1,
            page_start=2,
            page_end=2,
            title="Sparse and Dense Hybrid Retrieval",
            doi="10.1000/hybrid-1",
            publication_year=2024,
            source="openalex",
            text="TF-IDF weights rare terms alongside BERT.",
        ),
        _make_chunk(
            paper_id=2,
            chunk_index=0,
            page_start=3,
            page_end=4,
            title="Real-Time Object Detection Benchmarks",
            doi="10.1000/yolo-2",
            publication_year=2023,
            source="semantic_scholar",
            text="YOLOv8 outperforms ResNet50 baselines on edge GPUs using optimized C++ inference kernels.",
        ),
        _make_chunk(
            paper_id=3,
            chunk_index=0,
            page_start=5,
            page_end=6,
            title="Agentic Citation Verification",
            doi=None,
            publication_year=2025,
            source="openalex",
            text="GPT-4 agents verify RAG citations strictly against retrieved PDF source spans.",
        ),
        _make_chunk(
            paper_id=4,
            chunk_index=0,
            page_start=1,
            page_end=1,
            title="Punctuation Only Noise Chunk",
            doi=None,
            publication_year=None,
            source=None,
            text="... --- !!!",
        ),
    ]


def test_index_construction_and_phase1_tokenizer_integration(tmp_path: Path) -> None:
    """BM25IndexBuilder uses BM25Tokenizer, preserves ChunkRecord refs, and handles noise docs."""
    chunks = _sample_corpus()
    snapshot_texts = [c.text for c in chunks]

    tokenizer = BM25Tokenizer()
    builder = BM25IndexBuilder(tokenizer=tokenizer)
    index = builder.build(chunks)

    assert isinstance(index, BM25Index)
    assert index.size == len(chunks)
    assert index.is_empty is False
    assert index.tokenizer is tokenizer
    assert index.tokenized_corpus[0] == tokenizer.tokenize(chunks[0].text)
    assert index.tokenized_corpus[4] == []
    # Preserves original references without copying or mutating original chunk text.
    assert index.get_chunk(0) is chunks[0]
    assert [c.text for c in chunks] == snapshot_texts


def test_technical_identifiers_exact_matching_and_ranking(tmp_path: Path) -> None:
    """Queries for BERT, YOLOv8, TF-IDF, C++, GPT-4, F1-score match case-insensitively and rank accurately."""
    chunks = _sample_corpus()
    # Add another chunk containing TF-IDF twice + BERT once so multi-hit TF-IDF dominates.
    extra = _make_chunk(
        paper_id=5,
        chunk_index=0,
        page_start=7,
        page_end=7,
        title="Lexical Scoring Deep Dive",
        doi="10.1000/tfidf-5",
        publication_year=2024,
        source="openalex",
        text="TF-IDF scoring with TF-IDF term weighting boosts exact TF-IDF recall over baselines.",
    )
    corpus = [*chunks, extra]
    index = BM25IndexBuilder().build(corpus)
    service = BM25SearchService(settings=Settings(data_dir=tmp_path / "data"))

    # Multiple occurrences of TF-IDF rank extra above single-occurrence chunks.
    tfidf_hits = service.search("tf-idf", index, top_k=5)
    assert [h.chunk_id for h in tfidf_hits] == [extra.chunk_id, chunks[1].chunk_id, chunks[0].chunk_id]
    assert tfidf_hits[0].score > tfidf_hits[1].score > tfidf_hits[2].score > 0.0
    assert tfidf_hits[0].matched_terms == ("tf-idf",)

    # C++ and YOLOv8 exact technical matching (case-insensitive query).
    cpp_hits = service.search("c++ yolov8", index, top_k=5)
    assert len(cpp_hits) == 1
    assert cpp_hits[0].chunk_id == chunks[2].chunk_id
    assert cpp_hits[0].matched_terms == ("c++", "yolov8")

    # GPT-4 and BERT matching.
    gpt_hits = service.search("gpt-4 RAG", index, top_k=5)
    assert [h.chunk_id for h in gpt_hits] == [chunks[3].chunk_id]

    bert_hits = service.search("BERT F1-score", index, top_k=5)
    assert bert_hits[0].chunk_id == chunks[0].chunk_id  # matches both BERT and F1-score
    assert bert_hits[1].chunk_id == chunks[1].chunk_id  # matches BERT only


def test_top_k_zero_exclusion_unbounded_score_and_subset_filter(tmp_path: Path) -> None:
    """Respects default/explicit top_k, excludes zero-score chunks, and allows unbounded BM25 scores."""
    chunks = _sample_corpus()
    # Add several matching docs so a distinctive term can exceed 1.0 BM25 score cleanly.
    more = [
        _make_chunk(
            paper_id=10 + i,
            chunk_index=0,
            title=f"Paper {i}",
            text=f"Quantum neural retrieval benchmark dataset sample number {i}.",
        )
        for i in range(6)
    ]
    special = _make_chunk(
        paper_id=99,
        chunk_index=0,
        title="BM25 Reference",
        text="YOLOv8 YOLOv8 YOLOv8 YOLOv8 edge detection kernel.",
    )
    corpus = [*chunks, *more, special]
    index = BM25IndexBuilder().build(corpus)
    service = BM25SearchService(settings=Settings(data_dir=tmp_path / "data", retrieval_default_top_k=1))

    # Default top_k from Settings is respected.
    default_hits = service.search("YOLOv8", index)
    assert len(default_hits) == 1
    assert default_hits[0].chunk_id == special.chunk_id
    # BM25 scores are raw relevance scores and not constrained to [0, 1] probabilities.
    assert default_hits[0].score > 1.0

    # Zero-score non-matching documents are excluded even if top_k > matching count.
    all_yolo_hits = service.search("YOLOv8", index, top_k=20)
    assert len(all_yolo_hits) == 2
    assert {h.chunk_id for h in all_yolo_hits} == {special.chunk_id, chunks[2].chunk_id}

    # Unknown query terms yield [].
    assert service.search("nonexistent_xyz_identifier", index) == []

    # Optional paper_ids subset filter works cleanly for future Phase 3 scoping.
    filtered = service.search("YOLOv8", index, top_k=10, paper_ids=[2])
    assert [h.chunk_id for h in filtered] == [chunks[2].chunk_id]
    assert service.search("YOLOv8", index, paper_ids=[]) == []


def test_empty_query_and_empty_corpus_handling(tmp_path: Path) -> None:
    """Empty/whitespace queries and empty/zero-token corpora return [] safely."""
    service = BM25SearchService(settings=Settings(data_dir=tmp_path / "data"))

    empty_index = BM25IndexBuilder().build([])
    assert empty_index.is_empty is True
    assert empty_index.size == 0
    assert service.search("BERT", empty_index) == []

    noise_only_index = BM25IndexBuilder().build([_sample_corpus()[4]])
    assert noise_only_index.size == 1
    assert noise_only_index.is_empty is True
    assert service.search("BERT", noise_only_index) == []

    normal_index = BM25IndexBuilder().build(_sample_corpus())
    assert service.search("", normal_index) == []
    assert service.search("   \n\t  ", normal_index) == []
    assert service.search("... --- !!!", normal_index) == []


def test_small_one_and_two_chunk_corpora_still_match(tmp_path: Path) -> None:
    """Single- and two-chunk corpora still return positive matches for occurring terms."""
    service = BM25SearchService(settings=Settings(data_dir=tmp_path / "data"))
    c1 = _make_chunk(paper_id=1, chunk_index=0, text="BERT sparse retrieval.")
    c2 = _make_chunk(paper_id=2, chunk_index=0, text="ResNet50 image features.")

    idx_one = BM25IndexBuilder().build([c1])
    hits_one = service.search("BERT", idx_one)
    assert [h.chunk_id for h in hits_one] == [c1.chunk_id]
    assert hits_one[0].score > 0.0

    idx_two = BM25IndexBuilder().build([c1, c2])
    hits_two = service.search("BERT", idx_two)
    assert [h.chunk_id for h in hits_two] == [c1.chunk_id]
    assert hits_two[0].score > 0.0


def test_deterministic_tie_breaking_regardless_of_corpus_order(tmp_path: Path) -> None:
    """Tied BM25 scores sort deterministically by paper_id, chunk_index, and chunk_id."""
    c_p2_1 = _make_chunk(paper_id=2, chunk_index=1, title="P2", text="Exact RAG benchmark text.")
    c_p1_2 = _make_chunk(paper_id=1, chunk_index=2, title="P1", text="Exact RAG benchmark text.")
    c_p1_0 = _make_chunk(paper_id=1, chunk_index=0, title="P1", text="Exact RAG benchmark text.")
    filler = _make_chunk(paper_id=3, chunk_index=0, title="P3", text="Unrelated vision kernel prose.")

    service = BM25SearchService(settings=Settings(data_dir=tmp_path / "data"))
    idx_a = BM25IndexBuilder().build([c_p2_1, filler, c_p1_2, c_p1_0])
    idx_b = BM25IndexBuilder().build([c_p1_0, c_p1_2, c_p2_1, filler])

    hits_a = service.search("RAG", idx_a, top_k=5)
    hits_b = service.search("RAG", idx_b, top_k=5)

    expected_order = [c_p1_0.chunk_id, c_p1_2.chunk_id, c_p2_1.chunk_id]
    assert [h.chunk_id for h in hits_a] == expected_order
    assert [h.chunk_id for h in hits_b] == expected_order
    assert [h.score for h in hits_a] == pytest.approx([h.score for h in hits_b])
    assert [h.rank for h in hits_a] == [1, 2, 3]


def test_preserves_original_text_and_metadata_consistency(tmp_path: Path) -> None:
    """Returned hits match original unmodified ChunkRecord text, IDs, and metadata fields exactly."""
    chunks = _sample_corpus()
    index = BM25IndexBuilder().build(chunks)
    service = BM25SearchService(settings=Settings(data_dir=tmp_path / "data"))

    hits = service.search("GPT-4 citation", index, top_k=5)
    assert len(hits) == 1
    hit = hits[0]
    original = index.get_chunk_by_id(hit.chunk_id)
    assert original is not None
    assert isinstance(hit, BM25SearchHit)
    assert hit.chunk_id == original.chunk_id
    assert hit.paper_id == original.paper_id
    assert hit.chunk_index == original.chunk_index
    assert hit.text == original.text
    assert hit.page_start == original.page_start
    assert hit.page_end == original.page_end
    assert hit.title == original.title
    assert hit.doi == original.doi
    assert hit.publication_year == original.publication_year
    assert hit.source == original.source
    assert hit.metadata["paper_id"] == original.paper_id
    assert hit.metadata["page_start"] == original.page_start
    assert hit.metadata["page_end"] == original.page_end
    assert hit.metadata["title"] == original.title


def test_duplicate_chunk_id_and_invalid_inputs_raise_bm25_error(tmp_path: Path) -> None:
    """Duplicate chunk IDs, invalid builder params, malformed chunks, and bad queries raise BM25Error."""
    c1 = _make_chunk(paper_id=1, chunk_index=0, text="BERT model", chunk_id="dup_id")
    c2 = _make_chunk(paper_id=2, chunk_index=0, text="RAG pipeline", chunk_id="dup_id")

    builder = BM25IndexBuilder()
    with pytest.raises(BM25Error, match="Duplicate chunk_id"):
        builder.build([c1, c2])

    with pytest.raises(BM25Error, match="k1"):
        BM25IndexBuilder(k1=-0.5)
    with pytest.raises(BM25Error, match="b must be between"):
        BM25IndexBuilder(b=1.5)
    with pytest.raises(BM25Error, match="epsilon"):
        BM25IndexBuilder(epsilon=-1.0)

    with pytest.raises(BM25Error, match="sequence of ChunkRecord"):
        builder.build(None)  # type: ignore[arg-type]
    with pytest.raises(BM25Error, match="ChunkRecord"):
        builder.build(["not-a-chunk"])  # type: ignore[list-item]

    bad_chunk_id = ChunkRecord.model_construct(
        chunk_version="1.0",
        chunk_id="   ",
        paper_id=1,
        chunk_index=0,
        text="hello",
        page_start=1,
        page_end=1,
        char_count=5,
        word_count=1,
        title="Valid Title",
    )
    with pytest.raises(BM25Error, match="chunk_id"):
        builder.build([bad_chunk_id])

    bad_pages = ChunkRecord.model_construct(
        chunk_version="1.0",
        chunk_id="paper_1_c0000_badpages",
        paper_id=1,
        chunk_index=0,
        text="hello",
        page_start=5,
        page_end=2,
        char_count=5,
        word_count=1,
        title="Valid Title",
    )
    with pytest.raises(BM25Error, match="invalid page range"):
        builder.build([bad_pages])

    bad_title = ChunkRecord.model_construct(
        chunk_version="1.0",
        chunk_id="paper_1_c0000_badtitle",
        paper_id=1,
        chunk_index=0,
        text="hello",
        page_start=1,
        page_end=1,
        char_count=5,
        word_count=1,
        title="  ",
    )
    with pytest.raises(BM25Error, match="title"):
        builder.build([bad_title])

    # Tokenizer failure wrapped cleanly into BM25Error.
    class _BrokenTokenizer(BM25Tokenizer):
        def tokenize(self, text: str) -> list[str]:
            raise RuntimeError("tokenizer crash")

    with pytest.raises(BM25Error, match="Tokenizer failed"):
        BM25IndexBuilder(tokenizer=_BrokenTokenizer()).build([c1])

    # Search input validation & NaN score guard.
    valid_index = builder.build([c1, _make_chunk(paper_id=2, chunk_index=0, text="TF-IDF model"), _make_chunk(paper_id=3, chunk_index=0, text="YOLO")])
    service = BM25SearchService(settings=Settings(data_dir=tmp_path / "data"))

    with pytest.raises(BM25Error, match="BM25Index"):
        service.search("BERT", None)  # type: ignore[arg-type]
    with pytest.raises(BM25Error, match="must be a string"):
        service.search(None, valid_index)  # type: ignore[arg-type]
    with pytest.raises(BM25Error, match="must be a string"):
        service.search(123, valid_index)  # type: ignore[arg-type]
    for bad_k in (0, -2, True, "5"):
        with pytest.raises(BM25Error, match="positive integer"):
            service.search("BERT", valid_index, top_k=bad_k)  # type: ignore[arg-type]

    # Guard against NaN / Inf scores from underlying scorer.
    class _NaNBM25:
        def get_scores(self, _query):
            return [float("nan"), 0.5, 0.2]

    nan_index = BM25Index(
        chunks=valid_index.chunks,
        tokenized_corpus=valid_index.tokenized_corpus,
        chunk_index_by_id=valid_index.chunk_index_by_id,
        tokenizer=valid_index.tokenizer,
        bm25=_NaNBM25(),  # type: ignore[arg-type]
    )
    with pytest.raises(BM25Error, match="non-finite"):
        service.search("BERT", nan_index)
