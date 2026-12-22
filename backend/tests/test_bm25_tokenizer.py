"""Unit tests for Module 6 Phase 1: Domain-preserving BM25Tokenizer."""

import pytest

from app.ingestion.chunker import ChunkRecord, make_stable_chunk_id
from app.retrieval.bm25_tokenizer import BM25Tokenizer, tokenize_for_bm25


def test_normal_english_no_stemming_and_no_stopword_removal() -> None:
    """Keeps natural English words intact without stemming or dropping stop words."""
    tokenizer = BM25Tokenizer()
    original = "The researchers are running hybrid retrieval experiments in the library."
    tokens = tokenizer.tokenize(original)

    assert tokens == [
        "the",
        "researchers",
        "are",
        "running",
        "hybrid",
        "retrieval",
        "experiments",
        "in",
        "the",
        "library",
    ]
    # Inflected forms and stop words remain unstemmed and present.
    assert "the" in tokens
    assert "in" in tokens
    assert "running" in tokens
    assert "researchers" in tokens


def test_case_insensitive_normalization_and_chunk_immutability() -> None:
    """Normalizes mixed case identically and leaves source ChunkRecord text untouched."""
    chunk_text = "Hybrid RAG combines BERT Reranking with BM25 Retrieval."
    chunk = ChunkRecord(
        chunk_id=make_stable_chunk_id(1, 0, chunk_text),
        paper_id=1,
        chunk_index=0,
        text=chunk_text,
        page_start=1,
        page_end=1,
        char_count=len(chunk_text),
        word_count=len(chunk_text.split()),
        title="Case Normalization Study",
    )

    tokens_upper = tokenize_for_bm25(chunk.text)
    tokens_lower = tokenize_for_bm25(chunk.text.lower())

    assert tokens_upper == tokens_lower
    assert chunk.text == "Hybrid RAG combines BERT Reranking with BM25 Retrieval."


def test_preserves_technical_identifiers_and_hyphenated_terms() -> None:
    """Preserves acronyms, versioned architectures, C++, and hyphenated ML terms."""
    text = (
        "We compare BERT, YOLOv8, ResNet50, TF-IDF, C++, F1-score, GPT-4, and RAG "
        "alongside LLaMA-3.1, all-MiniLM-L6-v2, C++20, and ﬁltered TF\u2011IDF."
    )
    tokens = tokenize_for_bm25(text)

    for expected in (
        "bert",
        "yolov8",
        "resnet50",
        "tf-idf",
        "c++",
        "f1-score",
        "gpt-4",
        "rag",
        "llama-3.1",
        "all-minilm-l6-v2",
        "c++20",
        "filtered",
    ):
        assert expected in tokens


def test_punctuation_slashes_dashes_and_possessives() -> None:
    """Strips surrounding prose punctuation without corrupting technical identifiers."""
    text = (
        '(BERT), [12]: "TF-IDF"! Using (C++/CUDA), precision/recall, '
        "Vaswani's attention—based multi-agent design, --double--dash, and -edge-."
    )
    tokens = tokenize_for_bm25(text)

    assert tokens == [
        "bert",
        "12",
        "tf-idf",
        "using",
        "c++",
        "cuda",
        "precision",
        "recall",
        "vaswani",
        "attention",
        "based",
        "multi-agent",
        "design",
        "double",
        "dash",
        "and",
        "edge",
    ]


def test_numbers_decimals_and_sentence_periods() -> None:
    """Preserves integers, decimal metrics, and versions while stripping trailing periods."""
    text = "In 2024, F1-score reached 94.2% with lr 0.001 and v1.2.3 (pi = 3.14). Next.Word."
    tokens = tokenize_for_bm25(text)

    assert tokens == [
        "in",
        "2024",
        "f1-score",
        "reached",
        "94.2",
        "with",
        "lr",
        "0.001",
        "and",
        "v1.2.3",
        "pi",
        "3.14",
        "next",
        "word",
    ]


def test_empty_and_whitespace_inputs_return_empty_list() -> None:
    """Empty strings and whitespace-only strings return [] safely."""
    tokenizer = BM25Tokenizer()
    assert tokenizer.tokenize("") == []
    assert tokenizer.tokenize("   ") == []
    assert tokenizer.tokenize("\n\t\r\u00a0 ") == []
    assert tokenizer.tokenize("... --- !!!") == []
    assert tokenizer.tokenize_batch([]) == []


@pytest.mark.parametrize("bad_input", [None, 123, 3.14, ["bert"], {"text": "rag"}])
def test_none_and_non_string_inputs_raise_value_error(bad_input) -> None:
    """None and non-string inputs raise explicit ValueError rather than AttributeError."""
    tokenizer = BM25Tokenizer()
    with pytest.raises(ValueError, match="expects a string"):
        tokenizer.tokenize(bad_input)


def test_tokenize_batch_behavior_and_validation() -> None:
    """tokenize_batch processes lists of chunks and rejects invalid container inputs."""
    tokenizer = BM25Tokenizer()
    result = tokenizer.tokenize_batch(["BERT + RAG", "  ", "TF-IDF C++"])
    assert result == [["bert", "rag"], [], ["tf-idf", "c++"]]

    with pytest.raises(ValueError, match="tokenize_batch expects an iterable"):
        tokenizer.tokenize_batch("single string")  # type: ignore[arg-type]

    with pytest.raises(ValueError, match="tokenize_batch expects an iterable"):
        tokenizer.tokenize_batch(None)  # type: ignore[arg-type]

    with pytest.raises(ValueError, match="expects a string"):
        tokenizer.tokenize_batch(["valid", None])  # type: ignore[list-item]
