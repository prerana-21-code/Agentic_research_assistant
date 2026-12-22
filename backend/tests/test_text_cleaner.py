"""Unit tests for conservative scientific TextCleaner."""

from app.ingestion.pdf_extractor import ExtractedPage, PDFExtractionResult
from app.ingestion.text_cleaner import TextCleaner


def _make_page(page_number: int, text: str) -> ExtractedPage:
    return ExtractedPage(
        page_number=page_number,
        text=text,
        char_count=len(text.strip()),
        alnum_char_count=sum(1 for ch in text if ch.isalnum()),
        image_count=0,
        has_insufficient_text=False,
    )


def test_whitespace_normalization_preserves_case_and_paragraphs() -> None:
    """Normalizes CRLF, spaces, and excess blank lines without lowercasing or dropping breaks."""
    raw = (
        "  Hybrid   RAG\u00a0Pipeline\r\n"
        "with   Dense  and  BM25.\r\n\r\n\r\n\r\n"
        "Second paragraph\twith   CASE Preserved.\x00\u200b"
    )
    cleaner = TextCleaner()
    result = cleaner.clean_pages([_make_page(1, raw)])

    assert result.status == "cleaned"
    cleaned = result.pages[0].text
    assert cleaned == (
        "Hybrid RAG Pipeline with Dense and BM25.\n\n"
        "Second paragraph with CASE Preserved."
    )
    assert "CASE Preserved" in cleaned


def test_hyphenated_line_breaks_repair_splits_but_preserve_scientific_compounds() -> None:
    """Rejoins split words like retrie-\\nval while preserving self-\\nattention and TF-\\nIDF."""
    raw = (
        "Efficient retrie-\nval and optimiza-\ntion improve\n"
        "self-\nattention, multi-\nagent systems, TF-\nIDF, and 10-\nfold CV."
    )
    cleaner = TextCleaner()
    result = cleaner.clean_pages([_make_page(1, raw)])
    cleaned = result.pages[0].text

    assert "retrieval" in cleaned
    assert "optimization" in cleaned
    assert "self-attention" in cleaned
    assert "multi-agent" in cleaned
    assert "TF-IDF" in cleaned
    assert "10-fold" in cleaned


def test_repeated_header_footer_detection_is_conservative() -> None:
    """Strips repeated headers/page numbers across >=3 pages while keeping headings & 2-page docs."""
    pages = [
        _make_page(1, "Journal of AI Research 2025\n1. Introduction\nBody text on page one.\nPage 1 of 4"),
        _make_page(2, "Journal of AI Research 2025\n2. Methodology\nBody text on page two.\nPage 2 of 4"),
        _make_page(3, "Journal of AI Research 2025\n3. Experiments\nBody text on page three.\nPage 3 of 4"),
        _make_page(4, "Journal of AI Research 2025\n4. Conclusion\nBody text on page four.\nPage 4 of 4"),
    ]

    cleaner = TextCleaner()
    result = cleaner.clean_pages(pages)

    assert result.removed_headers_count == 4
    assert result.removed_footers_count == 4
    for idx, page in enumerate(result.pages, start=1):
        assert "Journal of AI Research 2025" not in page.text
        assert f"Page {idx} of 4" not in page.text
        assert f"Body text on page" in page.text
    assert "1. Introduction" in result.pages[0].text

    # Conservative: fewer than 3 pages must not trigger repeated-header removal.
    two_pages = [
        _make_page(1, "Unique Top Line\nFirst page body."),
        _make_page(2, "Unique Top Line\nSecond page body."),
    ]
    two_res = cleaner.clean_pages(two_pages)
    assert two_res.removed_headers_count == 0
    assert "Unique Top Line" in two_res.pages[0].text


def test_preserves_equations_metrics_datasets_and_citations() -> None:
    """Scientific notation, dataset names, and citations must survive cleaning intact."""
    raw = (
        "As shown by (Vaswani et al., 2017) [12], Eq. (3) yields E = mc^2 and "
        "α + β = γ with complexity O(n log n).\n"
        "On SQuAD-v2 and MS MARCO, F1 reached 94.2% (lr = 1e-5)."
    )
    cleaner = TextCleaner()
    result = cleaner.clean_pages([_make_page(1, raw)])
    cleaned = result.pages[0].text

    for token in (
        "(Vaswani et al., 2017)",
        "[12]",
        "Eq. (3)",
        "E = mc^2",
        "α + β = γ",
        "O(n log n)",
        "SQuAD-v2",
        "MS MARCO",
        "94.2%",
        "1e-5",
    ):
        assert token in cleaned


def test_clean_extraction_skips_needs_ocr_and_empty_results() -> None:
    """clean_extraction skips non-extracted PDFExtractionResult states safely."""
    cleaner = TextCleaner()
    ocr_res = cleaner.clean_extraction(
        PDFExtractionResult(status="needs_ocr", page_count=2, needs_ocr=True)
    )
    assert ocr_res.status == "skipped"
    assert ocr_res.pages == []
