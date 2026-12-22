"""Unit tests for PyMuPDF PDFExtractor using programmatic in-memory/temp PDFs."""

from pathlib import Path

import fitz

from app.core.config import Settings
from app.ingestion.pdf_extractor import PDFExtractor


def _create_image_pixmap_bytes() -> bytes:
    """Create a tiny valid PNG image in memory using PyMuPDF Pixmap."""
    pix = fitz.Pixmap(fitz.csRGB, fitz.IRect(0, 0, 40, 40), False)
    pix.set_rect(pix.irect, (200, 200, 200))
    return pix.tobytes("png")


def test_multipage_extraction_preserves_page_numbers(tmp_path: Path) -> None:
    """PDFExtractor extracts text page-by-page with accurate 1-based page numbers."""
    pdf_path = tmp_path / "multipage.pdf"
    doc = fitz.open()
    for page_num in (1, 2, 3):
        page = doc.new_page()
        page.insert_text(
            (72, 72),
            f"Page {page_num}: Hybrid retrieval combines BM25 and dense vector search for scientific RAG.",
        )
    doc.save(pdf_path)
    doc.close()

    extractor = PDFExtractor(Settings(data_dir=tmp_path / "data", pdf_ocr_min_chars_per_page=20))
    result = extractor.extract(pdf_path)

    assert result.status == "extracted"
    assert result.needs_ocr is False
    assert result.page_count == 3
    assert result.extracted_char_count > 100
    assert result.low_text_pages == []
    assert [p.page_number for p in result.pages] == [1, 2, 3]
    assert "Page 2:" in result.pages[1].text


def test_empty_corrupt_and_encrypted_pdfs(tmp_path: Path) -> None:
    """Empty, corrupt, and encrypted PDFs are detected cleanly without modifying files."""
    # 1. Truly empty blank-page PDF (no text, no images)
    empty_path = tmp_path / "empty.pdf"
    empty_doc = fitz.open()
    empty_doc.new_page()
    empty_doc.save(empty_path)
    empty_doc.close()

    extractor = PDFExtractor(Settings(data_dir=tmp_path / "data"))
    empty_res = extractor.extract(empty_path)
    assert empty_res.status == "empty"
    assert empty_res.needs_ocr is False
    assert empty_res.extracted_char_count == 0

    # 2. Corrupt PDF bytes
    corrupt_path = tmp_path / "corrupt.pdf"
    corrupt_bytes = b"%PDF-1.4\n%%corrupted-binary-stream"
    corrupt_path.write_bytes(corrupt_bytes)
    corrupt_res = extractor.extract(corrupt_path)
    assert corrupt_res.status == "failed"
    assert corrupt_res.needs_ocr is False
    assert corrupt_path.read_bytes() == corrupt_bytes

    # 3. Encrypted password-protected PDF
    encrypted_path = tmp_path / "encrypted.pdf"
    enc_doc = fitz.open()
    page = enc_doc.new_page()
    page.insert_text((72, 72), "Confidential restricted research text.")
    enc_doc.save(
        encrypted_path,
        encryption=fitz.PDF_ENCRYPT_AES_256,
        user_pw="secret123",
        owner_pw="owner123",
    )
    enc_doc.close()

    enc_res = extractor.extract(encrypted_path)
    assert enc_res.status == "failed"
    assert enc_res.needs_ocr is False
    assert "encrypted" in (enc_res.error_message or "").lower()


def test_image_only_and_low_text_pdfs_flag_needs_ocr_without_running_ocr(
    tmp_path: Path,
) -> None:
    """Scanned/image-only or low-density PDFs are marked needs_ocr without invoking OCR."""
    scanned_path = tmp_path / "scanned.pdf"
    doc = fitz.open()
    page = doc.new_page()
    page.insert_image(fitz.Rect(50, 50, 200, 200), stream=_create_image_pixmap_bytes())
    doc.save(scanned_path)
    doc.close()

    extractor = PDFExtractor(Settings(data_dir=tmp_path / "data", pdf_ocr_min_chars_per_page=50))
    scanned_res = extractor.extract(scanned_path)

    assert scanned_res.status == "needs_ocr"
    assert scanned_res.needs_ocr is True
    assert scanned_res.page_count == 1
    assert scanned_res.pages[0].image_count == 1
    assert scanned_res.low_text_pages == [1]

    # Mixed low-text PDF below threshold
    low_text_path = tmp_path / "low_text.pdf"
    low_doc = fitz.open()
    p1 = low_doc.new_page()
    p1.insert_text((72, 72), "Fig 1")
    p1.insert_image(fitz.Rect(50, 100, 200, 250), stream=_create_image_pixmap_bytes())
    low_doc.save(low_text_path)
    low_doc.close()

    low_res = extractor.extract(low_text_path)
    assert low_res.status == "needs_ocr"
    assert low_res.needs_ocr is True
    assert low_res.low_text_pages == [1]



def test_pdf_extractor_mixed_pages_document_average_vs_per_page(tmp_path: Path) -> None:
    """Mixed document records per-page low_text_pages while using doc average for needs_ocr."""
    mixed_path = tmp_path / "mixed.pdf"
    doc = fitz.open()
    p1 = doc.new_page()
    p1.insert_text((72, 72), "\n".join(["A" * 50] * 4))
    p2 = doc.new_page()
    p2.insert_image(fitz.Rect(50, 50, 200, 200), stream=_create_image_pixmap_bytes())
    p3 = doc.new_page()
    p3.insert_text((72, 72), "Short")
    doc.save(mixed_path)
    doc.close()

    extractor = PDFExtractor(Settings(data_dir=tmp_path / "data", pdf_ocr_min_chars_per_page=50))
    res = extractor.extract(mixed_path)

    # avg_alnum = (200 + 0 + 5) / 3 = 68.3 >= 50 -> extracted, while low_text_pages tracks [2, 3].
    assert res.status == "extracted"
    assert res.needs_ocr is False
    assert res.low_text_pages == [2, 3]
    assert res.pages[0].has_insufficient_text is False
    assert res.pages[1].has_insufficient_text is True
    assert res.pages[2].has_insufficient_text is True
