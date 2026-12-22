"""PyMuPDF-based page-by-page PDF text extraction and OCR-need detection."""

from pathlib import Path
from typing import Literal

import fitz
from pydantic import BaseModel, Field

from app.core.config import Settings, get_settings
from app.core.logging import get_logger

logger = get_logger(__name__)


class ExtractedPage(BaseModel):
    """Extracted text and density metadata for a single 1-based PDF page."""

    page_number: int = Field(..., ge=1)
    text: str
    char_count: int = Field(..., ge=0)
    alnum_char_count: int = Field(..., ge=0)
    image_count: int = Field(..., ge=0)
    has_insufficient_text: bool = False


class PDFExtractionResult(BaseModel):
    """Structured extraction output produced without performing OCR."""

    status: Literal["extracted", "needs_ocr", "empty", "failed"]
    page_count: int = Field(default=0, ge=0)
    extracted_char_count: int = Field(default=0, ge=0)
    needs_ocr: bool = False
    pages: list[ExtractedPage] = Field(default_factory=list)
    low_text_pages: list[int] = Field(default_factory=list)
    error_message: str | None = None


class PDFExtractor:
    """Extracts text page-by-page using PyMuPDF and flags scanned/image-only PDFs."""

    def __init__(self, settings: Settings | None = None) -> None:
        self.settings = settings or get_settings()

    def extract(self, pdf_path: Path) -> PDFExtractionResult:
        """Open a local PDF safely and extract text per page preserving 1-based page numbers."""
        if not pdf_path.is_file():
            return PDFExtractionResult(
                status="failed",
                error_message=f"PDF file not found: {pdf_path.name}",
            )

        min_chars_per_page = self.settings.pdf_ocr_min_chars_per_page

        try:
            with fitz.open(pdf_path) as doc:
                if doc.is_encrypted or getattr(doc, "needs_pass", False):
                    return PDFExtractionResult(
                        status="failed",
                        page_count=0,
                        needs_ocr=False,
                        error_message="PDF is encrypted or password-protected.",
                    )

                page_count = doc.page_count
                if page_count == 0:
                    return PDFExtractionResult(
                        status="empty",
                        page_count=0,
                        extracted_char_count=0,
                        needs_ocr=False,
                    )

                pages: list[ExtractedPage] = []
                low_text_pages: list[int] = []
                total_chars = 0
                total_alnum = 0
                total_images = 0

                for zero_idx in range(page_count):
                    page_number = zero_idx + 1
                    page = doc.load_page(zero_idx)
                    raw_text = page.get_text("text") or ""
                    char_count = len(raw_text.strip())
                    alnum_count = sum(1 for ch in raw_text if ch.isalnum())
                    image_count = len(page.get_images(full=False))
                    insufficient = alnum_count < min_chars_per_page

                    if insufficient:
                        low_text_pages.append(page_number)

                    total_chars += char_count
                    total_alnum += alnum_count
                    total_images += image_count

                    pages.append(
                        ExtractedPage(
                            page_number=page_number,
                            text=raw_text,
                            char_count=char_count,
                            alnum_char_count=alnum_count,
                            image_count=image_count,
                            has_insufficient_text=insufficient,
                        )
                    )

                avg_alnum = total_alnum / page_count
                if total_alnum == 0 and total_images == 0:
                    return PDFExtractionResult(
                        status="empty",
                        page_count=page_count,
                        extracted_char_count=0,
                        needs_ocr=False,
                        pages=pages,
                        low_text_pages=low_text_pages,
                    )

                if avg_alnum < min_chars_per_page or (total_alnum == 0 and total_images > 0):
                    logger.info(
                        "Flagged %s as needs_ocr (pages=%d, avg_alnum=%.1f, images=%d)",
                        pdf_path.name,
                        page_count,
                        avg_alnum,
                        total_images,
                    )
                    return PDFExtractionResult(
                        status="needs_ocr",
                        page_count=page_count,
                        extracted_char_count=total_chars,
                        needs_ocr=True,
                        pages=pages,
                        low_text_pages=low_text_pages,
                    )

                return PDFExtractionResult(
                    status="extracted",
                    page_count=page_count,
                    extracted_char_count=total_chars,
                    needs_ocr=False,
                    pages=pages,
                    low_text_pages=low_text_pages,
                )
        except Exception as exc:
            logger.warning("PyMuPDF failed to extract %s: %s", pdf_path.name, exc)
            return PDFExtractionResult(
                status="failed",
                error_message=f"Failed to extract PDF ({type(exc).__name__}).",
            )
