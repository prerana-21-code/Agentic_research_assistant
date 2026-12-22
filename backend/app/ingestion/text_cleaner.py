"""Conservative scientific text cleaner preserving meaning, equations, and page provenance."""

from collections import Counter
import math
import re
from typing import Literal

from pydantic import BaseModel, Field

from app.ingestion.pdf_extractor import ExtractedPage, PDFExtractionResult

_CONTROL_CHARS_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
_HORIZONTAL_SPACE_RE = re.compile(r"[ \t\f\v]+")
_EXCESS_NEWLINES_RE = re.compile(r"\n{3,}")
_LINE_HYPHEN_RE = re.compile(r"([A-Za-z0-9]+)-\n([A-Za-z0-9]+)")
_PAGE_NUMBER_ONLY_RE = re.compile(
    r"^(?:page\s+\d+(?:\s+of\s+\d+)?|[-–—]?\s*\d+\s*[-–—]?|\d+\s*/\s*\d+)$",
    re.IGNORECASE,
)
_SECTION_HEADING_RE = re.compile(
    r"^(?:\d+(?:\.\d+)*\.?\s+[A-Z]|abstract\b|introduction\b|conclusion\b|references\b)",
    re.IGNORECASE,
)
_LIST_ITEM_RE = re.compile(r"^(?:[-*•▪]|\d+[.)]|\(\d+\)|\[[0-9]+\])\s+")

# Legitimate hyphenated prefixes in scientific literature that must remain hyphenated
# even when wrapped across a line break.
_PRESERVE_HYPHEN_PREFIXES = {
    "anti",
    "auto",
    "bio",
    "co",
    "cross",
    "de",
    "end",
    "few",
    "fine",
    "full",
    "half",
    "high",
    "inter",
    "intra",
    "large",
    "long",
    "low",
    "macro",
    "meta",
    "micro",
    "multi",
    "non",
    "one",
    "open",
    "post",
    "pre",
    "pseudo",
    "quasi",
    "re",
    "real",
    "self",
    "semi",
    "short",
    "state",
    "sub",
    "super",
    "two",
    "well",
    "zero",
}


class CleanedPage(BaseModel):
    """Cleaned text and provenance metadata for a single PDF page."""

    page_number: int = Field(..., ge=1)
    text: str
    char_count: int = Field(..., ge=0)
    removed_header: str | None = None
    removed_footer: str | None = None


class TextCleaningResult(BaseModel):
    """Structured output returned by TextCleaner."""

    status: Literal["cleaned", "skipped", "failed"]
    pages: list[CleanedPage] = Field(default_factory=list)
    total_chars: int = Field(default=0, ge=0)
    removed_headers_count: int = Field(default=0, ge=0)
    removed_footers_count: int = Field(default=0, ge=0)
    error_message: str | None = None


def _normalize_margin_signature(line: str) -> str:
    """Normalize a candidate header/footer line purely for cross-page repetition matching."""
    stripped = line.strip()
    if _PAGE_NUMBER_ONLY_RE.match(stripped):
        return "__PAGE_NUM__"
    digits_masked = re.sub(r"\d+", "#", stripped)
    return _HORIZONTAL_SPACE_RE.sub(" ", digits_masked).strip().lower()


def _repair_hyphenated_line_breaks(text: str) -> str:
    """Rejoin PDF line-break word splits while preserving legitimate scientific compounds."""

    def _replace(match: re.Match[str]) -> str:
        left = match.group(1)
        right = match.group(2)
        if (
            len(left) < 2
            or len(right) < 2
            or not left.isalpha()
            or not right.islower()
            or left.lower() in _PRESERVE_HYPHEN_PREFIXES
        ):
            return f"{left}-{right}"
        return f"{left}{right}"

    return _LINE_HYPHEN_RE.sub(_replace, text)


def _normalize_line_whitespace(raw_text: str) -> list[str]:
    """Normalize line endings, invisible characters, and horizontal whitespace per line."""
    normalized = raw_text.replace("\r\n", "\n").replace("\r", "\n")
    normalized = normalized.replace("\u00a0", " ").replace("\u200b", "").replace("\ufeff", "")
    normalized = normalized.replace("\u00ad\n", "\n").replace("\u00ad", "")
    normalized = _CONTROL_CHARS_RE.sub("", normalized)

    lines: list[str] = []
    for line in normalized.split("\n"):
        cleaned_line = _HORIZONTAL_SPACE_RE.sub(" ", line).strip()
        lines.append(cleaned_line)
    return lines


def _reflow_paragraph_lines(text: str) -> str:
    """Join wrapped lines inside paragraphs while preserving paragraph and list boundaries."""
    paragraphs = _EXCESS_NEWLINES_RE.sub("\n\n", text.strip()).split("\n\n")
    rebuilt_paragraphs: list[str] = []

    for para in paragraphs:
        raw_lines = [ln.strip() for ln in para.split("\n") if ln.strip()]
        if not raw_lines:
            continue

        joined = _repair_hyphenated_line_breaks("\n".join(raw_lines))
        lines = [ln.strip() for ln in joined.split("\n") if ln.strip()]

        buffer: list[str] = []
        for idx, line in enumerate(lines):
            if idx == 0:
                buffer.append(line)
                continue
            prev = buffer[-1]
            # Keep line break before list items or explicit short headings ending without punctuation.
            if _LIST_ITEM_RE.match(line) or (
                len(prev) < 60
                and not prev[-1] in ".!?:,;-"
                and _SECTION_HEADING_RE.match(prev)
            ):
                buffer.append("\n" + line)
            else:
                buffer.append(" " + line)

        rebuilt_paragraphs.append("".join(buffer).strip())

    return "\n\n".join(rebuilt_paragraphs)


class TextCleaner:
    """Conservative scientific text cleaner retaining case, equations, citations, and pages."""

    @staticmethod
    def _detect_repeated_margin_signatures(
        page_lines: list[list[str]],
        *,
        is_header: bool,
    ) -> set[str]:
        """Identify high-confidence repeated header or footer signatures across pages."""
        non_empty_pages = [
            [ln for ln in lines if ln] for lines in page_lines if any(ln for ln in lines)
        ]
        num_pages = len(non_empty_pages)
        if num_pages < 3:
            return set()

        signatures: list[str] = []
        for lines in non_empty_pages:
            candidate = lines[0] if is_header else lines[-1]
            if len(candidate) > 120:
                continue
            if _SECTION_HEADING_RE.match(candidate) and not _PAGE_NUMBER_ONLY_RE.match(candidate):
                continue
            signatures.append(_normalize_margin_signature(candidate))

        counts = Counter(sig for sig in signatures if sig)
        min_required = max(3, math.ceil(num_pages * 0.6))
        matched: set[str] = set()
        for sig, count in counts.items():
            if sig == "__PAGE_NUM__" and count >= 2:
                matched.add(sig)
            elif count >= min_required:
                matched.add(sig)
        return matched

    def clean_pages(self, pages: list[ExtractedPage]) -> TextCleaningResult:
        """Clean extracted PDF pages conservatively while preserving 1-based page numbers."""
        if not pages:
            return TextCleaningResult(
                status="skipped",
                pages=[],
                total_chars=0,
            )

        normalized_per_page = [_normalize_line_whitespace(p.text) for p in pages]
        header_sigs = self._detect_repeated_margin_signatures(
            normalized_per_page, is_header=True
        )
        footer_sigs = self._detect_repeated_margin_signatures(
            normalized_per_page, is_header=False
        )

        cleaned_pages: list[CleanedPage] = []
        removed_headers_count = 0
        removed_footers_count = 0
        total_chars = 0

        for page_obj, lines in zip(pages, normalized_per_page):
            working = list(lines)
            removed_header: str | None = None
            removed_footer: str | None = None

            # Trim outer blank lines before checking first/last non-empty line.
            while working and not working[0]:
                working.pop(0)
            while working and not working[-1]:
                working.pop()

            if working and header_sigs:
                top_sig = _normalize_margin_signature(working[0])
                if top_sig in header_sigs:
                    removed_header = working.pop(0)
                    removed_headers_count += 1

            while working and not working[-1]:
                working.pop()

            if working and footer_sigs:
                bottom_sig = _normalize_margin_signature(working[-1])
                if bottom_sig in footer_sigs:
                    removed_footer = working.pop()
                    removed_footers_count += 1

            cleaned_text = _reflow_paragraph_lines("\n".join(working))
            char_count = len(cleaned_text)
            total_chars += char_count

            cleaned_pages.append(
                CleanedPage(
                    page_number=page_obj.page_number,
                    text=cleaned_text,
                    char_count=char_count,
                    removed_header=removed_header,
                    removed_footer=removed_footer,
                )
            )

        status: Literal["cleaned", "skipped"] = "cleaned" if total_chars > 0 else "skipped"
        return TextCleaningResult(
            status=status,
            pages=cleaned_pages,
            total_chars=total_chars,
            removed_headers_count=removed_headers_count,
            removed_footers_count=removed_footers_count,
        )

    def clean_extraction(self, extraction: PDFExtractionResult) -> TextCleaningResult:
        """Clean pages from a PDFExtractionResult, skipping non-extracted documents safely."""
        if extraction.status != "extracted":
            return TextCleaningResult(
                status="skipped",
                pages=[],
                total_chars=0,
                error_message=extraction.error_message,
            )
        return self.clean_pages(extraction.pages)
