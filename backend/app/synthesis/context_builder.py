"""Bounded synthesis context builder with prompt-injection escaping and budget tracking."""

from __future__ import annotations

import re
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from app.core.config import Settings, get_settings
from app.core.exceptions import ContextBuildError
from app.synthesis.retriever import RetrievedEvidenceBundle, RetrievedSynthesisEvidence
from app.synthesis.schemas import SynthesisSourceReference

_TRUNCATION_MARKER = " ... [TRUNCATED DUE TO CONTEXT BUDGET]"
_MIN_TRUNCATED_EXCERPT_CHARS = 40
_BOUNDARY_TAG_RE = re.compile(
    r"<(/?)(EVIDENCE_TEXT|RETRIEVED_EVIDENCE|RESEARCH_GOAL|RESEARCH_QUESTION|"
    r"PAPER_METADATA|PAPER_EVIDENCE|AGENT_INPUT|SYSTEM_INSTRUCTION|SYSTEM)>",
    re.IGNORECASE,
)

SynthesisExclusionReason = Literal["duplicate_source_id", "context_char_budget"]


def sanitize_untrusted_synthesis_text(text: str) -> str:
    """Neutralize XML-like prompt boundary tags inside untrusted retrieved paper text."""
    return _BOUNDARY_TAG_RE.sub(lambda m: f"[{m.group(1)}{m.group(2).upper()}]", text)


class ExcludedSynthesisEvidence(BaseModel):
    """Diagnostic record explaining why a retrieved evidence item was omitted from context."""

    model_config = ConfigDict(extra="forbid")

    source_id: str
    paper_id: int
    chunk_id: str
    reason: SynthesisExclusionReason


class IncludedSynthesisSource(BaseModel):
    """Evidence source admitted into formatted synthesis context."""

    model_config = ConfigDict(extra="forbid")

    source_id: str
    paper_id: int
    chunk_id: str
    chunk_index: int
    evidence_kind: Literal["chunk", "abstract"]
    is_abstract_only: bool
    page_start: int | None = None
    page_end: int | None = None
    excerpt: str
    original_char_count: int = Field(..., ge=1)
    included_char_count: int = Field(..., ge=1)
    is_truncated: bool = False


class PreparedSynthesisContext(BaseModel):
    """Bounded, provenance-preserving context bundle passed to ResearchPromptBuilder."""

    model_config = ConfigDict(extra="forbid")

    included_sources: list[IncludedSynthesisSource] = Field(default_factory=list)
    included_source_map: dict[str, RetrievedSynthesisEvidence] = Field(default_factory=dict)
    excluded_sources: list[ExcludedSynthesisEvidence] = Field(default_factory=list)
    formatted_context: str = ""
    paper_roster_block: str = ""
    total_input_sources: int = Field(default=0, ge=0)
    included_source_count: int = Field(default=0, ge=0)
    excluded_source_count: int = Field(default=0, ge=0)
    truncated_source_count: int = Field(default=0, ge=0)
    total_context_chars: int = Field(default=0, ge=0)
    max_context_chars: int = Field(..., ge=1)
    per_paper_included_counts: dict[int, int] = Field(default_factory=dict)

    def to_source_references(
        self,
        bundle: RetrievedEvidenceBundle,
    ) -> list[SynthesisSourceReference]:
        """Materialize trusted SynthesisSourceReference records for included sources."""
        refs: list[SynthesisSourceReference] = []
        for inc in self.included_sources:
            ev = self.included_source_map[inc.source_id]
            meta = bundle.paper_metadata[ev.paper_id]
            refs.append(
                SynthesisSourceReference(
                    source_id=ev.source_id,
                    chunk_id=ev.chunk_id,
                    paper_id=ev.paper_id,
                    chunk_index=ev.chunk_index,
                    evidence_kind=ev.evidence_kind,
                    is_abstract_only=ev.is_abstract_only,
                    title=meta.title,
                    authors=list(meta.authors),
                    doi=meta.doi,
                    publication_year=meta.publication_year,
                    venue=meta.venue,
                    url=meta.url,
                    source=meta.source,
                    page_start=ev.page_start,
                    page_end=ev.page_end,
                    bm25_rank=ev.bm25_rank,
                    bm25_score=ev.bm25_score,
                    semantic_rank=ev.semantic_rank,
                    semantic_score=ev.semantic_score,
                    rrf_score=ev.rrf_score,
                    excerpt=inc.excerpt,
                    is_truncated=inc.is_truncated,
                )
            )
        return refs


def _format_page_label(page_start: int | None, page_end: int | None) -> str:
    """Format 1-based page provenance cleanly."""
    if page_start is None and page_end is None:
        return "N/A"
    if page_start is not None and page_end is not None:
        return f"p.{page_start}" if page_start == page_end else f"pp.{page_start}-{page_end}"
    single = page_start if page_start is not None else page_end
    return f"p.{single}"


def _format_evidence_header(item: RetrievedSynthesisEvidence) -> str:
    """Render full non-truncatable header line preserving source ID and DB provenance."""
    meta = item.paper_metadata
    safe_title = sanitize_untrusted_synthesis_text(meta.title.strip())
    authors_str = ", ".join(meta.authors[:4]) if meta.authors else "Unknown"
    if len(meta.authors) > 4:
        authors_str = f"{authors_str} et al."
    safe_authors = sanitize_untrusted_synthesis_text(authors_str)
    year_str = str(meta.publication_year) if meta.publication_year is not None else "N/A"
    doi_str = sanitize_untrusted_synthesis_text(meta.doi) if meta.doi else "N/A"
    venue_str = sanitize_untrusted_synthesis_text(meta.venue) if meta.venue else "N/A"

    if item.is_abstract_only or item.evidence_kind == "abstract":
        coverage_label = "ABSTRACT ONLY (NO FULL-TEXT CHUNKS)"
        return (
            f"[{item.source_id}] Coverage: {coverage_label} | Paper ID: {item.paper_id} | "
            f"Title: {safe_title} | Authors: {safe_authors} | Year: {year_str} | "
            f"Venue: {venue_str} | DOI: {doi_str} | Chunk ID: {item.chunk_id}"
        )

    page_str = _format_page_label(item.page_start, item.page_end)
    prov_parts: list[str] = []
    if item.rrf_score is not None:
        prov_parts.append(f"RRF={item.rrf_score:.4f}")
    if item.bm25_rank is not None:
        prov_parts.append(f"BM25=#{item.bm25_rank}")
    if item.semantic_rank is not None:
        prov_parts.append(f"Semantic=#{item.semantic_rank}")
    prov_str = ", ".join(prov_parts) if prov_parts else "Direct Chunk"

    return (
        f"[{item.source_id}] Coverage: FULL-TEXT CHUNK | Paper ID: {item.paper_id} | "
        f"Title: {safe_title} | Authors: {safe_authors} | Year: {year_str} | "
        f"Venue: {venue_str} | DOI: {doi_str} | Chunk ID: {item.chunk_id} | "
        f"Pages: {page_str} | Provenance: {prov_str}"
    )


def _render_evidence_block(header: str, safe_body: str) -> str:
    """Wrap escaped paper content inside explicit <EVIDENCE_TEXT> delimiters."""
    return f"{header}\n<EVIDENCE_TEXT>\n{safe_body}\n</EVIDENCE_TEXT>"


def _truncate_text_at_word_boundary(text: str, max_len: int) -> str:
    """Truncate text cleanly at a word boundary without exceeding max_len."""
    if max_len <= 0:
        return ""
    if len(text) <= max_len:
        return text
    cutoff = text.rfind(" ", 0, max_len + 1)
    if cutoff < max(1, max_len // 2):
        cutoff = max_len
    return text[:cutoff].rstrip()


def _round_robin_by_paper(
    items: list[RetrievedSynthesisEvidence],
    paper_order: list[int],
) -> list[RetrievedSynthesisEvidence]:
    """Interleave evidence items across papers so tight character budgets stay balanced."""
    grouped: dict[int, list[RetrievedSynthesisEvidence]] = {pid: [] for pid in paper_order}
    for item in items:
        grouped.setdefault(item.paper_id, []).append(item)

    ordered: list[RetrievedSynthesisEvidence] = []
    max_len = max((len(v) for v in grouped.values()), default=0)
    for idx in range(max_len):
        for pid in paper_order:
            bucket = grouped.get(pid, [])
            if idx < len(bucket):
                ordered.append(bucket[idx])
    return ordered


def _build_paper_roster(
    bundle: RetrievedEvidenceBundle,
    per_paper_included: dict[int, int],
) -> str:
    """Build compact trusted paper roster listing coverage per selected paper."""
    lines: list[str] = []
    for pid in bundle.selected_paper_ids:
        meta = bundle.paper_metadata[pid]
        cov = bundle.paper_coverage.get(pid, "insufficient")
        year_str = str(meta.publication_year) if meta.publication_year is not None else "N/A"
        safe_title = sanitize_untrusted_synthesis_text(meta.title)
        count = per_paper_included.get(pid, 0)
        lines.append(
            f"- paper_id={pid} | coverage={cov} | included_sources={count} | "
            f"year={year_str} | title={safe_title}"
        )
    return "\n".join(lines)


class ResearchContextBuilder:
    """Assembles bounded, injection-escaped evidence context from RetrievedEvidenceBundle."""

    def __init__(self, settings: Settings | None = None) -> None:
        self.settings = settings or get_settings()

    def build(
        self,
        bundle: RetrievedEvidenceBundle,
        *,
        max_context_chars: int | None = None,
    ) -> PreparedSynthesisContext:
        """Build bounded synthesis context, preserving headers and escaping untrusted text."""
        if not isinstance(bundle, RetrievedEvidenceBundle):
            raise ContextBuildError(
                f"Expected RetrievedEvidenceBundle, got {type(bundle).__name__}."
            )

        resolved_budget = (
            max_context_chars
            if max_context_chars is not None
            else self.settings.research_synthesis_max_context_chars
        )
        if isinstance(resolved_budget, bool) or not isinstance(resolved_budget, int) or resolved_budget < 200:
            raise ContextBuildError("max_context_chars must be an integer >= 200.")

        if not bundle.evidence_items:
            roster = _build_paper_roster(bundle, {pid: 0 for pid in bundle.selected_paper_ids})
            return PreparedSynthesisContext(
                paper_roster_block=roster,
                max_context_chars=resolved_budget,
                per_paper_included_counts={pid: 0 for pid in bundle.selected_paper_ids},
            )

        ordered_items = _round_robin_by_paper(
            bundle.evidence_items,
            bundle.selected_paper_ids,
        )

        seen_source_ids: set[str] = set()
        included_sources: list[IncludedSynthesisSource] = []
        included_source_map: dict[str, RetrievedSynthesisEvidence] = {}
        excluded_sources: list[ExcludedSynthesisEvidence] = []
        rendered_blocks: list[str] = []
        used_chars = 0
        truncated_count = 0
        per_paper_included: dict[int, int] = {pid: 0 for pid in bundle.selected_paper_ids}

        for item in ordered_items:
            if item.source_id in seen_source_ids:
                excluded_sources.append(
                    ExcludedSynthesisEvidence(
                        source_id=item.source_id,
                        paper_id=item.paper_id,
                        chunk_id=item.chunk_id,
                        reason="duplicate_source_id",
                    )
                )
                continue
            seen_source_ids.add(item.source_id)

            header = _format_evidence_header(item)
            safe_body = sanitize_untrusted_synthesis_text(item.text.strip())
            full_block = _render_evidence_block(header, safe_body)
            separator_len = 2 if rendered_blocks else 0
            remaining = resolved_budget - used_chars - separator_len

            if len(full_block) <= remaining:
                rendered_blocks.append(full_block)
                used_chars += separator_len + len(full_block)
                included_sources.append(
                    IncludedSynthesisSource(
                        source_id=item.source_id,
                        paper_id=item.paper_id,
                        chunk_id=item.chunk_id,
                        chunk_index=item.chunk_index,
                        evidence_kind=item.evidence_kind,
                        is_abstract_only=item.is_abstract_only,
                        page_start=item.page_start,
                        page_end=item.page_end,
                        excerpt=safe_body,
                        original_char_count=len(safe_body),
                        included_char_count=len(safe_body),
                        is_truncated=False,
                    )
                )
                included_source_map[item.source_id] = item
                per_paper_included[item.paper_id] = per_paper_included.get(item.paper_id, 0) + 1
                continue

            # Never truncate provenance header; only truncate body excerpt when meaningful space remains.
            wrapper_len = len(_render_evidence_block(header, ""))
            max_excerpt_len = remaining - wrapper_len - len(_TRUNCATION_MARKER)
            if max_excerpt_len >= _MIN_TRUNCATED_EXCERPT_CHARS:
                truncated_body = _truncate_text_at_word_boundary(safe_body, max_excerpt_len)
                if truncated_body:
                    marked_body = f"{truncated_body}{_TRUNCATION_MARKER}"
                    truncated_block = _render_evidence_block(header, marked_body)
                    rendered_blocks.append(truncated_block)
                    used_chars += separator_len + len(truncated_block)
                    truncated_count += 1
                    included_sources.append(
                        IncludedSynthesisSource(
                            source_id=item.source_id,
                            paper_id=item.paper_id,
                            chunk_id=item.chunk_id,
                            chunk_index=item.chunk_index,
                            evidence_kind=item.evidence_kind,
                            is_abstract_only=item.is_abstract_only,
                            page_start=item.page_start,
                            page_end=item.page_end,
                            excerpt=marked_body,
                            original_char_count=len(safe_body),
                            included_char_count=len(truncated_body),
                            is_truncated=True,
                        )
                    )
                    included_source_map[item.source_id] = item
                    per_paper_included[item.paper_id] = per_paper_included.get(item.paper_id, 0) + 1
                    continue

            excluded_sources.append(
                ExcludedSynthesisEvidence(
                    source_id=item.source_id,
                    paper_id=item.paper_id,
                    chunk_id=item.chunk_id,
                    reason="context_char_budget",
                )
            )

        formatted_context = "\n\n".join(rendered_blocks)
        roster = _build_paper_roster(bundle, per_paper_included)

        return PreparedSynthesisContext(
            included_sources=included_sources,
            included_source_map=included_source_map,
            excluded_sources=excluded_sources,
            formatted_context=formatted_context,
            paper_roster_block=roster,
            total_input_sources=len(ordered_items),
            included_source_count=len(included_sources),
            excluded_source_count=len(excluded_sources),
            truncated_source_count=truncated_count,
            total_context_chars=len(formatted_context),
            max_context_chars=resolved_budget,
            per_paper_included_counts=per_paper_included,
        )
