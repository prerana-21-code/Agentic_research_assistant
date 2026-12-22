"""Cross-source paper deduplication with independent citation-count preservation."""

from pydantic import BaseModel, Field

from app.collectors.base import NormalizedPaper, SourceMetadataRecord


class DeduplicatedPaper(BaseModel):
    """Canonical merged paper item along with non-merging duplicate-title signals."""

    paper: NormalizedPaper
    merged_count: int = 1
    potential_title_duplicate_indices: list[int] = Field(default_factory=list)
    potential_existing_paper_ids: list[int] = Field(default_factory=list)


class DeduplicationResult(BaseModel):
    """Summary and items produced by PaperDeduplicator."""

    items: list[DeduplicatedPaper] = Field(default_factory=list)
    total_input: int = 0
    total_unique: int = 0
    duplicates_merged: int = 0
    title_warning_count: int = 0


class PaperDeduplicator:
    """Deduplicates NormalizedPaper batches by DOI and source IDs.

    Priority order:
      1. Exact match on normalized DOI.
      2. Exact match on (source, source_paper_id).
      3. Normalized title is recorded only as a supporting warning signal—it never
         unconditionally merges distinct papers lacking matching identifiers.

    Each matched source keeps its own independent citation_count in ``paper.sources``.
    """

    @staticmethod
    def _merge_source_records(
        existing_sources: list[SourceMetadataRecord],
        incoming_sources: list[SourceMetadataRecord],
    ) -> list[SourceMetadataRecord]:
        """Append unseen (source, source_paper_id) records or refresh matching ones."""
        by_key: dict[tuple[str, str], int] = {
            (src.source, src.source_paper_id): idx
            for idx, src in enumerate(existing_sources)
        }
        merged = list(existing_sources)

        for inc in incoming_sources:
            key = (inc.source, inc.source_paper_id)
            if key in by_key:
                idx = by_key[key]
                current = merged[idx]
                merged[idx] = SourceMetadataRecord(
                    source=current.source,
                    source_paper_id=current.source_paper_id,
                    source_url=current.source_url or inc.source_url,
                    source_pdf_url=current.source_pdf_url or inc.source_pdf_url,
                    citation_count=(
                        inc.citation_count
                        if inc.citation_count is not None
                        else current.citation_count
                    ),
                    raw_metadata=inc.raw_metadata or current.raw_metadata,
                )
            else:
                by_key[key] = len(merged)
                merged.append(inc)

        return merged

    def _merge_papers(self, target: NormalizedPaper, incoming: NormalizedPaper) -> NormalizedPaper:
        """Enrich missing descriptive metadata and preserve independent source provenance."""
        merged_sources = self._merge_source_records(target.sources, incoming.sources)
        return NormalizedPaper(
            title=target.title or incoming.title,
            normalized_title=target.normalized_title or incoming.normalized_title,
            authors=target.authors if target.authors else incoming.authors,
            abstract=target.abstract or incoming.abstract,
            doi=target.doi or incoming.doi,
            publication_year=target.publication_year or incoming.publication_year,
            venue=target.venue or incoming.venue,
            primary_source=target.primary_source,
            primary_source_paper_id=target.primary_source_paper_id,
            url=target.url or incoming.url,
            pdf_url=target.pdf_url or incoming.pdf_url,
            is_open_access=target.is_open_access or incoming.is_open_access,
            sources=merged_sources,
        )

    def deduplicate_batch(self, papers: list[NormalizedPaper]) -> DeduplicationResult:
        """Deduplicate a list of NormalizedPaper records within a batch."""
        canonical_entries: list[DeduplicatedPaper] = []
        doi_index: dict[str, int] = {}
        source_id_index: dict[tuple[str, str], int] = {}
        title_index: dict[str, list[int]] = {}
        duplicates_merged = 0

        for incoming in papers:
            matched_idx: int | None = None

            if incoming.doi and incoming.doi in doi_index:
                matched_idx = doi_index[incoming.doi]
            else:
                for src in incoming.sources:
                    key = (src.source, src.source_paper_id)
                    if key in source_id_index:
                        matched_idx = source_id_index[key]
                        break

            if matched_idx is not None:
                entry = canonical_entries[matched_idx]
                entry.paper = self._merge_papers(entry.paper, incoming)
                entry.merged_count += 1
                duplicates_merged += 1

                if entry.paper.doi:
                    doi_index[entry.paper.doi] = matched_idx
                for src in entry.paper.sources:
                    source_id_index[(src.source, src.source_paper_id)] = matched_idx
                continue

            new_idx = len(canonical_entries)
            new_entry = DeduplicatedPaper(paper=incoming)

            # Check normalized_title as a supporting duplicate-warning signal only.
            if incoming.normalized_title and incoming.normalized_title in title_index:
                prior_indices = title_index[incoming.normalized_title]
                for prior_idx in prior_indices:
                    new_entry.potential_title_duplicate_indices.append(prior_idx)
                    canonical_entries[prior_idx].potential_title_duplicate_indices.append(new_idx)

            canonical_entries.append(new_entry)

            if incoming.doi:
                doi_index[incoming.doi] = new_idx
            for src in incoming.sources:
                source_id_index[(src.source, src.source_paper_id)] = new_idx
            if incoming.normalized_title:
                title_index.setdefault(incoming.normalized_title, []).append(new_idx)

        warning_count = sum(
            1 for entry in canonical_entries if entry.potential_title_duplicate_indices
        )
        return DeduplicationResult(
            items=canonical_entries,
            total_input=len(papers),
            total_unique=len(canonical_entries),
            duplicates_merged=duplicates_merged,
            title_warning_count=warning_count,
        )

    @staticmethod
    def annotate_existing_title_signals(
        result: DeduplicationResult,
        existing_title_map: dict[str, list[int]],
    ) -> DeduplicationResult:
        """Attach existing catalog paper IDs that share a normalized title as warnings."""
        for entry in result.items:
            norm_title = entry.paper.normalized_title
            if norm_title in existing_title_map:
                entry.potential_existing_paper_ids = list(existing_title_map[norm_title])
        result.title_warning_count = sum(
            1
            for entry in result.items
            if entry.potential_title_duplicate_indices or entry.potential_existing_paper_ids
        )
        return result
