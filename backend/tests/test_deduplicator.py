"""Unit tests for cross-source deduplication and independent citation preservation."""

from app.collectors.base import NormalizedPaper
from app.collectors.deduplicator import PaperDeduplicator


def test_deduplicator_merges_by_doi_and_preserves_independent_citations() -> None:
    """Matching DOIs merge descriptive fields while preserving per-source citation counts."""
    oa_paper = NormalizedPaper.from_raw(
        title="Retrieval-Augmented Generation",
        source="openalex",
        source_paper_id="W100",
        authors=["Patrick Lewis"],
        abstract=None,
        doi="https://doi.org/10.5555/RAG.2020",
        publication_year=2020,
        citation_count=1200,
    )
    s2_paper = NormalizedPaper.from_raw(
        title="Retrieval-Augmented Generation",
        source="semantic_scholar",
        source_paper_id="S200",
        authors=["Patrick Lewis", "Ethan Perez"],
        abstract="RAG combines parametric and non-parametric memory.",
        doi="10.5555/rag.2020",
        publication_year=2020,
        pdf_url="https://arxiv.org/pdf/2005.11401.pdf",
        is_open_access=True,
        citation_count=1480,
    )

    deduplicator = PaperDeduplicator()
    result = deduplicator.deduplicate_batch([oa_paper, s2_paper])

    assert result.total_input == 2
    assert result.total_unique == 1
    assert result.duplicates_merged == 1

    merged = result.items[0].paper
    assert merged.abstract == "RAG combines parametric and non-parametric memory."
    assert merged.pdf_url == "https://arxiv.org/pdf/2005.11401.pdf"
    assert merged.is_open_access is True
    assert len(merged.sources) == 2

    citations = {s.source: s.citation_count for s in merged.sources}
    assert citations == {"openalex": 1200, "semantic_scholar": 1480}


def test_deduplicator_allows_multiple_ids_from_same_provider_and_matches_source_id() -> None:
    """Two OpenAlex IDs with the same DOI collapse; identical (source, id) without DOI collapses."""
    oa_preprint = NormalizedPaper.from_raw(
        title="Paper Version A",
        source="openalex",
        source_paper_id="W-PREPRINT",
        doi="10.1000/versioned",
        citation_count=5,
    )
    oa_published = NormalizedPaper.from_raw(
        title="Paper Version A",
        source="openalex",
        source_paper_id="W-PUBLISHED",
        doi="10.1000/versioned",
        citation_count=20,
    )
    no_doi_1 = NormalizedPaper.from_raw(
        title="Workshop Paper",
        source="semantic_scholar",
        source_paper_id="S-WORKSHOP-1",
        citation_count=3,
    )
    no_doi_repeat = NormalizedPaper.from_raw(
        title="Workshop Paper",
        source="semantic_scholar",
        source_paper_id="S-WORKSHOP-1",
        abstract="Updated abstract.",
        citation_count=4,
    )

    deduplicator = PaperDeduplicator()
    result = deduplicator.deduplicate_batch(
        [oa_preprint, oa_published, no_doi_1, no_doi_repeat]
    )

    assert result.total_unique == 2
    assert len(result.items[0].paper.sources) == 2
    assert {s.source_paper_id for s in result.items[0].paper.sources} == {
        "W-PREPRINT",
        "W-PUBLISHED",
    }
    assert result.items[1].paper.abstract == "Updated abstract."
    assert result.items[1].paper.sources[0].citation_count == 4


def test_title_signal_warns_without_unconditional_merging() -> None:
    """Identical normalized titles without matching IDs emit warnings instead of merging."""
    p1 = NormalizedPaper.from_raw(
        title="A Survey on RAG",
        source="openalex",
        source_paper_id="W1",
        doi=None,
        citation_count=10,
    )
    p2 = NormalizedPaper.from_raw(
        title="A Survey on RAG!",
        source="semantic_scholar",
        source_paper_id="S2",
        doi=None,
        citation_count=15,
    )

    deduplicator = PaperDeduplicator()
    result = deduplicator.deduplicate_batch([p1, p2])
    deduplicator.annotate_existing_title_signals(
        result,
        existing_title_map={"a survey on rag": [99]},
    )

    assert result.total_unique == 2
    assert result.duplicates_merged == 0
    assert result.items[0].potential_title_duplicate_indices == [1]
    assert result.items[1].potential_title_duplicate_indices == [0]
    assert result.items[0].potential_existing_paper_ids == [99]
    assert result.title_warning_count == 2
