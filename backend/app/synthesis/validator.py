"""Deterministic provenance validator and trusted DB metadata hydrator for V1.0 synthesis."""

from __future__ import annotations

from dataclasses import dataclass

from pydantic import BaseModel, ConfigDict, Field

from app.core.exceptions import ResearchSynthesisError
from app.synthesis.context_builder import PreparedSynthesisContext
from app.synthesis.retriever import RetrievedEvidenceBundle, RetrievedSynthesisEvidence
from app.synthesis.schemas import (
    AIInterpretedLimitation,
    FindingsComparisonRow,
    FindingsComparisonSection,
    FindingsPaperCell,
    GroundedStatement,
    LimitationAnalysisSection,
    LiteratureReviewSection,
    LLMSynthesisDraft,
    MethodologyComparisonRow,
    MethodologyComparisonSection,
    PaperSynthesisItem,
    ResearchGapItem,
    ResearchSynthesisOutput,
    SynthesisCitation,
    SynthesisCitationAudit,
    SynthesisSourceReference,
    ThematicReviewBlock,
)


class ValidatedSynthesisOutcome(BaseModel):
    """Result of deterministic validation, trusted metadata hydration, and citation audit."""

    model_config = ConfigDict(extra="forbid")

    synthesis: ResearchSynthesisOutput
    referenced_sources: list[SynthesisSourceReference] = Field(default_factory=list)
    citation_audit: SynthesisCitationAudit
    warnings: list[str] = Field(default_factory=list)


@dataclass
class _AuditAccumulator:
    """Mutable collector tracking deterministic citation audit sets across all sections."""

    cited_source_ids: list[str]
    seen_cited: set[str]
    unknown_source_ids: list[str]
    seen_unknown: set[str]
    mismatched_source_ids: list[str]
    seen_mismatched: set[str]
    abstract_only_source_ids: list[str]
    seen_abstract_sources: set[str]
    abstract_only_paper_ids: list[int]
    seen_abstract_papers: set[int]
    warnings: list[str]

    @classmethod
    def create(cls) -> "_AuditAccumulator":
        return cls(
            cited_source_ids=[],
            seen_cited=set(),
            unknown_source_ids=[],
            seen_unknown=set(),
            mismatched_source_ids=[],
            seen_mismatched=set(),
            abstract_only_source_ids=[],
            seen_abstract_sources=set(),
            abstract_only_paper_ids=[],
            seen_abstract_papers=set(),
            warnings=[],
        )


def _validate_citation_list(
    citations: list[SynthesisCitation],
    *,
    allowed_sources: dict[str, RetrievedSynthesisEvidence],
    acc: _AuditAccumulator,
    section_label: str,
    expected_paper_id: int | None = None,
) -> list[SynthesisCitation]:
    """Validate citations against trusted allowed_sources and return hydrated valid citations."""
    valid_hydrated: list[SynthesisCitation] = []
    seen_local: set[str] = set()

    for cite in citations:
        sid = cite.source_id
        trusted = allowed_sources.get(sid)
        if trusted is None:
            if sid not in acc.seen_unknown:
                acc.seen_unknown.add(sid)
                acc.unknown_source_ids.append(sid)
            acc.warnings.append(
                f"{section_label}: rejected unknown citation source_id '{sid}'."
            )
            continue

        if cite.paper_id != trusted.paper_id or (
            expected_paper_id is not None and trusted.paper_id != expected_paper_id
        ):
            if sid not in acc.seen_mismatched:
                acc.seen_mismatched.add(sid)
                acc.mismatched_source_ids.append(sid)
            acc.warnings.append(
                f"{section_label}: source_id '{sid}' belongs to paper_id={trusted.paper_id}, "
                f"mismatching expected paper_id={expected_paper_id or cite.paper_id}."
            )
            continue

        meta = trusted.paper_metadata
        hydrated = SynthesisCitation(
            source_id=trusted.source_id,
            paper_id=trusted.paper_id,
            chunk_id=trusted.chunk_id,
            doi=meta.doi,
            page_start=trusted.page_start,
            page_end=trusted.page_end,
            evidence_kind=trusted.evidence_kind,
            is_abstract_only=trusted.is_abstract_only,
        )

        if trusted.source_id not in acc.seen_cited:
            acc.seen_cited.add(trusted.source_id)
            acc.cited_source_ids.append(trusted.source_id)
        if trusted.is_abstract_only:
            if trusted.source_id not in acc.seen_abstract_sources:
                acc.seen_abstract_sources.add(trusted.source_id)
                acc.abstract_only_source_ids.append(trusted.source_id)
            if trusted.paper_id not in acc.seen_abstract_papers:
                acc.seen_abstract_papers.add(trusted.paper_id)
                acc.abstract_only_paper_ids.append(trusted.paper_id)

        if trusted.source_id not in seen_local:
            seen_local.add(trusted.source_id)
            valid_hydrated.append(hydrated)

    return valid_hydrated


def _filter_grounded_statements(
    statements: list[GroundedStatement],
    *,
    allowed_sources: dict[str, RetrievedSynthesisEvidence],
    acc: _AuditAccumulator,
    section_label: str,
    expected_paper_id: int | None = None,
) -> list[GroundedStatement]:
    """Validate GroundedStatements and exclude any statement lacking valid citations."""
    kept: list[GroundedStatement] = []
    for idx, stmt in enumerate(statements, start=1):
        valid_cites = _validate_citation_list(
            stmt.citations,
            allowed_sources=allowed_sources,
            acc=acc,
            section_label=f"{section_label}[{idx}]",
            expected_paper_id=expected_paper_id,
        )
        if not valid_cites:
            acc.warnings.append(
                f"{section_label}[{idx}]: excluded ungrounded statement because it lacked valid trusted citations."
            )
            continue
        kept.append(GroundedStatement(statement=stmt.statement, citations=valid_cites))
    return kept


class ResearchOutputValidator:
    """Deterministically validates citations/gaps and hydrates canonical SQLite metadata."""

    def validate_and_hydrate(
        self,
        draft: LLMSynthesisDraft,
        bundle: RetrievedEvidenceBundle,
        context: PreparedSynthesisContext,
        *,
        reject_on_invalid_citations: bool = False,
    ) -> ValidatedSynthesisOutcome:
        """Validate draft provenance against context & DB metadata without fabricating facts."""
        if not isinstance(draft, LLMSynthesisDraft):
            raise ResearchSynthesisError(
                f"Expected LLMSynthesisDraft, got {type(draft).__name__}.",
                status_code=422,
            )

        allowed_sources = context.included_source_map
        selected_set = set(bundle.selected_paper_ids)
        acc = _AuditAccumulator.create()

        # 1. Individual Paper Analysis (hydrated strictly from bundle.paper_metadata)
        paper_items: list[PaperSynthesisItem] = []
        seen_analyzed_papers: set[int] = set()

        for draft_paper in draft.paper_analyses:
            pid = draft_paper.paper_id
            if pid not in selected_set or pid not in bundle.paper_metadata:
                acc.warnings.append(
                    f"paper_analyses: ignored unexpected or unselected paper_id={pid}."
                )
                continue
            if pid in seen_analyzed_papers:
                acc.warnings.append(
                    f"paper_analyses: ignored duplicate entry for paper_id={pid}."
                )
                continue
            seen_analyzed_papers.add(pid)

            meta = bundle.paper_metadata[pid]
            trusted_coverage = bundle.paper_coverage.get(pid, "insufficient")
            if draft_paper.evidence_coverage != trusted_coverage:
                acc.warnings.append(
                    f"paper_analyses(paper_id={pid}): corrected evidence_coverage from "
                    f"'{draft_paper.evidence_coverage}' to trusted '{trusted_coverage}'."
                )

            findings = _filter_grounded_statements(
                draft_paper.key_findings,
                allowed_sources=allowed_sources,
                acc=acc,
                section_label=f"paper_analyses(paper_id={pid}).key_findings",
                expected_paper_id=pid,
            )
            author_limits = _filter_grounded_statements(
                draft_paper.author_reported_limitations,
                allowed_sources=allowed_sources,
                acc=acc,
                section_label=f"paper_analyses(paper_id={pid}).author_reported_limitations",
                expected_paper_id=pid,
            )

            paper_source_ids: list[str] = []
            for stmt in (*findings, *author_limits):
                for cite in stmt.citations:
                    if cite.source_id not in paper_source_ids:
                        paper_source_ids.append(cite.source_id)
                    if trusted_coverage == "abstract_only" and not cite.is_abstract_only:
                        acc.warnings.append(
                            f"paper_analyses(paper_id={pid}): abstract-only paper cited non-abstract source '{cite.source_id}'."
                        )

            paper_items.append(
                PaperSynthesisItem(
                    paper_id=pid,
                    title=meta.title,
                    authors=list(meta.authors),
                    doi=meta.doi,
                    publication_year=meta.publication_year,
                    venue=meta.venue,
                    url=meta.url,
                    evidence_coverage=trusted_coverage,
                    is_abstract_only=(trusted_coverage == "abstract_only"),
                    evidence_source_ids=paper_source_ids,
                    objective_or_focus=draft_paper.objective_or_focus,
                    methodology_summary=draft_paper.methodology_summary,
                    datasets_and_domain=draft_paper.datasets_and_domain,
                    key_findings=findings,
                    author_reported_limitations=author_limits,
                )
            )

        missing_selected = [pid for pid in bundle.selected_paper_ids if pid not in seen_analyzed_papers]
        if missing_selected:
            acc.warnings.append(
                f"Selected paper(s) omitted from LLM paper_analyses: {missing_selected}."
            )

        # 2. Methodology Comparison (table rows hydrated from trusted metadata)
        meth_rows: list[MethodologyComparisonRow] = []
        for idx, row in enumerate(draft.methodology_comparison.comparison_rows, start=1):
            pid = row.paper_id
            if pid not in selected_set or pid not in bundle.paper_metadata:
                acc.warnings.append(
                    f"methodology_comparison.comparison_rows[{idx}]: ignored unselected paper_id={pid}."
                )
                continue
            valid_cites = _validate_citation_list(
                row.citations,
                allowed_sources=allowed_sources,
                acc=acc,
                section_label=f"methodology_comparison.comparison_rows[{idx}]",
                expected_paper_id=pid,
            )
            if not valid_cites:
                acc.warnings.append(
                    f"methodology_comparison.comparison_rows[{idx}]: excluded row for paper_id={pid} due to invalid citations."
                )
                continue
            meta = bundle.paper_metadata[pid]
            cov = bundle.paper_coverage.get(pid, "insufficient")
            meth_rows.append(
                MethodologyComparisonRow(
                    paper_id=pid,
                    paper_title=meta.title,
                    paper_authors=list(meta.authors),
                    publication_year=meta.publication_year,
                    venue=meta.venue,
                    evidence_coverage=cov,
                    is_abstract_only=(cov == "abstract_only"),
                    approach_or_method=row.approach_or_method,
                    datasets_or_domain=row.datasets_or_domain,
                    evaluation_metrics=row.evaluation_metrics,
                    key_strengths=row.key_strengths,
                    methodological_limitations=row.methodological_limitations,
                    citations=valid_cites,
                )
            )

        meth_diffs = _filter_grounded_statements(
            draft.methodology_comparison.key_differences,
            allowed_sources=allowed_sources,
            acc=acc,
            section_label="methodology_comparison.key_differences",
        )
        meth_section = MethodologyComparisonSection(
            overview=draft.methodology_comparison.overview,
            comparison_rows=meth_rows,
            key_differences=meth_diffs,
        )

        # 3. Findings & Results Comparison
        finding_rows: list[FindingsComparisonRow] = []
        for r_idx, f_row in enumerate(draft.findings_comparison.comparison_rows, start=1):
            valid_row_cites = _validate_citation_list(
                f_row.citations,
                allowed_sources=allowed_sources,
                acc=acc,
                section_label=f"findings_comparison.comparison_rows[{r_idx}]",
            )
            hydrated_cells: list[FindingsPaperCell] = []
            for c_idx, cell in enumerate(f_row.paper_results, start=1):
                pid = cell.paper_id
                if pid not in selected_set or pid not in bundle.paper_metadata:
                    acc.warnings.append(
                        f"findings_comparison.comparison_rows[{r_idx}].paper_results[{c_idx}]: ignored unselected paper_id={pid}."
                    )
                    continue
                valid_cell_cites = _validate_citation_list(
                    cell.citations,
                    allowed_sources=allowed_sources,
                    acc=acc,
                    section_label=f"findings_comparison.comparison_rows[{r_idx}].paper_results[{c_idx}]",
                    expected_paper_id=pid,
                )
                if not valid_cell_cites:
                    acc.warnings.append(
                        f"findings_comparison.comparison_rows[{r_idx}].paper_results[{c_idx}]: excluded ungrounded cell for paper_id={pid}."
                    )
                    continue
                meta = bundle.paper_metadata[pid]
                cov = bundle.paper_coverage.get(pid, "insufficient")
                hydrated_cells.append(
                    FindingsPaperCell(
                        paper_id=pid,
                        paper_title=meta.title,
                        publication_year=meta.publication_year,
                        evidence_coverage=cov,
                        is_abstract_only=(cov == "abstract_only"),
                        reported_outcome=cell.reported_outcome,
                        reported_metrics=cell.reported_metrics,
                        citations=valid_cell_cites,
                    )
                )

            if not valid_row_cites:
                acc.warnings.append(
                    f"findings_comparison.comparison_rows[{r_idx}]: excluded row '{f_row.theme}' due to invalid citations."
                )
                continue
            finding_rows.append(
                FindingsComparisonRow(
                    theme=f_row.theme,
                    agreement_level=f_row.agreement_level,
                    synthesis_summary=f_row.synthesis_summary,
                    paper_results=hydrated_cells,
                    citations=valid_row_cites,
                )
            )

        agreements = _filter_grounded_statements(
            draft.findings_comparison.key_agreements,
            allowed_sources=allowed_sources,
            acc=acc,
            section_label="findings_comparison.key_agreements",
        )
        disagreements = _filter_grounded_statements(
            draft.findings_comparison.key_disagreements,
            allowed_sources=allowed_sources,
            acc=acc,
            section_label="findings_comparison.key_disagreements",
        )
        findings_section = FindingsComparisonSection(
            overview=draft.findings_comparison.overview,
            comparison_rows=finding_rows,
            key_agreements=agreements,
            key_disagreements=disagreements,
        )

        # 4. Limitations (strictly separating author-reported from AI interpretations)
        top_author_limits = _filter_grounded_statements(
            draft.limitations.author_reported_limitations,
            allowed_sources=allowed_sources,
            acc=acc,
            section_label="limitations.author_reported_limitations",
        )
        ai_notes: list[AIInterpretedLimitation] = []
        for idx, note in enumerate(draft.limitations.ai_interpretations, start=1):
            valid_basis = _validate_citation_list(
                note.basis_citations,
                allowed_sources=allowed_sources,
                acc=acc,
                section_label=f"limitations.ai_interpretations[{idx}]",
            )
            valid_pids = [pid for pid in note.related_paper_ids if pid in selected_set]
            ai_notes.append(
                AIInterpretedLimitation(
                    statement=note.statement,
                    related_paper_ids=valid_pids,
                    basis_citations=valid_basis,
                    is_ai_interpretation=True,
                )
            )
        limitations_section = LimitationAnalysisSection(
            author_reported_limitations=top_author_limits,
            ai_interpretations=ai_notes,
            corpus_and_evidence_limitations=list(draft.limitations.corpus_and_evidence_limitations),
        )

        # 5. Potential Research Gaps (enforce is_verified_finding=False & valid supporting citations)
        validated_gaps: list[ResearchGapItem] = []
        for idx, gap in enumerate(draft.potential_research_gaps, start=1):
            if gap.is_verified_finding is not False:
                raise ResearchSynthesisError(
                    f"Research gap '{gap.gap_id}' attempted to set is_verified_finding=True.",
                    status_code=422,
                )
            valid_gap_cites = _validate_citation_list(
                gap.supporting_citations,
                allowed_sources=allowed_sources,
                acc=acc,
                section_label=f"potential_research_gaps[{idx}]",
            )
            if not valid_gap_cites:
                acc.warnings.append(
                    f"potential_research_gaps[{idx}] ('{gap.gap_id}'): excluded candidate gap lacking valid citations."
                )
                continue
            valid_rel_pids = [pid for pid in gap.related_paper_ids if pid in selected_set]
            validated_gaps.append(
                ResearchGapItem(
                    gap_id=gap.gap_id,
                    title=gap.title,
                    description=gap.description,
                    rationale=gap.rationale,
                    related_paper_ids=valid_rel_pids,
                    supporting_citations=valid_gap_cites,
                    is_verified_finding=False,
                    verification_note=gap.verification_note,
                )
            )

        # 6. Literature Review
        thematic_blocks: list[ThematicReviewBlock] = []
        for idx, block in enumerate(draft.literature_review.thematic_sections, start=1):
            valid_block_cites = _validate_citation_list(
                block.citations,
                allowed_sources=allowed_sources,
                acc=acc,
                section_label=f"literature_review.thematic_sections[{idx}]",
            )
            if not valid_block_cites:
                acc.warnings.append(
                    f"literature_review.thematic_sections[{idx}] ('{block.heading}'): excluded block lacking valid citations."
                )
                continue
            thematic_blocks.append(
                ThematicReviewBlock(
                    heading=block.heading,
                    narrative=block.narrative,
                    citations=valid_block_cites,
                )
            )

        lit_review_section = LiteratureReviewSection(
            introduction_and_scope=draft.literature_review.introduction_and_scope,
            thematic_sections=thematic_blocks,
            cross_paper_synthesis=draft.literature_review.cross_paper_synthesis,
            conclusion=draft.literature_review.conclusion,
        )

        # Fail fast if strict mode requested (used before bounded schema/citation repair).
        has_invalid_cites = bool(acc.unknown_source_ids or acc.mismatched_source_ids)
        if reject_on_invalid_citations and has_invalid_cites:
            raise ResearchSynthesisError(
                "Invalid synthesis citations detected: "
                f"unknown={acc.unknown_source_ids}, mismatched={acc.mismatched_source_ids}.",
                status_code=422,
            )

        all_valid = not has_invalid_cites
        citation_audit = SynthesisCitationAudit(
            cited_source_ids=acc.cited_source_ids,
            unknown_source_ids=acc.unknown_source_ids,
            paper_mismatched_source_ids=acc.mismatched_source_ids,
            abstract_only_source_ids=acc.abstract_only_source_ids,
            abstract_only_paper_ids=acc.abstract_only_paper_ids,
            all_citations_valid=all_valid,
            citations_grounded=bool(acc.cited_source_ids) and all_valid,
            verified_claims=False,
        )

        synthesis_output = ResearchSynthesisOutput(
            research_goal=bundle.research_goal,
            executive_summary=draft.executive_summary,
            paper_analyses=paper_items,
            methodology_comparison=meth_section,
            findings_comparison=findings_section,
            limitations=limitations_section,
            potential_research_gaps=validated_gaps,
            literature_review=lit_review_section,
        )

        return ValidatedSynthesisOutcome(
            synthesis=synthesis_output,
            referenced_sources=context.to_source_references(bundle),
            citation_audit=citation_audit,
            warnings=acc.warnings,
        )
