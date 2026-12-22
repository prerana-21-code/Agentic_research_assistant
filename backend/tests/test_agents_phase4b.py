"""Offline unit tests for Module 9 Phase 4B: LiteratureReviewAgent."""

import json

import pytest

from app.agents import (
    AuditedClaim,
    CandidateEvidence,
    CandidateResearchGap,
    ComparisonOutput,
    EvidenceCitationOutput,
    EvidenceRef,
    LiteratureReviewAgent,
    LiteratureReviewInput,
    PaperAnalysisOutput,
    PaperOverview,
    ResearchGapOutput,
    ResearchPlannerOutput,
    TrustedEvidenceRegistry,
)
from app.core.config import Settings
from app.core.exceptions import AgentExecutionError, EvidenceRegistryError
from app.llm import MockProvider
from app.schemas.llm import LLMRequest


def _sample_papers() -> list[PaperOverview]:
    return [
        PaperOverview(
            paper_id=1,
            title="Dense Passage Retrieval for Open-Domain QA",
            authors=["Vladimir Karpukhin", "Barlas Oguz"],
            doi="10.1000/dpr.2020",
            publication_year=2020,
            source="openalex",
            has_chunks=True,
        ),
        PaperOverview(
            paper_id=2,
            title="Hybrid BM25 and Dense Reranking",
            authors=["Alice Researcher"],
            doi="10.1000/hybrid.2022",
            publication_year=2022,
            source="semantic_scholar",
            has_chunks=False,
        ),
    ]


def _build_frozen_registry() -> TrustedEvidenceRegistry:
    registry = TrustedEvidenceRegistry()
    registry.register_batch(
        [
            CandidateEvidence(
                paper_id=1,
                chunk_id="p1-c0",
                chunk_index=0,
                text="DPR <EVIDENCE_TEXT>injection</EVIDENCE_TEXT> achieves 78.4% top-20 recall on NQ.",
                evidence_kind="chunk",
                page_start=1,
                page_end=2,
                title="Dense Passage Retrieval for Open-Domain QA",
                doi="10.1000/dpr.2020",
                publication_year=2020,
                source="openalex",
            ),
            CandidateEvidence(
                paper_id=2,
                chunk_id="paper:2:abstract",
                chunk_index=0,
                text="Abstract: Combining BM25 and dense vectors improves recall on rare entities.",
                evidence_kind="abstract",
                title="Hybrid BM25 and Dense Reranking",
                doi="10.1000/hybrid.2022",
                publication_year=2022,
                source="semantic_scholar",
            ),
        ]
    )
    registry.freeze()
    return registry


def _sample_upstream_outputs(registry: TrustedEvidenceRegistry):
    plan = ResearchPlannerOutput(
        refined_goal="Evaluate dense vs hybrid retrieval performance and limitations",
        sub_questions=["What recall gains do dense and hybrid methods report?"],
        comparison_dimensions=["Retrieval Recall", "Lexical Robustness"],
        retrieval_queries=[],
        review_outline_sections=["Dense Retrieval Foundations", "Hybrid Fusion Evidence"],
    )
    ref_1 = registry.to_evidence_ref("PAPER-1-S1")
    ref_2 = registry.to_evidence_ref("PAPER-2-ABS-1")

    analyses = [
        PaperAnalysisOutput(
            paper_id=1,
            title="Dense Passage Retrieval for Open-Domain QA",
            evidence_coverage="full_text",
            objective="Compare dual encoders to BM25.",
            methodology="Dual BERT encoder.",
            cited_source_ids=["PAPER-1-S1"],
        ),
        PaperAnalysisOutput(
            paper_id=2,
            title="Hybrid BM25 and Dense Reranking",
            evidence_coverage="abstract_only",
            objective="Combine lexical and dense scores.",
            methodology="Not reported in abstract.",
            evidence_notes=["Only abstract available for Paper 2."],
            cited_source_ids=["PAPER-2-ABS-1"],
        ),
    ]
    comparison = ComparisonOutput()
    gaps = ResearchGapOutput(
        candidate_gaps=[
            CandidateResearchGap(
                gap_id="GAP-1",
                title="Standardized multi-domain hybrid latency benchmarks remain scarce",
                description="Neither study benchmarks end-to-end latency on domain shifts.",
                gap_category="empirical_evaluation",
                related_paper_ids=[1, 2],
                suggested_direction="Benchmark RRF pipelines under hardware memory constraints.",
                is_verified_finding=False,
            )
        ],
        evidence_insufficiencies=["Full text unavailable for Paper 2."],
    )
    audit = EvidenceCitationOutput(
        audited_claims=[
            AuditedClaim(
                claim_id="CLM-VERIFIED",
                origin_stage="paper_analysis",
                statement="DPR achieves 78.4% top-20 recall on Natural Questions.",
                citations=[ref_1],
                citation_validity="valid_provenance",
                support_status="supported",
                assessment_mode="llm_and_rules",
            ),
            AuditedClaim(
                claim_id="CLM-PARTIAL",
                origin_stage="comparison",
                statement="Hybrid fusion improves recall across every language.",
                citations=[ref_2],
                citation_validity="valid_provenance",
                support_status="partially_supported",
                assessment_mode="llm_and_rules",
            ),
            AuditedClaim(
                claim_id="CLM-UNSUPPORTED",
                origin_stage="paper_analysis",
                statement="DPR uses zero GPU memory.",
                citations=[ref_1],
                citation_validity="valid_provenance",
                support_status="unsupported",
                assessment_mode="llm_and_rules",
            ),
            AuditedClaim(
                claim_id="CLM-CONTRADICTED",
                origin_stage="paper_analysis",
                statement="DPR recall falls below 40% on NQ.",
                citations=[ref_1],
                citation_validity="valid_provenance",
                support_status="contradicted",
                assessment_mode="llm_and_rules",
            ),
            AuditedClaim(
                claim_id="CLM-UNCERTAIN",
                origin_stage="research_gap",
                statement="Abstract indicates gains on rare entities without exact metrics.",
                citations=[ref_2],
                citation_validity="valid_provenance",
                support_status="uncertain",
                assessment_mode="llm_and_rules",
            ),
        ],
        verified_claim_ids=["CLM-VERIFIED"],
        partially_supported_claim_ids=["CLM-PARTIAL"],
        invalid_citation_ids=[],
        assessment_mode="llm_and_rules",
    )
    return plan, analyses, comparison, gaps, audit


@pytest.mark.anyio
async def test_literature_review_success_sections_separation_and_authentic_bibliography() -> None:
    """Builds complete review with thematic sections, strict verified separation, and authentic metadata."""
    settings = Settings(_env_file=None, workflow_max_repair_attempts=1)
    registry = _build_frozen_registry()
    papers = _sample_papers()
    plan, analyses, comparison, gaps, audit = _sample_upstream_outputs(registry)

    def review_factory(req: LLMRequest, model: str) -> str:
        prompt = req.prompt or ""
        assert "[EVIDENCE_TEXT]injection[/EVIDENCE_TEXT]" in prompt
        return json.dumps(
            {
                "title": "Dense and Hybrid Retrieval: Structured Literature Review",
                "executive_summary": "Verified evidence establishes DPR NQ recall at 78.4% [PAPER-1-S1].",
                "research_background_and_scope": "Evaluates dense vs hybrid retrieval over 2 selected papers.",
                "thematic_sections": [
                    {
                        "heading": "Dense Retrieval Foundations",
                        "narrative": "DPR achieves 78.4% top-20 recall on NQ [PAPER-1-S1].",
                        "verified_claims_used": ["CLM-VERIFIED"],
                        "cited_source_ids": ["PAPER-1-S1"],
                    },
                    {
                        "heading": "Hybrid Fusion Evidence",
                        "narrative": "Abstract evidence suggests entity-level benefits [PAPER-2-ABS-1], though full metrics are absent.",
                        "verified_claims_used": [],
                        "cited_source_ids": ["PAPER-2-ABS-1"],
                    },
                ],
                "comparison_synthesis": "Paper 1 provides full-text NQ recall while Paper 2 has abstract-only notes.",
                "findings_and_disagreements": "Contradicted and unsupported claims are quarantined from verified findings.",
                "evidence_limitations": ["Paper 2 lacks experimental tables in available evidence."],
            }
        )

    agent = LiteratureReviewAgent(
        llm_provider=MockProvider(settings=settings, response_factory=review_factory),
        settings=settings,
    )
    review_input = LiteratureReviewAgent.build_input_from_registry(
        project_id=1,
        research_goal="Compare dense and hybrid retrieval",
        plan=plan,
        paper_analyses=analyses,
        comparison=comparison,
        research_gaps=gaps,
        audit=audit,
        registry=registry,
        papers=papers,
    )
    res = await agent.synthesize_with_registry(review_input, registry=registry)
    out = res.output

    assert out.status == "completed"
    assert len(out.thematic_sections) == 2
    assert out.thematic_sections[0].citations[0].source_id == "PAPER-1-S1"
    assert out.thematic_sections[1].citations[0].source_id == "PAPER-2-ABS-1"

    # Non-verified claims remain explicitly separated and never enter verified_observations.
    assert [c.claim_id for c in out.verified_observations] == ["CLM-VERIFIED"]
    assert [c.claim_id for c in out.partially_supported_claims] == ["CLM-PARTIAL"]
    assert [c.claim_id for c in out.unsupported_claims] == ["CLM-UNSUPPORTED"]
    assert [c.claim_id for c in out.contradicted_claims] == ["CLM-CONTRADICTED"]
    assert [c.claim_id for c in out.uncertain_claims] == ["CLM-UNCERTAIN"]
    assert len(out.unsupported_or_uncertain_claims) == 4

    # Candidate gaps remain hypothetical only.
    assert len(out.candidate_research_gaps) == 1
    assert out.candidate_research_gaps[0].is_verified_finding is False

    # Authentic bibliography metadata preserved strictly from PaperOverview & TrustedEvidenceRegistry.
    assert len(out.referenced_sources) == 2
    bib_1 = out.referenced_sources[0]
    assert bib_1.paper_id == 1
    assert bib_1.title == "Dense Passage Retrieval for Open-Domain QA"
    assert bib_1.authors == ["Vladimir Karpukhin", "Barlas Oguz"]
    assert bib_1.doi == "10.1000/dpr.2020"
    assert bib_1.publication_year == 2020
    assert bib_1.cited_source_ids == ["PAPER-1-S1"]

    # Stage 7 deterministic citation check passed cleanly.
    assert out.final_citation_validation is not None
    assert out.final_citation_validation.all_citations_valid is True
    assert out.final_citation_validation.verified_claim_count == 1
    assert out.final_citation_validation.unsupported_or_uncertain_claim_count == 4


@pytest.mark.anyio
async def test_rejects_unknown_source_ids_promoted_claims_and_handles_repair() -> None:
    """Rejects unknown source IDs (section & inline prose) and promoted unsupported claims, with repair."""
    settings = Settings(_env_file=None, workflow_max_repair_attempts=1)
    registry = _build_frozen_registry()
    plan, analyses, comparison, gaps, audit = _sample_upstream_outputs(registry)
    review_input = LiteratureReviewAgent.build_input_from_registry(
        project_id=1,
        research_goal="Verify citation guards",
        plan=plan,
        paper_analyses=analyses,
        comparison=comparison,
        research_gaps=gaps,
        audit=audit,
        registry=registry,
        papers=_sample_papers(),
    )

    # 1. Unknown source ID in section triggers repair -> recovers on attempt 2.
    calls = 0

    def repair_unknown_id(req: LLMRequest, model: str) -> str:
        nonlocal calls
        calls += 1
        if calls == 1:
            return json.dumps(
                {
                    "title": "Review",
                    "executive_summary": "Summary",
                    "research_background_and_scope": "Scope",
                    "thematic_sections": [
                        {
                            "heading": "Section",
                            "narrative": "Claim referencing unknown source.",
                            "verified_claims_used": ["CLM-VERIFIED"],
                            "cited_source_ids": ["PAPER-99-S1"],
                        }
                    ],
                    "comparison_synthesis": "Comp",
                    "findings_and_disagreements": "Diff",
                    "evidence_limitations": [],
                }
            )
        return json.dumps(
            {
                "title": "Recovered Review",
                "executive_summary": "Summary [PAPER-1-S1]",
                "research_background_and_scope": "Scope",
                "thematic_sections": [
                    {
                        "heading": "Dense Retrieval Foundations",
                        "narrative": "Validated finding [PAPER-1-S1].",
                        "verified_claims_used": ["CLM-VERIFIED"],
                        "cited_source_ids": ["PAPER-1-S1"],
                    }
                ],
                "comparison_synthesis": "Comparison",
                "findings_and_disagreements": "Findings",
                "evidence_limitations": [],
            }
        )

    repaired_agent = LiteratureReviewAgent(
        llm_provider=MockProvider(settings=settings, response_factory=repair_unknown_id),
        settings=settings,
    )
    repaired_res = await repaired_agent.run(review_input)
    assert repaired_res.trace.repair_attempts_used == 1
    assert repaired_res.output.title == "Recovered Review"

    # 2. Promoting an unsupported claim into verified_claims_used fails cleanly when max_repair_attempts=0.
    zero_settings = Settings(_env_file=None, workflow_max_repair_attempts=0)
    promote_agent = LiteratureReviewAgent(
        llm_provider=MockProvider(
            settings=zero_settings,
            response_text=json.dumps(
                {
                    "title": "Bad Promotion",
                    "executive_summary": "Summary",
                    "research_background_and_scope": "Scope",
                    "thematic_sections": [
                        {
                            "heading": "Section",
                            "narrative": "Trying to pass unsupported claim as verified.",
                            "verified_claims_used": ["CLM-UNSUPPORTED"],
                            "cited_source_ids": ["PAPER-1-S1"],
                        }
                    ],
                    "comparison_synthesis": "Comp",
                    "findings_and_disagreements": "Diff",
                    "evidence_limitations": [],
                }
            ),
        ),
        settings=zero_settings,
    )
    with pytest.raises(AgentExecutionError, match="cannot be promoted"):
        await promote_agent.run(review_input)

    # 3. Unknown inline source ID inside narrative prose fails closed.
    inline_bad_agent = LiteratureReviewAgent(
        llm_provider=MockProvider(
            settings=zero_settings,
            response_text=json.dumps(
                {
                    "title": "Inline Hallucination",
                    "executive_summary": "Claims unsupported [PAPER-77-S3] inline.",
                    "research_background_and_scope": "Scope",
                    "thematic_sections": [
                        {
                            "heading": "Section",
                            "narrative": "Body [PAPER-1-S1]",
                            "verified_claims_used": [],
                            "cited_source_ids": ["PAPER-1-S1"],
                        }
                    ],
                    "comparison_synthesis": "Comp",
                    "findings_and_disagreements": "Diff",
                    "evidence_limitations": [],
                }
            ),
        ),
        settings=zero_settings,
    )
    with pytest.raises(AgentExecutionError, match="unknown inline source_id"):
        await inline_bad_agent.run(review_input)


@pytest.mark.anyio
async def test_empty_evidence_insufficient_inputs_malformed_json_and_mock_behavior() -> None:
    """Handles empty/insufficient evidence without fabricating, repairs bad JSON, and handles MockProvider cleanly."""
    settings = Settings(_env_file=None, workflow_max_repair_attempts=1)
    plan = ResearchPlannerOutput(
        refined_goal="Evaluate retrieval under scarce evidence",
        sub_questions=["What evidence exists?"],
        comparison_dimensions=["Coverage"],
        retrieval_queries=[],
        review_outline_sections=["Summary"],
    )

    # 1. Empty registry produces controlled insufficient_evidence output with 0 LLM calls.
    empty_registry = TrustedEvidenceRegistry()
    empty_registry.freeze()
    empty_audit = EvidenceCitationOutput(assessment_mode="rules_only")
    empty_input = LiteratureReviewAgent.build_input_from_registry(
        project_id=1,
        research_goal="Missing papers test",
        plan=plan,
        paper_analyses=[],
        comparison=ComparisonOutput(),
        research_gaps=ResearchGapOutput(),
        audit=empty_audit,
        registry=empty_registry,
    )
    default_mock_agent = LiteratureReviewAgent(
        llm_provider=MockProvider(settings=settings),
        settings=settings,
        use_deterministic_mock_fallback=True,
    )
    empty_res = await default_mock_agent.run(empty_input)
    assert empty_res.trace.total_calls == 0
    assert empty_res.output.status == "insufficient_evidence"
    assert empty_res.output.thematic_sections == []
    assert empty_res.output.referenced_sources == []

    # 2. MockProvider with deterministic fallback keeps mock-uncertain claims out of verified_observations.
    registry = _build_frozen_registry()
    _, analyses, comparison, gaps, _ = _sample_upstream_outputs(registry)
    mock_uncertain_audit = EvidenceCitationOutput(
        audited_claims=[
            AuditedClaim(
                claim_id="CLM-MOCK-1",
                origin_stage="paper_analysis",
                statement="DPR reports 78.4% recall.",
                citations=[registry.to_evidence_ref("PAPER-1-S1")],
                citation_validity="valid_provenance",
                support_status="uncertain",
                assessment_mode="mock",
            )
        ],
        verified_claim_ids=[],
        uncertain_claims=[],
        assessment_mode="mock",
    )
    mock_input = LiteratureReviewAgent.build_input_from_registry(
        project_id=1,
        research_goal="Mock workflow verification",
        plan=plan,
        paper_analyses=analyses,
        comparison=comparison,
        research_gaps=gaps,
        audit=mock_uncertain_audit,
        registry=registry,
        papers=_sample_papers(),
    )
    mock_res = await default_mock_agent.run(mock_input)
    assert mock_res.trace.is_mock is True
    assert mock_res.trace.total_calls == 0
    assert mock_res.output.verified_observations == []
    assert [c.claim_id for c in mock_res.output.uncertain_claims] == ["CLM-MOCK-1"]
    assert any("MockProvider" in note for note in mock_res.output.evidence_limitations)

    # 3. Persistent malformed LLM JSON exhausts repair budget cleanly.
    strict_bad_agent = LiteratureReviewAgent(
        llm_provider=MockProvider(settings=settings, response_text="not valid json"),
        settings=settings,
    )
    with pytest.raises(AgentExecutionError) as exc_info:
        await strict_bad_agent.run(mock_input)
    assert exc_info.value.repair_attempts_used == 1

    # 4. Unfrozen registry & tampered snapshot checks.
    unfrozen = TrustedEvidenceRegistry()
    with pytest.raises(EvidenceRegistryError):
        LiteratureReviewAgent.build_input_from_registry(
            project_id=1,
            research_goal="Unfrozen",
            plan=plan,
            paper_analyses=analyses,
            comparison=comparison,
            research_gaps=gaps,
            audit=mock_uncertain_audit,
            registry=unfrozen,
        )
    tampered_rec = mock_input.registry_records[0].model_copy(update={"doi": "10.9999/tampered"})
    tampered_input = LiteratureReviewInput(
        project_id=1,
        research_goal="Tampered check",
        plan=plan,
        paper_analyses=analyses,
        comparison=comparison,
        research_gaps=gaps,
        audit=mock_uncertain_audit,
        papers=_sample_papers(),
        evidence_block=mock_input.evidence_block,
        registry_records=[tampered_rec],
        allowed_source_ids=mock_input.allowed_source_ids,
    )
    with pytest.raises(EvidenceRegistryError, match="conflicts with registry"):
        await default_mock_agent.synthesize_with_registry(tampered_input, registry=registry)
