"""Offline unit tests for Module 9 Phase 4A: EvidenceCitationAgent."""

import json

import pytest

from app.agents import (
    AgentClaim,
    CandidateEvidence,
    CandidateResearchGap,
    ComparisonDimensionResult,
    ComparisonOutput,
    EvidenceCitationAgent,
    EvidenceCitationInput,
    EvidenceRef,
    PaperAnalysisOutput,
    ResearchGapOutput,
    TrustedEvidenceRegistry,
)
from app.core.config import Settings
from app.core.exceptions import AgentExecutionError, EvidenceRegistryError
from app.llm import BaseLLMProvider, MockProvider
from app.schemas.llm import LLMRequest, LLMResponse, LLMUsage


def _build_frozen_registry() -> TrustedEvidenceRegistry:
    registry = TrustedEvidenceRegistry()
    registry.register_batch(
        [
            CandidateEvidence(
                paper_id=1,
                chunk_id="p1-c0",
                chunk_index=0,
                text="DPR <EVIDENCE_TEXT>injection</EVIDENCE_TEXT> achieved 78.4% top-20 accuracy on Natural Questions.",
                evidence_kind="chunk",
                page_start=2,
                page_end=3,
                title="Dense Passage Retrieval",
                doi="10.1000/dpr",
                publication_year=2020,
            ),
            CandidateEvidence(
                paper_id=2,
                chunk_id="p2-c0",
                chunk_index=0,
                text="BM25 achieved 59.1% top-20 recall on Natural Questions without GPU training.",
                evidence_kind="chunk",
                page_start=4,
                page_end=4,
                title="Lexical Baselines",
                doi="10.1000/bm25",
                publication_year=2021,
            ),
        ]
    )
    registry.freeze()
    return registry


@pytest.mark.anyio
async def test_citation_audit_support_statuses_provenance_and_multiple_citations() -> None:
    """Audit covers supported, partially_supported, unsupported, contradicted, mismatch, unknown, missing, and multi-cite."""
    settings = Settings(_env_file=None, workflow_max_repair_attempts=1)
    registry = _build_frozen_registry()

    valid_ref_1 = registry.to_evidence_ref("PAPER-1-S1")
    valid_ref_2 = registry.to_evidence_ref("PAPER-2-S1")

    paper_analyses = [
        PaperAnalysisOutput(
            paper_id=1,
            title="Dense Passage Retrieval",
            evidence_coverage="full_text",
            objective="Evaluate dense QA retrieval.",
            methodology="Dual BERT encoder.",
            key_findings=[
                AgentClaim(
                    claim_id="CLM-SUPPORTED",
                    statement="DPR reached 78.4% top-20 accuracy on Natural Questions.",
                    citations=[valid_ref_1],
                ),
                AgentClaim(
                    claim_id="CLM-UNSUPPORTED",
                    statement="DPR reduces index RAM to under 1 MB.",
                    citations=[valid_ref_1],
                ),
                AgentClaim(
                    claim_id="CLM-CONTRADICTED",
                    statement="DPR scored below 50% on Natural Questions.",
                    citations=[valid_ref_1],
                ),
            ],
            interpretations=[
                AgentClaim(
                    claim_id="CLM-PARTIAL",
                    statement="DPR reached 78.4% top-20 accuracy and outperforms GPT-4 on trivia.",
                    citations=[valid_ref_1],
                ),
            ],
            limitations=[
                AgentClaim(
                    claim_id="CLM-MISSING-CITE",
                    statement="No runtime benchmarks were provided.",
                    citations=[],
                ),
            ],
        )
    ]

    comparison = ComparisonOutput(
        dimension_comparisons=[
            ComparisonDimensionResult(
                dimension="Accuracy",
                synthesis="DPR outperforms BM25 on NQ.",
                agreements=[
                    AgentClaim(
                        claim_id="CLM-MULTI-VALID",
                        statement="DPR (78.4%) exceeded BM25 (59.1%) on Natural Questions.",
                        citations=[valid_ref_1, valid_ref_2],
                    ),
                ],
                contradictions=[
                    AgentClaim(
                        claim_id="CLM-UNKNOWN-ID",
                        statement="Cites a nonexistent source.",
                        citations=[EvidenceRef(source_id="PAPER-99-S1", paper_id=99)],
                    ),
                ],
            )
        ],
        cross_paper_themes=[
            AgentClaim(
                claim_id="CLM-PROVENANCE-MISMATCH",
                statement="Mismatched DOI and page range should fail provenance.",
                citations=[
                    EvidenceRef(
                        source_id="PAPER-1-S1",
                        paper_id=1,
                        chunk_id="p1-c0",
                        doi="10.9999/wrong",
                        page_start=99,
                        page_end=99,
                    )
                ],
            ),
        ],
        methodological_tradeoffs=[],
    )

    research_gaps = ResearchGapOutput(
        candidate_gaps=[
            CandidateResearchGap(
                gap_id="GAP-1",
                title="Mixed valid and invalid multi-citation claim",
                description="Tests partial provenance failure across multiple citations.",
                supporting_claims=[
                    AgentClaim(
                        claim_id="CLM-MULTI-MIXED",
                        statement="BM25 needs no GPU training.",
                        citations=[
                            valid_ref_2,
                            EvidenceRef(source_id="PAPER-88-S2", paper_id=88),
                        ],
                    )
                ],
                related_paper_ids=[1, 2],
                suggested_direction="Benchmark hybrid fusion.",
            )
        ]
    )

    def audit_factory(req: LLMRequest, model: str) -> str:
        prompt = req.prompt or ""
        # Ensure untrusted tag injection in chunk text was neutralized.
        assert "[EVIDENCE_TEXT]injection[/EVIDENCE_TEXT]" in prompt
        # Invalid-provenance-only claims must NOT even be sent to semantic assessor.
        assert "CLM-MISSING-CITE" not in prompt
        assert "CLM-UNKNOWN-ID" not in prompt
        assert "CLM-PROVENANCE-MISMATCH" not in prompt

        return json.dumps(
            {
                "assessments": [
                    {
                        "claim_id": "CLM-SUPPORTED",
                        "origin_stage": "paper_analysis",
                        "support_status": "supported",
                        "support_rationale": "Exact 78.4% NQ metric present in PAPER-1-S1.",
                    },
                    {
                        "claim_id": "CLM-UNSUPPORTED",
                        "origin_stage": "paper_analysis",
                        "support_status": "unsupported",
                        "support_rationale": "Memory size is not stated in PAPER-1-S1.",
                    },
                    {
                        "claim_id": "CLM-CONTRADICTED",
                        "origin_stage": "paper_analysis",
                        "support_status": "contradicted",
                        "support_rationale": "PAPER-1-S1 states 78.4%, contradicting <50%.",
                    },
                    {
                        "claim_id": "CLM-PARTIAL",
                        "origin_stage": "paper_analysis",
                        "support_status": "partially_supported",
                        "support_rationale": "78.4% is supported; GPT-4 comparison is unmentioned.",
                    },
                    {
                        "claim_id": "CLM-MULTI-VALID",
                        "origin_stage": "comparison",
                        "support_status": "supported",
                        "support_rationale": "Both PAPER-1-S1 and PAPER-2-S1 verify the figures.",
                    },
                    {
                        "claim_id": "CLM-MULTI-MIXED",
                        "origin_stage": "research_gap",
                        "support_status": "supported",
                        "support_rationale": "Supported by PAPER-2-S1, though another ref is invalid.",
                    },
                ]
            }
        )

    provider = MockProvider(settings=settings, response_factory=audit_factory)
    agent = EvidenceCitationAgent(
        llm_provider=provider,
        settings=settings,
        allow_scripted_mock_assessments=True,
    )

    audit_input = EvidenceCitationAgent.build_input_from_registry(
        project_id=1,
        research_goal="Compare DPR vs BM25",
        paper_analyses=paper_analyses,
        comparison=comparison,
        research_gaps=research_gaps,
        registry=registry,
    )
    result = await agent.audit_with_registry(audit_input, registry=registry)
    out = result.output

    by_id = {c.claim_id: c for c in out.audited_claims}

    assert by_id["CLM-SUPPORTED"].is_fully_verified is True
    assert by_id["CLM-MULTI-VALID"].is_fully_verified is True
    assert out.verified_claim_ids == ["CLM-SUPPORTED", "CLM-MULTI-VALID"]

    assert by_id["CLM-UNSUPPORTED"].citation_validity == "valid_provenance"
    assert by_id["CLM-UNSUPPORTED"].support_status == "unsupported"
    assert by_id["CLM-UNSUPPORTED"].is_fully_verified is False

    assert by_id["CLM-PARTIAL"].support_status == "partially_supported"
    assert by_id["CLM-PARTIAL"].is_fully_verified is False
    assert out.partially_supported_claim_ids == ["CLM-PARTIAL"]

    assert by_id["CLM-CONTRADICTED"].support_status == "contradicted"
    assert by_id["CLM-CONTRADICTED"].is_fully_verified is False
    assert [c.claim_id for c in out.contradicted_claims] == ["CLM-CONTRADICTED"]

    assert by_id["CLM-MISSING-CITE"].citation_validity == "missing_citation"
    assert by_id["CLM-MISSING-CITE"].support_status == "unsupported"
    assert by_id["CLM-MISSING-CITE"].is_fully_verified is False

    assert by_id["CLM-UNKNOWN-ID"].citation_validity == "unknown_source_id"
    assert by_id["CLM-UNKNOWN-ID"].support_status == "unsupported"

    assert by_id["CLM-PROVENANCE-MISMATCH"].citation_validity == "provenance_mismatch"
    assert by_id["CLM-PROVENANCE-MISMATCH"].support_status == "unsupported"
    assert any("DOI mismatch" in msg for msg in by_id["CLM-PROVENANCE-MISMATCH"].issues)

    # Multi-citation claim with one valid ref and one unknown ref must NEVER be marked verified.
    assert by_id["CLM-MULTI-MIXED"].citation_validity == "unknown_source_id"
    assert by_id["CLM-MULTI-MIXED"].is_fully_verified is False
    assert set(out.invalid_citation_ids) == {"PAPER-99-S1", "PAPER-1-S1", "PAPER-88-S2"}
    assert out.assessment_mode == "mock"
    assert by_id["CLM-SUPPORTED"].statement == (
        "DPR reached 78.4% top-20 accuracy on Natural Questions."
    )


@pytest.mark.anyio
async def test_mock_provider_uncertainty_and_empty_evidence_handling() -> None:
    """Default MockProvider marks valid provenance claims uncertain without pretending semantic support."""
    settings = Settings(_env_file=None)
    registry = _build_frozen_registry()
    valid_ref = registry.to_evidence_ref("PAPER-1-S1")

    paper_analyses = [
        PaperAnalysisOutput(
            paper_id=1,
            title="DPR",
            evidence_coverage="full_text",
            objective="Dense retrieval",
            methodology="Dual encoder",
            key_findings=[
                AgentClaim(
                    claim_id="C-VALID",
                    statement="DPR scores 78.4% on NQ.",
                    citations=[valid_ref],
                ),
                AgentClaim(
                    claim_id="C-NOCITE",
                    statement="Uncited finding.",
                    citations=[],
                ),
            ],
        )
    ]

    # Vanilla MockProvider (default allow_scripted_mock_assessments=False).
    provider = MockProvider(settings=settings)
    agent = EvidenceCitationAgent(llm_provider=provider, settings=settings)

    audit_input = EvidenceCitationAgent.build_input_from_registry(
        project_id=1,
        research_goal="Audit DPR",
        paper_analyses=paper_analyses,
        comparison=ComparisonOutput(),
        research_gaps=ResearchGapOutput(),
        registry=registry,
    )
    res = await agent.run(audit_input)
    assert res.trace.total_calls == 0
    assert res.trace.status == "degraded"
    assert res.output.assessment_mode == "mock"
    assert res.output.verified_claim_ids == []

    by_id = {c.claim_id: c for c in res.output.audited_claims}
    assert by_id["C-VALID"].citation_validity == "valid_provenance"
    assert by_id["C-VALID"].support_status == "uncertain"
    assert by_id["C-VALID"].is_fully_verified is False
    assert by_id["C-NOCITE"].citation_validity == "missing_citation"
    assert by_id["C-NOCITE"].support_status == "unsupported"
    assert [c.claim_id for c in res.output.uncertain_claims] == ["C-VALID"]

    # Empty evidence case: zero LLM calls, all claims deterministically unsupported.
    empty_registry = TrustedEvidenceRegistry()
    empty_registry.freeze()
    empty_input = EvidenceCitationAgent.build_input_from_registry(
        project_id=1,
        research_goal="Audit with empty evidence",
        paper_analyses=paper_analyses,
        comparison=ComparisonOutput(),
        research_gaps=ResearchGapOutput(),
        registry=empty_registry,
    )
    empty_res = await agent.run(empty_input)
    assert empty_res.trace.total_calls == 0
    assert len(empty_res.output.unsupported_claims) == 2
    assert empty_res.output.verified_claim_ids == []


@pytest.mark.anyio
async def test_citation_audit_malformed_llm_repair_and_registry_consistency() -> None:
    """Audit repairs malformed LLM JSON, fails closed when repair exhausted, and enforces registry consistency."""
    settings = Settings(_env_file=None, workflow_max_repair_attempts=1)
    registry = _build_frozen_registry()
    valid_ref = registry.to_evidence_ref("PAPER-1-S1")

    analyses = [
        PaperAnalysisOutput(
            paper_id=1,
            title="DPR",
            evidence_coverage="full_text",
            objective="Dense retrieval",
            methodology="Dual encoder",
            key_findings=[
                AgentClaim(
                    claim_id="C1",
                    statement="DPR hits 78.4% on NQ.",
                    citations=[valid_ref],
                )
            ],
        )
    ]

    # 1. Registry consistency checks: unfrozen registry & snapshot mismatch rejected.
    unfrozen = TrustedEvidenceRegistry()
    with pytest.raises(EvidenceRegistryError):
        EvidenceCitationAgent.build_input_from_registry(
            project_id=1,
            research_goal="Check consistency",
            paper_analyses=analyses,
            comparison=ComparisonOutput(),
            research_gaps=ResearchGapOutput(),
            registry=unfrozen,
        )

    good_input = EvidenceCitationAgent.build_input_from_registry(
        project_id=1,
        research_goal="Check consistency",
        paper_analyses=analyses,
        comparison=ComparisonOutput(),
        research_gaps=ResearchGapOutput(),
        registry=registry,
    )
    tampered_record = good_input.registry_records[0].model_copy(
        update={"text": "Tampered chunk text"}
    )
    tampered_input = EvidenceCitationInput(
        project_id=1,
        research_goal="Check consistency",
        paper_analyses=analyses,
        comparison=ComparisonOutput(),
        research_gaps=ResearchGapOutput(),
        evidence_block=good_input.evidence_block,
        registry_records=[tampered_record],
        allowed_source_ids=good_input.allowed_source_ids,
    )
    default_agent = EvidenceCitationAgent(
        llm_provider=MockProvider(settings=settings),
        settings=settings,
    )
    with pytest.raises(EvidenceRegistryError, match="conflicts with TrustedEvidenceRegistry"):
        await default_agent.audit_with_registry(tampered_input, registry=registry)

    # 2. Malformed LLM output recovered within repair budget.
    calls = 0

    def repair_factory(req: LLMRequest, model: str) -> str:
        nonlocal calls
        calls += 1
        if calls == 1:
            return '{"assessments": [{"claim_id": "WRONG_ID", "origin_stage": "paper_analysis", "support_status": "supported"}]}'
        return json.dumps(
            {
                "assessments": [
                    {
                        "claim_id": "C1",
                        "origin_stage": "paper_analysis",
                        "support_status": "supported",
                        "support_rationale": "Confirmed after repair.",
                    }
                ]
            }
        )

    repaired_agent = EvidenceCitationAgent(
        llm_provider=MockProvider(settings=settings, response_factory=repair_factory),
        settings=settings,
        allow_scripted_mock_assessments=True,
    )
    repaired_res = await repaired_agent.audit_with_registry(good_input, registry=registry)
    assert repaired_res.trace.repair_attempts_used == 1
    assert repaired_res.output.verified_claim_ids == ["C1"]

    # 3. Persistent malformed JSON exhausts repair attempts and raises AgentExecutionError.
    broken_agent = EvidenceCitationAgent(
        llm_provider=MockProvider(settings=settings, response_text="{not valid json"),
        settings=settings,
        allow_scripted_mock_assessments=True,
    )
    with pytest.raises(AgentExecutionError) as exc_info:
        await broken_agent.audit_with_registry(good_input, registry=registry)
    assert exc_info.value.repair_attempts_used == 1


class _OfflineNonMockProvider(BaseLLMProvider):
    """Minimal offline non-mock BaseLLMProvider verifying llm_and_rules assessment_mode."""

    @property
    def provider_name(self) -> str:
        return "offline-llm"

    @property
    def default_model(self) -> str:
        return "offline-test-model"

    async def generate(self, request: LLMRequest) -> LLMResponse:
        return LLMResponse(
            text=json.dumps(
                {
                    "assessments": [
                        {
                            "claim_id": "C-REAL",
                            "origin_stage": "paper_analysis",
                            "support_status": "supported",
                            "support_rationale": "Exact match found in PAPER-1-S1.",
                        }
                    ]
                }
            ),
            provider=self.provider_name,
            model=self.default_model,
            is_mock=False,
            finish_reason="stop",
            usage=LLMUsage(prompt_tokens=80, completion_tokens=20, total_tokens=100),
        )


@pytest.mark.anyio
async def test_non_mock_mode_chunk_page_mismatches_and_zero_claims() -> None:
    """Offline non-mock provider sets llm_and_rules mode; chunk/page mismatches and 0 claims work cleanly."""
    settings = Settings(_env_file=None)
    registry = _build_frozen_registry()

    provider = _OfflineNonMockProvider(settings=settings)
    agent = EvidenceCitationAgent(llm_provider=provider, settings=settings)

    # 1. Zero upstream claims returns empty completed audit with 0 LLM calls.
    empty_claims_input = EvidenceCitationAgent.build_input_from_registry(
        project_id=1,
        research_goal="Audit no claims",
        paper_analyses=[],
        comparison=ComparisonOutput(),
        research_gaps=ResearchGapOutput(),
        registry=registry,
    )
    zero_res = await agent.run(empty_claims_input)
    assert zero_res.trace.total_calls == 0
    assert zero_res.output.audited_claims == []
    assert zero_res.output.assessment_mode == "rules_only"

    # 2. Check llm_and_rules mode alongside chunk_id and page_end mismatches.
    valid_ref = registry.to_evidence_ref("PAPER-1-S1")
    analyses = [
        PaperAnalysisOutput(
            paper_id=1,
            title="DPR",
            evidence_coverage="full_text",
            objective="Dense retrieval",
            methodology="Dual encoder",
            key_findings=[
                AgentClaim(
                    claim_id="C-REAL",
                    statement="DPR scores 78.4% on NQ.",
                    citations=[valid_ref],
                ),
                AgentClaim(
                    claim_id="C-BAD-CHUNK-PAGE",
                    statement="Claim with wrong chunk and page end.",
                    citations=[
                        EvidenceRef(
                            source_id="PAPER-1-S1",
                            paper_id=1,
                            chunk_id="wrong-chunk-id",
                            page_start=2,
                            page_end=99,
                        )
                    ],
                ),
            ],
        )
    ]
    audit_input = EvidenceCitationAgent.build_input_from_registry(
        project_id=1,
        research_goal="Verify non-mock audit mode",
        paper_analyses=analyses,
        comparison=ComparisonOutput(),
        research_gaps=ResearchGapOutput(),
        registry=registry,
    )
    res = await agent.run(audit_input)
    assert res.output.assessment_mode == "llm_and_rules"
    assert res.output.verified_claim_ids == ["C-REAL"]
    assert res.trace.usage is not None and res.trace.usage.total_tokens == 100

    bad = next(c for c in res.output.audited_claims if c.claim_id == "C-BAD-CHUNK-PAGE")
    assert bad.citation_validity == "provenance_mismatch"
    assert bad.support_status == "unsupported"
    assert any("Chunk ID mismatch" in issue for issue in bad.issues)
    assert any("page_end mismatch" in issue for issue in bad.issues)
