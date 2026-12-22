"""Tests for Version 1.0 Phase 2: synthesis configuration, ResearchAnalysisRun persistence, and schemas."""

from pathlib import Path

import pytest
from pydantic import ValidationError
from sqlalchemy import select

from app.core.config import Settings
from app.core.exceptions import NotFoundError
from app.database.models import (
    Paper,
    Report,
    ResearchAnalysisRun,
    ResearchProject,
    WorkflowRun,
)
from app.database.repositories import ResearchResultRepository
from app.database.session import configure_database, get_session_factory, init_db
from app.schemas.llm import LLMUsage
from app.synthesis import (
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
    ResearchAnalysisDetailResponse,
    ResearchAnalysisRequest,
    ResearchAnalysisResult,
    ResearchAnalysisSummaryResponse,
    ResearchGapItem,
    ResearchSynthesisOutput,
    SynthesisCitation,
    SynthesisCitationAudit,
    SynthesisDiagnostics,
    SynthesisRetrievalStats,
    SynthesisSourceReference,
    ThematicReviewBlock,
    TrustedPaperMetadata,
)


def _sample_citation(
    *,
    source_id: str = "PAPER-1-S1",
    paper_id: int = 1,
    evidence_kind: str = "chunk",
    is_abstract_only: bool = False,
) -> SynthesisCitation:
    return SynthesisCitation(
        source_id=source_id,
        paper_id=paper_id,
        chunk_id=f"paper_{paper_id}_c0000_abcd1234",
        doi="10.1000/test.doi",
        page_start=1,
        page_end=2,
        evidence_kind=evidence_kind,  # type: ignore[arg-type]
        is_abstract_only=is_abstract_only,
    )


def _sample_analysis_result(project_id: int) -> ResearchAnalysisResult:
    cite_p1 = _sample_citation(source_id="PAPER-1-S1", paper_id=1)
    cite_p2_abs = SynthesisCitation(
        source_id="PAPER-2-ABS-1",
        paper_id=2,
        chunk_id="paper:2:abstract",
    )
    synthesis = ResearchSynthesisOutput(
        research_goal="Compare hybrid retrieval methods for literature synthesis",
        executive_summary="Hybrid BM25 and dense vector retrieval improves grounding over single-paper baselines.",
        paper_analyses=[
            PaperSynthesisItem(
                paper_id=1,
                title="Hybrid Retrieval for Academic RAG",
                authors=["Alice Researcher", "Bob Scientist"],
                doi="10.1000/hybrid.2024",
                publication_year=2024,
                venue="ACL Findings",
                url="https://example.org/paper1",
                evidence_coverage="full_text",
                is_abstract_only=False,
                evidence_source_ids=["PAPER-1-S1"],
                objective_or_focus="Evaluate BM25 + dense RRF retrieval on scientific chunks.",
                methodology_summary="Combines BM25Okapi and MiniLM embeddings via RRF (k=60).",
                datasets_and_domain="Biomedical and CS PDF corpora",
                key_findings=[
                    GroundedStatement(
                        statement="RRF outperformed isolated BM25 on recall@10 across multi-section papers.",
                        citations=[cite_p1],
                    )
                ],
                author_reported_limitations=[
                    GroundedStatement(
                        statement="Authors note dependence on clean PDF text extraction.",
                        citations=[cite_p1],
                    )
                ],
            ),
            PaperSynthesisItem(
                paper_id=2,
                title="Abstract-Only Domain Study",
                authors=["Carol Analyst"],
                doi="10.1000/abs.2023",
                publication_year=2023,
                venue="Information Retrieval Journal",
                evidence_coverage="abstract_only",
                evidence_source_ids=["PAPER-2-ABS-1"],
                objective_or_focus="Examine domain shift in neural rankers.",
                methodology_summary="Abstract reports cross-domain evaluation on three benchmark splits.",
                key_findings=[
                    GroundedStatement(
                        statement="Dense retrieval degraded under out-of-domain terminology without lexical matching.",
                        citations=[cite_p2_abs],
                    )
                ],
                author_reported_limitations=[],
            ),
        ],
        methodology_comparison=MethodologyComparisonSection(
            overview="Paper 1 evaluates full-text chunk fusion while Paper 2 examines cross-domain degradation.",
            comparison_rows=[
                MethodologyComparisonRow(
                    paper_id=1,
                    paper_title="Hybrid Retrieval for Academic RAG",
                    paper_authors=["Alice Researcher", "Bob Scientist"],
                    publication_year=2024,
                    venue="ACL Findings",
                    evidence_coverage="full_text",
                    approach_or_method="BM25 + MiniLM + RRF",
                    datasets_or_domain="Biomedical & CS PDFs",
                    evaluation_metrics="Recall@10",
                    key_strengths="Balances exact acronym match and semantic similarity",
                    methodological_limitations="Sensitive to PDF extraction artifacts",
                    citations=[cite_p1],
                )
            ],
            key_differences=[
                GroundedStatement(
                    statement="Only Paper 1 evaluated RRF fusion directly across full-text PDF chunks.",
                    citations=[cite_p1, cite_p2_abs],
                )
            ],
        ),
        findings_comparison=FindingsComparisonSection(
            overview="Both works show complementary strengths of lexical and dense retrieval.",
            comparison_rows=[
                FindingsComparisonRow(
                    theme="Out-of-domain & Terminology Handling",
                    agreement_level="consistent",
                    synthesis_summary="Lexical signals preserve exact technical terms when dense models drift.",
                    paper_results=[
                        FindingsPaperCell(
                            paper_id=1,
                            paper_title="Hybrid Retrieval for Academic RAG",
                            publication_year=2024,
                            evidence_coverage="full_text",
                            reported_outcome="Improved recall@10 via RRF",
                            reported_metrics="Recall@10",
                            citations=[cite_p1],
                        ),
                        FindingsPaperCell(
                            paper_id=2,
                            paper_title="Abstract-Only Domain Study",
                            publication_year=2023,
                            evidence_coverage="abstract_only",
                            reported_outcome="Reported dense degradation under domain shift",
                            reported_metrics=None,
                            citations=[cite_p2_abs],
                        ),
                    ],
                    citations=[cite_p1, cite_p2_abs],
                )
            ],
            key_agreements=[
                GroundedStatement(
                    statement="Exact term matching remains important alongside dense vectors.",
                    citations=[cite_p1, cite_p2_abs],
                )
            ],
            key_disagreements=[],
        ),
        limitations=LimitationAnalysisSection(
            author_reported_limitations=[
                GroundedStatement(
                    statement="PDF extraction errors reduce retrieval precision on scanned layouts.",
                    citations=[cite_p1],
                )
            ],
            ai_interpretations=[
                AIInterpretedLimitation(
                    statement="Direct metric comparison is constrained because Paper 2 provided abstract-only coverage.",
                    related_paper_ids=[2],
                    basis_citations=[cite_p2_abs],
                )
            ],
            corpus_and_evidence_limitations=[
                "Paper 2 was analyzed from abstract fallback only because full text was unavailable."
            ],
        ),
        potential_research_gaps=[
            ResearchGapItem(
                gap_id="GAP-1",
                title="Cross-domain evaluation of RRF under OCR noise",
                description="Neither paper evaluates how RRF weighting behaves on OCR-degraded domain-shifted PDFs.",
                rationale="Paper 1 notes extraction sensitivity while Paper 2 highlights domain shift.",
                related_paper_ids=[1, 2],
                supporting_citations=[cite_p1, cite_p2_abs],
                is_verified_finding=False,
            )
        ],
        literature_review=LiteratureReviewSection(
            introduction_and_scope="This synthesis reviews two selected studies on hybrid and domain-shifted retrieval.",
            thematic_sections=[
                ThematicReviewBlock(
                    heading="Lexical-Dense Synergy",
                    narrative="Evidence from Paper 1 and Paper 2 supports combining BM25 and dense embeddings.",
                    citations=[cite_p1, cite_p2_abs],
                )
            ],
            cross_paper_synthesis="Together, the papers indicate hybrid retrieval mitigates single-paradigm blind spots.",
            conclusion="Full-text evaluation across broader corpora remains warranted.",
        ),
    )

    return ResearchAnalysisResult(
        project_id=project_id,
        research_goal="Compare hybrid retrieval methods for literature synthesis",
        status="completed",
        include_abstract_fallback=True,
        selected_paper_ids=[1, 2],
        synthesis=synthesis,
        referenced_sources=[
            SynthesisSourceReference(
                source_id="PAPER-1-S1",
                chunk_id="paper_1_c0000_abcd1234",
                paper_id=1,
                chunk_index=0,
                evidence_kind="chunk",
                title="Hybrid Retrieval for Academic RAG",
                authors=["Alice Researcher", "Bob Scientist"],
                doi="10.1000/hybrid.2024",
                publication_year=2024,
                venue="ACL Findings",
                page_start=1,
                page_end=2,
                bm25_rank=1,
                bm25_score=2.5,
                semantic_rank=1,
                semantic_score=0.91,
                rrf_score=0.0328,
                excerpt="Sample retrieved chunk text.",
            ),
            SynthesisSourceReference(
                source_id="PAPER-2-ABS-1",
                chunk_id="paper:2:abstract",
                paper_id=2,
                chunk_index=0,
                evidence_kind="abstract",
                title="Abstract-Only Domain Study",
                authors=["Carol Analyst"],
                doi="10.1000/abs.2023",
                publication_year=2023,
                venue="Information Retrieval Journal",
                excerpt="Abstract text excerpt.",
            ),
        ],
        citation_audit=SynthesisCitationAudit(
            cited_source_ids=["PAPER-1-S1", "PAPER-2-ABS-1"],
            unknown_source_ids=[],
            paper_mismatched_source_ids=[],
            abstract_only_source_ids=["PAPER-2-ABS-1"],
            abstract_only_paper_ids=[2],
            all_citations_valid=True,
            citations_grounded=True,
            verified_claims=False,
        ),
        warnings=["Paper 2 analyzed using abstract-only fallback."],
        diagnostics=SynthesisDiagnostics(
            provider="openrouter",
            model="openrouter/free",
            is_mock=False,
            prompt_version="synthesis-v1.0",
            max_tokens_budget=2400,
            repair_attempts_used=0,
            usage=LLMUsage(prompt_tokens=600, completion_tokens=500, total_tokens=1100),
            duration_ms=1250.5,
            retrieval=SynthesisRetrievalStats(
                selected_paper_count=2,
                chunked_paper_count=1,
                abstract_fallback_paper_count=1,
                insufficient_paper_count=0,
                total_retrieved_sources=2,
                per_paper_source_counts={1: 1, 2: 1},
                context_char_count=980,
            ),
        ),
    )


def test_synthesis_configuration_defaults_and_active_env() -> None:
    """Settings exposes dedicated V1.0 synthesis defaults and active .env value 2400."""
    isolated = Settings(_env_file=None)
    assert isolated.research_synthesis_max_tokens == 2400
    assert isolated.research_synthesis_max_papers == 8
    assert isolated.research_synthesis_max_sources == 16
    assert isolated.research_synthesis_max_context_chars == 14000
    assert isolated.research_synthesis_max_repair_attempts == 1
    assert isolated.research_synthesis_per_paper_candidate_top_k == 12
    assert isolated.research_synthesis_prompt_version == "synthesis-v1.0"

    with pytest.raises(ValidationError):
        Settings(_env_file=None, research_synthesis_max_tokens=100)
    with pytest.raises(ValidationError):
        Settings(_env_file=None, research_synthesis_max_papers=0)

    active_env = Path(__file__).resolve().parents[1] / ".env"
    if active_env.exists():
        loaded = Settings()
        assert loaded.research_synthesis_max_tokens == 2400
        assert loaded.llm_model == "openrouter/free"


def test_synthesis_citation_and_schema_invariants() -> None:
    """Enforce citation provenance, abstract identification, unverified gaps, and anti-fabrication boundaries."""
    # 1. Citation source_id must align with paper_id and valid format
    with pytest.raises(ValidationError, match="conflicts with paper_id"):
        SynthesisCitation(source_id="PAPER-2-S1", paper_id=1)

    with pytest.raises(ValidationError, match="Invalid synthesis source_id"):
        SynthesisCitation(source_id="S1", paper_id=1)

    with pytest.raises(ValidationError, match="page_end"):
        SynthesisCitation(source_id="PAPER-1-S1", paper_id=1, page_start=5, page_end=2)

    # 2. Abstract-only citations auto-identify themselves cleanly
    abs_cite = SynthesisCitation(source_id="PAPER-3-ABS-1", paper_id=3)
    assert abs_cite.evidence_kind == "abstract"
    assert abs_cite.is_abstract_only is True

    # 3. Every GroundedStatement requires at least one citation
    with pytest.raises(ValidationError):
        GroundedStatement(statement="Uncited finding", citations=[])

    # 4. ResearchGapItem strictly rejects is_verified_finding=True and requires citations
    with pytest.raises(ValidationError):
        ResearchGapItem(
            gap_id="GAP-1",
            title="Bad gap",
            description="Claimed verified",
            rationale="Invalid",
            supporting_citations=[_sample_citation()],
            is_verified_finding=True,  # type: ignore[arg-type]
        )

    with pytest.raises(ValidationError):
        ResearchGapItem(
            gap_id="GAP-1",
            title="Uncited gap",
            description="No sources",
            rationale="Missing citations",
            supporting_citations=[],
        )

    # 5. PaperSynthesisItem enforces abstract_only consistency
    with pytest.raises(ValidationError, match="conflicts with is_abstract_only"):
        PaperSynthesisItem(
            paper_id=1,
            title="Test",
            evidence_coverage="full_text",
            is_abstract_only=True,
            objective_or_focus="Focus",
            methodology_summary="Method",
        )

    abs_item = PaperSynthesisItem(
        paper_id=1,
        title="Abstract Paper",
        evidence_coverage="abstract_only",
        objective_or_focus="Focus",
        methodology_summary="Method",
    )
    assert abs_item.is_abstract_only is True

    # 6. LLMSynthesisDraft forbids unknown/fabricated bibliographic fields on paper drafts
    with pytest.raises(ValidationError):
        LLMSynthesisDraft.model_validate(
            {
                "executive_summary": "Summary",
                "paper_analyses": [
                    {
                        "paper_id": 1,
                        "title": "LLM should not supply title directly",
                        "evidence_coverage": "full_text",
                        "objective_or_focus": "Focus",
                        "methodology_summary": "Method",
                    }
                ],
                "methodology_comparison": {"overview": "Overview"},
                "findings_comparison": {"overview": "Overview"},
                "limitations": {},
                "potential_research_gaps": [],
                "literature_review": {
                    "introduction_and_scope": "Intro",
                    "cross_paper_synthesis": "Synthesis",
                    "conclusion": "Conclusion",
                },
            }
        )

    # 7. Request validation checks goal length, boolean rejection, and paper_id dedup
    req = ResearchAnalysisRequest(
        research_goal="  Compare retrieval methods  ",
        paper_ids=[3, 1, 3],
        include_abstract_fallback=True,
    )
    assert req.research_goal == "Compare retrieval methods"
    assert req.paper_ids == [3, 1]

    with pytest.raises(ValidationError):
        ResearchAnalysisRequest(research_goal="  ab ")
    with pytest.raises(ValidationError):
        ResearchAnalysisRequest(research_goal="Valid goal", max_papers=True)  # type: ignore[arg-type]

    # 8. TrustedPaperMetadata normalizes optional metadata fields cleanly
    trusted = TrustedPaperMetadata(
        paper_id=1,
        title="  Clean Title  ",
        authors=["Author A"],
        doi=" 10.1000/xyz ",
        venue="  NeurIPS  ",
    )
    assert trusted.title == "Clean Title"
    assert trusted.doi == "10.1000/xyz"
    assert trusted.venue == "NeurIPS"


def test_research_result_repository_additive_persistence_and_sanitization(tmp_path: Path) -> None:
    """ResearchAnalysisRun preserves existing WorkflowRun/Report records, cascades on project delete, and scrubs secrets."""
    secret = "sk-or-v1-supersecret-synthesis-key-9999"
    settings = Settings(
        _env_file=None,
        data_dir=tmp_path / "data",
        openrouter_api_key=secret,  # type: ignore[arg-type]
    )
    init_db(database_url=settings.database_url)
    configure_database(settings.database_url)
    session_factory = get_session_factory()

    with session_factory() as db:
        project = ResearchProject(
            name="V1 Synthesis Project",
            research_topic="Hybrid RAG research",
        )
        paper = Paper(
            title="Shared Paper Record",
            normalized_title="shared paper record",
            authors=["Author One"],
            doi="10.1000/shared.1",
            publication_year=2024,
            source="openalex",
        )
        db.add_all([project, paper])
        db.flush()

        existing_wf = WorkflowRun(
            project_id=project.id,
            status="completed",
            query_focus="Legacy v2 run",
            provider="mock",
            model="mock-research-llm",
            is_mock=True,
        )
        existing_report = Report(
            project_id=project.id,
            title="Existing Report",
            status="generated",
            paper_count=1,
        )
        db.add_all([existing_wf, existing_report])
        db.commit()
        project_id = project.id
        paper_id = paper.id
        wf_id = existing_wf.id
        report_id = existing_report.id

    # Re-running additive init_db must preserve existing records safely
    init_db(database_url=settings.database_url)

    sample_result = _sample_analysis_result(project_id)

    with session_factory() as db:
        repo = ResearchResultRepository(db)
        created = repo.create_from_result(
            project_id=project_id,
            result=sample_result,
            settings=settings,
        )
        failed = repo.create_failed_run(
            project_id=project_id,
            research_goal=f"Failed goal with Bearer {secret}",
            provider="openrouter",
            model="openrouter/free",
            is_mock=False,
            error_message=f"Provider error using {secret} at {tmp_path / 'secret.json'}",
            selected_paper_count=2,
            settings=settings,
        )

        # Verify sanitization scrubbed secret and local path
        assert secret not in failed.research_goal
        assert secret not in (failed.error_message or "")
        assert str(tmp_path) not in (failed.error_message or "")
        assert "[REDACTED]" in (failed.error_message or "")

        # Verify DTO round-trip for completed 7-section result
        fetched = repo.get_by_id(created.id)
        summary_dto = ResearchAnalysisSummaryResponse.from_orm_record(fetched)
        detail_dto = ResearchAnalysisDetailResponse.from_orm_record(fetched)
        assert summary_dto.analyzed_paper_count == 2
        assert detail_dto.result is not None
        assert detail_dto.result.synthesis is not None
        assert len(detail_dto.result.synthesis.paper_analyses) == 2
        assert detail_dto.result.synthesis.potential_research_gaps[0].is_verified_finding is False
        assert detail_dto.result.synthesis.methodology_comparison.comparison_rows[0].paper_title == "Hybrid Retrieval for Academic RAG"

        # Newest-first listing + pagination
        items, total = repo.list_by_project(project_id, skip=0, limit=1)
        assert total == 2
        assert len(items) == 1
        assert items[0].id == failed.id

        # Deleting one ResearchAnalysisRun leaves WorkflowRun, Report, and sibling run intact
        repo.delete_record(failed.id)
        with pytest.raises(NotFoundError):
            repo.get_by_id(failed.id)
        assert db.get(WorkflowRun, wf_id) is not None
        assert db.get(Report, report_id) is not None

        # Unknown project or analysis ID raises NotFoundError
        with pytest.raises(NotFoundError):
            repo.list_by_project(999999)
        with pytest.raises(NotFoundError):
            repo.create_failed_run(
                project_id=999999,
                research_goal="Missing",
                provider="mock",
                model="mock",
                is_mock=True,
                error_message="Err",
            )

    # Deleting project cascades ResearchAnalysisRun rows while keeping shared Paper intact
    with session_factory() as db:
        proj = db.get(ResearchProject, project_id)
        assert proj is not None
        db.delete(proj)
        db.commit()

        remaining_runs = list(db.scalars(select(ResearchAnalysisRun)).all())
        assert remaining_runs == []
        assert db.get(Paper, paper_id) is not None
