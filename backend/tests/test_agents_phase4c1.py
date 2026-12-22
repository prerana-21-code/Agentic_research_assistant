"""Offline tests for Module 9 Phase 4C.1: ResearchOrchestrator and DI integration."""

import asyncio
import json
from pathlib import Path

import pytest
from sqlalchemy.orm import sessionmaker

from app.agents import (
    MultiAgentWorkflowRequest,
    ResearchOrchestrator,
    ResearchWorkflowResult,
)
from app.api.deps import get_research_orchestrator
from app.core.config import Settings
from app.core.exceptions import AgentExecutionError, NotFoundError, WorkflowConfigurationError, WorkflowTimeoutError
from app.database.models import Paper, PaperDocument, ResearchProject, SelectedPaper
from app.database.session import configure_database, get_session_factory, init_db
from app.ingestion.chunker import ChunkPaperMetadata, ChunkRecord, SentenceChunker
from app.ingestion.text_cleaner import CleanedPage
from app.llm import BaseLLMProvider, MockProvider
from app.schemas.llm import LLMRequest, LLMResponse, LLMUsage
from app.schemas.retrieval import HybridSearchHitResponse, HybridSearchRequest, HybridSearchResponse


def _seed_project_papers(
    tmp_path: Path,
    *,
    paper_specs: list[dict],
) -> tuple[Settings, sessionmaker, int]:
    """Seed an isolated SQLite DB and JSONL chunk files under tmp_path."""
    settings = Settings(
        _env_file=None,
        data_dir=tmp_path / "data",
        workflow_max_concurrent_llm_calls=2,
        workflow_max_repair_attempts=0,
    )
    init_db(database_url=settings.database_url)
    configure_database(settings.database_url)
    session_factory = get_session_factory()
    chunker = SentenceChunker(settings=settings)

    with session_factory() as db:
        project = ResearchProject(
            name="Hybrid RAG Study",
            research_topic="Dense vs BM25 vs RRF retrieval",
        )
        db.add(project)
        db.flush()

        for spec in paper_specs:
            paper = Paper(
                title=spec["title"],
                normalized_title=spec["title"].lower(),
                authors=spec.get("authors", ["Author A"]),
                abstract=spec.get("abstract"),
                doi=spec.get("doi"),
                publication_year=spec.get("year", 2023),
                source=spec.get("source", "openalex"),
            )
            db.add(paper)
            db.flush()

            db.add(
                SelectedPaper(
                    project_id=project.id,
                    paper_id=paper.id,
                    is_selected=spec.get("is_selected", True),
                )
            )

            chunks_text = spec.get("chunks")
            if chunks_text:
                cleaned_pages = [
                    CleanedPage(page_number=idx + 1, text=txt, char_count=len(txt))
                    for idx, txt in enumerate(chunks_text)
                ]
                chunks = chunker.chunk_pages(
                    cleaned_pages,
                    metadata=ChunkPaperMetadata(
                        paper_id=paper.id,
                        title=paper.title,
                        doi=paper.doi,
                        publication_year=paper.publication_year,
                        source=paper.source,
                    ),
                )
                _, rel_path = chunker.write_chunks_jsonl(paper.id, chunks)
                db.add(
                    PaperDocument(
                        paper_id=paper.id,
                        download_status="downloaded",
                        extraction_status="extracted",
                        cleaning_status="cleaned",
                        chunking_status="chunked",
                        chunks_file_path=rel_path,
                        chunk_count=len(chunks),
                    )
                )

        db.commit()
        return settings, session_factory, project.id


class _FakeHybridSearchService:
    """Offline fake HybridSearchService verifying project scoping and returning additional chunks."""

    def __init__(self, hits_by_query: dict[str, list[HybridSearchHitResponse]]) -> None:
        self.hits_by_query = hits_by_query
        self.calls: list[tuple[int, HybridSearchRequest]] = []

    async def hybrid_search(
        self,
        project_id: int,
        request: HybridSearchRequest,
    ) -> HybridSearchResponse:
        self.calls.append((project_id, request))
        if request.query == "raise_query_error":
            raise RuntimeError("Simulated hybrid retrieval failure")
        hits = list(self.hits_by_query.get(request.query, []))
        return HybridSearchResponse(
            project_id=project_id,
            query=request.query,
            candidate_top_k=request.candidate_top_k or 20,
            top_k=request.top_k or 10,
            rrf_k=request.rrf_k or 60,
            bm25_candidate_count=len(hits),
            semantic_candidate_count=len(hits),
            searched_paper_count=len(request.paper_ids or []),
            total_results=len(hits),
            results=hits,
        )


@pytest.mark.anyio
async def test_orchestrator_end_to_end_order_lifecycle_telemetry_and_no_db_lock(
    tmp_path: Path,
) -> None:
    """Verifies exact 12-stage order, planner retrieval append, no open DB during LLM, and telemetry."""
    settings, base_factory, project_id = _seed_project_papers(
        tmp_path,
        paper_specs=[
            {
                "title": "Dense Passage Retrieval",
                "authors": ["Vladimir Karpukhin"],
                "doi": "10.1000/dpr",
                "year": 2020,
                "chunks": ["DPR achieves 78.4% recall on Natural Questions."],
            },
            {
                "title": "Abstract-Only Sparse Baseline",
                "authors": ["Bob Analyst"],
                "doi": "10.1000/bm25",
                "year": 2021,
                "abstract": "BM25 excels on rare lexical identifiers such as YOLOv8.",
                "chunks": None,
            },
            {
                "title": "Unprocessed Selected Paper",
                "chunks": None,
                "abstract": None,
            },
            {
                "title": "Broken Analysis Paper",
                "doi": "10.1000/broken",
                "chunks": ["This paper's mock response will return invalid JSON."],
            },
            {
                "title": "Deselected Paper Must Never Enter Workflow",
                "is_selected": False,
                "chunks": ["Secret deselected paper text."],
            },
        ],
    )

    active_sessions = 0
    max_sessions_seen = 0

    class TrackingSessionFactory:
        def __call__(self):
            return self._ctx()

        class _ctx:
            def __enter__(self):
                nonlocal active_sessions, max_sessions_seen
                active_sessions += 1
                max_sessions_seen = max(max_sessions_seen, active_sessions)
                self._db = base_factory()
                return self._db

            def __exit__(self, exc_type, exc, tb):
                nonlocal active_sessions
                try:
                    self._db.close()
                finally:
                    active_sessions -= 1

    # Read paper 1 chunk_id to ensure planner retrieval deduplicates existing chunk and appends a new one.
    p1_chunks_path = SentenceChunker(settings=settings).target_chunks_path(1)
    p1_existing_chunk = SentenceChunker.read_chunks_jsonl(p1_chunks_path)[0]

    fake_hybrid = _FakeHybridSearchService(
        hits_by_query={
            "DPR latency": [
                HybridSearchHitResponse(
                    rank=1,
                    chunk_id=p1_existing_chunk.chunk_id,
                    paper_id=1,
                    chunk_index=p1_existing_chunk.chunk_index,
                    text=p1_existing_chunk.text,
                    rrf_score=0.032,
                    page_start=p1_existing_chunk.page_start,
                    page_end=p1_existing_chunk.page_end,
                    title="Dense Passage Retrieval",
                    doi="10.1000/dpr",
                    publication_year=2020,
                    source="openalex",
                ),
                HybridSearchHitResponse(
                    rank=2,
                    chunk_id="p1-planner-extra",
                    paper_id=1,
                    chunk_index=9,
                    text="FAISS HNSW dense search adds 14 GB index memory.",
                    rrf_score=0.029,
                    page_start=5,
                    page_end=5,
                    title="Dense Passage Retrieval",
                    doi="10.1000/dpr",
                    publication_year=2020,
                    source="openalex",
                ),
            ]
        }
    )

    llm_stage_sequence: list[str] = []
    in_flight_analysis = 0
    max_analysis_concurrency = 0

    class NonMockSequentialProvider(BaseLLMProvider):
        @property
        def provider_name(self) -> str:
            return "offline-router"

        @property
        def default_model(self) -> str:
            return "offline/free-router"

        async def generate(self, request: LLMRequest) -> LLMResponse:
            nonlocal in_flight_analysis, max_analysis_concurrency
            # Crucial assertion: NO SQLite session is held open during any LLM call!
            assert active_sessions == 0

            agent = str(request.metadata.get("agent", ""))
            stage = str(request.metadata.get("stage", ""))
            llm_stage_sequence.append(stage)

            if agent == "research_planner":
                text = json.dumps(
                    {
                        "refined_goal": "Compare dense and lexical retrieval with memory tradeoffs",
                        "sub_questions": ["What recall and memory costs do dense encoders report?"],
                        "comparison_dimensions": ["Recall", "Memory Overhead"],
                        "retrieval_queries": [
                            {
                                "query": "DPR latency",
                                "rationale": "Retrieve extra memory chunk",
                                "target_paper_ids": [1],
                            },
                            {
                                "query": "raise_query_error",
                                "rationale": "Verify planner query failure isolation",
                                "target_paper_ids": [1],
                            },
                        ],
                        "review_outline_sections": ["Dense vs Lexical Findings"],
                    }
                )
                model_used = "planner-model-v1"
            elif agent == "paper_analysis":
                in_flight_analysis += 1
                max_analysis_concurrency = max(max_analysis_concurrency, in_flight_analysis)
                try:
                    await asyncio.sleep(0.01)
                    if stage == "paper_analysis:4":
                        text = "{malformed json output"
                    elif stage == "paper_analysis:1":
                        assert "PAPER-1-S1" in (request.prompt or "")
                        assert "PAPER-1-S2" in (request.prompt or "")
                        text = json.dumps(
                            {
                                "paper_id": 1,
                                "title": "Dense Passage Retrieval",
                                "evidence_coverage": "full_text",
                                "objective": "Evaluate DPR recall and memory.",
                                "methodology": "Dual transformer encoder + FAISS.",
                                "datasets_and_benchmarks": ["Natural Questions"],
                                "metrics_and_results": ["78.4% recall", "14 GB index memory"],
                                "key_findings": [
                                    {
                                        "claim_id": "CLM-P1-1",
                                        "statement": "DPR reaches 78.4% recall with 14 GB FAISS index RAM.",
                                        "citations": [
                                            {"source_id": "PAPER-1-S1", "paper_id": 1},
                                            {"source_id": "PAPER-1-S2", "paper_id": 1},
                                        ],
                                    }
                                ],
                                "interpretations": [],
                                "limitations": [],
                                "evidence_notes": [],
                                "cited_source_ids": ["PAPER-1-S1", "PAPER-1-S2"],
                            }
                        )
                    else:
                        text = json.dumps(
                            {
                                "paper_id": 2,
                                "title": "Abstract-Only Sparse Baseline",
                                "evidence_coverage": "abstract_only",
                                "objective": "Evaluate BM25 acronym recall.",
                                "methodology": "Not reported in abstract.",
                                "key_findings": [
                                    {
                                        "claim_id": "CLM-P2-1",
                                        "statement": "BM25 excels on rare lexical identifiers.",
                                        "citations": [{"source_id": "PAPER-2-ABS-1", "paper_id": 2}],
                                    }
                                ],
                                "interpretations": [],
                                "limitations": [],
                                "evidence_notes": ["Abstract-only source."],
                                "cited_source_ids": ["PAPER-2-ABS-1"],
                            }
                        )
                finally:
                    in_flight_analysis -= 1
                model_used = "analyst-model-v1"
            elif agent == "comparison":
                text = json.dumps(
                    {
                        "dimension_comparisons": [],
                        "cross_paper_themes": [
                            {
                                "claim_id": "CLM-CMP-1",
                                "statement": "Dense and sparse approaches target complementary regimes.",
                                "citations": [
                                    {"source_id": "PAPER-1-S1", "paper_id": 1},
                                    {"source_id": "PAPER-2-ABS-1", "paper_id": 2},
                                ],
                            }
                        ],
                        "methodological_tradeoffs": [],
                    }
                )
                model_used = "comparator-model-v1"
            elif agent == "research_gap":
                text = json.dumps(
                    {
                        "candidate_gaps": [
                            {
                                "gap_id": "GAP-1",
                                "title": "Hybrid compression benchmarks needed",
                                "description": "Memory tradeoffs across lexical+dense fusion are understudied.",
                                "gap_category": "empirical_evaluation",
                                "supporting_claims": [],
                                "related_paper_ids": [1, 2],
                                "suggested_direction": "Benchmark quantized RRF indexes.",
                                "is_verified_finding": False,
                            }
                        ],
                        "evidence_insufficiencies": ["Paper 2 lacks full text."],
                    }
                )
                model_used = "gap-model-v1"
            elif agent == "evidence_citation":
                text = json.dumps(
                    {
                        "assessments": [
                            {
                                "claim_id": "CLM-P1-1",
                                "origin_stage": "paper_analysis",
                                "support_status": "supported",
                                "support_rationale": "Both figures confirmed in PAPER-1-S1 and PAPER-1-S2.",
                            },
                            {
                                "claim_id": "CLM-P2-1",
                                "origin_stage": "paper_analysis",
                                "support_status": "supported",
                                "support_rationale": "Stated in PAPER-2-ABS-1.",
                            },
                            {
                                "claim_id": "CLM-CMP-1",
                                "origin_stage": "comparison",
                                "support_status": "partially_supported",
                                "support_rationale": "Supported qualitatively across papers.",
                            },
                        ]
                    }
                )
                model_used = "audit-model-v1"
            else:
                # LiteratureReviewAgent runs strictly AFTER EvidenceCitationAgent.
                assert "evidence_citation" in llm_stage_sequence
                text = json.dumps(
                    {
                        "title": "Structured Review of Dense and Lexical Retrieval",
                        "executive_summary": "DPR achieves 78.4% recall [PAPER-1-S1] at 14 GB index memory [PAPER-1-S2].",
                        "research_background_and_scope": "Evaluates 4 selected papers.",
                        "thematic_sections": [
                            {
                                "heading": "Dense vs Lexical Findings",
                                "narrative": "Verified recall is 78.4% [PAPER-1-S1] with rare-entity coverage [PAPER-2-ABS-1].",
                                "verified_claims_used": ["CLM-P1-1", "CLM-P2-1"],
                                "cited_source_ids": ["PAPER-1-S1", "PAPER-1-S2", "PAPER-2-ABS-1"],
                            }
                        ],
                        "comparison_synthesis": "Dense retrieval trades higher RAM for semantic recall.",
                        "findings_and_disagreements": "Partially supported comparisons remain separated.",
                        "evidence_limitations": [],
                    }
                )
                model_used = "review-model-v1"

            return LLMResponse(
                text=text,
                provider=self.provider_name,
                model=model_used,
                is_mock=False,
                finish_reason="stop",
                usage=LLMUsage(prompt_tokens=100, completion_tokens=40, total_tokens=140),
            )

    orchestrator = ResearchOrchestrator(
        settings=settings,
        llm_provider=NonMockSequentialProvider(settings=settings),
        hybrid_search_service=fake_hybrid,  # type: ignore[arg-type]
        session_factory_provider=lambda: TrackingSessionFactory(),  # type: ignore[return-value]
    )

    req = MultiAgentWorkflowRequest(
        research_goal="Compare DPR vs BM25 retrieval",
        include_abstract_fallback=True,
    )
    result = await orchestrator.run(project_id, req)

    assert isinstance(result, ResearchWorkflowResult)
    assert max_sessions_seen == 1
    assert active_sessions == 0
    assert max_analysis_concurrency <= 2

    # Exact 12-step stage sequence preserved.
    assert result.execution_order == [
        "preflight",
        "initial_evidence",
        "research_planner",
        "planner_retrieval",
        "registry_freeze",
        "paper_analysis",
        "comparison",
        "research_gap",
        "evidence_citation",
        "literature_review",
        "final_citation_validation",
    ]
    assert llm_stage_sequence.index("evidence_citation") < llm_stage_sequence.index("literature_review")
    assert llm_stage_sequence.index("comparison") < llm_stage_sequence.index("research_gap")

    assert result.status == "partial_failure"  # Paper 4 failed gracefully without crashing batch.
    assert result.selected_paper_ids == [1, 2, 3, 4]  # Paper 5 (deselected) never included.
    assert result.failed_paper_ids == [4]
    assert result.insufficient_paper_ids == [3]
    assert result.registry_frozen is True
    assert result.registered_evidence_count == 4  # PAPER-1-S1, PAPER-1-S2, PAPER-2-ABS-1, PAPER-4-S1

    # Literature review and final validation checks.
    assert result.literature_review.status == "completed"
    assert [c.claim_id for c in result.literature_review.verified_observations] == [
        "CLM-P1-1",
        "CLM-P2-1",
    ]
    assert [c.claim_id for c in result.literature_review.partially_supported_claims] == ["CLM-CMP-1"]
    assert result.literature_review.final_citation_validation is not None
    assert result.literature_review.final_citation_validation.all_citations_valid is True

    # Token & actual model telemetry aggregation (7 successful LLM calls * 140 tokens).
    assert result.diagnostics.total_prompt_tokens == 700
    assert result.diagnostics.total_completion_tokens == 280
    assert result.diagnostics.total_tokens == 980
    assert result.diagnostics.usage_reported_calls == 7
    assert "planner-model-v1" in result.diagnostics.models_used
    assert "review-model-v1" in result.diagnostics.models_used
    assert len(result.warnings) >= 3  # missing paper 3, planner query error, failed paper 4


@pytest.mark.anyio
async def test_zero_selected_papers_insufficient_evidence_and_mock_uncertainty(
    tmp_path: Path,
) -> None:
    """Handles zero selected papers, all-insufficient papers, and MockProvider uncertainty preservation."""
    # 1. Zero selected papers project.
    settings_empty, factory_empty, empty_project_id = _seed_project_papers(
        tmp_path / "empty",
        paper_specs=[],
    )
    mock_provider = MockProvider(settings=settings_empty)
    orch_empty = ResearchOrchestrator(
        settings=settings_empty,
        llm_provider=mock_provider,
        session_factory_provider=lambda: factory_empty,
    )
    res_empty = await orch_empty.run(
        empty_project_id,
        MultiAgentWorkflowRequest(research_goal="Analyze empty project"),
    )
    assert res_empty.status == "insufficient_evidence"
    assert res_empty.selected_paper_ids == []
    assert res_empty.diagnostics.total_llm_calls == 0
    assert res_empty.literature_review.status == "insufficient_evidence"
    assert res_empty.registry_frozen is True

    # Missing project ID raises NotFoundError.
    with pytest.raises(NotFoundError):
        await orch_empty.run(99999, MultiAgentWorkflowRequest(research_goal="Missing project"))

    # 2. Selected papers exist, all without chunks or abstract fallback -> insufficient_evidence.
    settings_insuff, factory_insuff, insuff_pid = _seed_project_papers(
        tmp_path / "insuff",
        paper_specs=[{"title": "Unchunked Paper", "chunks": None, "abstract": "Has abstract but disabled"}],
    )

    def planner_only_factory(req: LLMRequest, model: str) -> str:
        return json.dumps(
            {
                "refined_goal": "Analyze unchunked paper",
                "sub_questions": ["Is text available?"],
                "comparison_dimensions": ["Coverage"],
                "retrieval_queries": [],
                "review_outline_sections": ["Scope"],
            }
        )

    orch_insuff = ResearchOrchestrator(
        settings=settings_insuff,
        llm_provider=MockProvider(settings=settings_insuff, response_factory=planner_only_factory),
        session_factory_provider=lambda: factory_insuff,
    )
    res_insuff = await orch_insuff.run(
        insuff_pid,
        MultiAgentWorkflowRequest(
            research_goal="Analyze without abstract fallback",
            include_abstract_fallback=False,
        ),
    )
    assert res_insuff.status == "insufficient_evidence"
    assert res_insuff.insufficient_paper_ids == [1]
    assert res_insuff.comparison is None
    assert res_insuff.research_gaps is None
    assert res_insuff.literature_review.status == "insufficient_evidence"
    assert res_insuff.diagnostics.total_llm_calls == 1  # Planner only

    # 3. MockProvider uncertainty preservation across full orchestrated pipeline.
    settings_mock, factory_mock, mock_pid = _seed_project_papers(
        tmp_path / "mock_uncertain",
        paper_specs=[{"title": "Mock Study", "chunks": ["Mock chunk asserts 91% score."]}],
    )

    def full_mock_factory(req: LLMRequest, model: str) -> str:
        agent = str(req.metadata.get("agent", ""))
        if agent == "research_planner":
            return json.dumps(
                {
                    "refined_goal": "Review mock study",
                    "sub_questions": ["What score is stated?"],
                    "comparison_dimensions": ["Metrics"],
                    "retrieval_queries": [],
                    "review_outline_sections": ["Summary"],
                }
            )
        if agent == "paper_analysis":
            return json.dumps(
                {
                    "paper_id": 1,
                    "title": "Mock Study",
                    "evidence_coverage": "full_text",
                    "objective": "Obj",
                    "methodology": "Meth",
                    "key_findings": [
                        {
                            "claim_id": "MC-1",
                            "statement": "Mock chunk reports 91% score.",
                            "citations": [{"source_id": "PAPER-1-S1", "paper_id": 1}],
                        }
                    ],
                    "interpretations": [],
                    "limitations": [],
                    "cited_source_ids": ["PAPER-1-S1"],
                }
            )
        if agent == "comparison":
            return json.dumps({"dimension_comparisons": [], "cross_paper_themes": [], "methodological_tradeoffs": []})
        if agent == "research_gap":
            return json.dumps({"candidate_gaps": [], "evidence_insufficiencies": []})
        return json.dumps(
            {
                "title": "Mock Review",
                "executive_summary": "Summary [PAPER-1-S1]",
                "research_background_and_scope": "Scope",
                "thematic_sections": [
                    {
                        "heading": "Summary",
                        "narrative": "Mentions [PAPER-1-S1] without claiming semantic verification.",
                        "verified_claims_used": [],
                        "cited_source_ids": ["PAPER-1-S1"],
                    }
                ],
                "comparison_synthesis": "Single-paper scope.",
                "findings_and_disagreements": "Audit remained uncertain under MockProvider.",
                "evidence_limitations": [],
            }
        )

    orch_mock = ResearchOrchestrator(
        settings=settings_mock,
        llm_provider=MockProvider(settings=settings_mock, response_factory=full_mock_factory),
        session_factory_provider=lambda: factory_mock,
    )
    mock_res = await orch_mock.run(
        mock_pid,
        MultiAgentWorkflowRequest(research_goal="Verify mock uncertainty preservation"),
    )
    assert mock_res.status == "completed"
    assert mock_res.citation_audit is not None
    assert mock_res.citation_audit.assessment_mode == "mock"
    assert mock_res.citation_audit.verified_claim_ids == []
    assert [c.claim_id for c in mock_res.citation_audit.uncertain_claims] == ["MC-1"]
    assert mock_res.literature_review.verified_observations == []
    assert [c.claim_id for c in mock_res.literature_review.uncertain_claims] == ["MC-1"]


@pytest.mark.anyio
async def test_critical_failure_timeout_cancellation_and_deps_integration(tmp_path: Path) -> None:
    """Enforces critical-agent fail-closed errors, duration timeout, cancellation, and deps wiring."""
    settings, session_factory, project_id = _seed_project_papers(
        tmp_path,
        paper_specs=[{"title": "Timeout Test Paper", "chunks": ["Sample chunk."]}],
    )

    # 1. Critical failure in ResearchPlannerAgent aborts cleanly.
    broken_orch = ResearchOrchestrator(
        settings=settings,
        llm_provider=MockProvider(settings=settings, response_text="{bad planner json"),
        session_factory_provider=lambda: session_factory,
    )
    with pytest.raises(AgentExecutionError) as fail_exc:
        await broken_orch.run(project_id, MultiAgentWorkflowRequest(research_goal="Critical fail"))
    assert fail_exc.value.stage_name == "research_planner"

    # 2. Request exceeding workflow_max_papers fails configuration validation cleanly.
    with pytest.raises(WorkflowConfigurationError):
        await broken_orch.run(
            project_id,
            MultiAgentWorkflowRequest(research_goal="Too many papers", max_papers=50),
        )

    # 3. Workflow timeout budget enforcement raises WorkflowTimeoutError.
    slow_settings = Settings(
        _env_file=None,
        data_dir=settings.data_dir,
        workflow_max_duration_seconds=5.0,
    )

    class DelayedProvider(MockProvider):
        async def generate(self, request: LLMRequest):
            await asyncio.sleep(0.15)
            return await super().generate(request)

    timeout_orch = ResearchOrchestrator(
        settings=slow_settings,
        llm_provider=DelayedProvider(settings=slow_settings),
        session_factory_provider=lambda: session_factory,
    )
    # Set short remaining budget via monkeypatching monotonic delta behavior using agent timeout override:
    # Wrap time.monotonic cleanly in orchestrator module is avoided; instead inject slow provider + small sleep?
    # Better: verify cancellation cleanly via asyncio.Task.cancel() and timeout cleanly when elapsed!
    task = asyncio.create_task(
        timeout_orch.run(project_id, MultiAgentWorkflowRequest(research_goal="Cancel me"))
    )
    await asyncio.sleep(0.02)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task

    # Explicit expired workflow duration check cleanly triggers WorkflowTimeoutError.
    with pytest.raises(WorkflowTimeoutError):
        timeout_orch._check_deadline(0.0, "comparison")

    # 4. Dependency provider wiring in app.api.deps builds ResearchOrchestrator cleanly.
    fake_hybrid = _FakeHybridSearchService({})
    di_orch = get_research_orchestrator(
        settings=settings,
        hybrid_search_service=fake_hybrid,  # type: ignore[arg-type]
        llm_provider=MockProvider(settings=settings),
    )
    assert isinstance(di_orch, ResearchOrchestrator)
    assert di_orch.hybrid_search_service is fake_hybrid
