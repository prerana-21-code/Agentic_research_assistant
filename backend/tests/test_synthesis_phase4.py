"""Tests for Version 1.0 Phase 4: ResearchLLMGenerator, ResearchSynthesisService, and API routes."""

import asyncio
import json
from pathlib import Path

from fastapi.testclient import TestClient
import httpx
import pytest
from sqlalchemy import select
from sqlalchemy.orm import sessionmaker

from app.api.deps import get_research_synthesis_service
from app.core.config import Settings, get_settings
from app.core.exceptions import ResearchSynthesisError
from app.database.models import (
    Paper,
    PaperDocument,
    ResearchAnalysisRun,
    ResearchProject,
    SelectedPaper,
)
from app.database.session import configure_database, get_session_factory, init_db
from app.llm import MockProvider, OpenRouterProvider
from app.llm.base import BaseLLMProvider
from app.main import create_app
from app.schemas.llm import LLMRequest
from app.schemas.retrieval import HybridSearchHitResponse, HybridSearchRequest, HybridSearchResponse
from app.synthesis import (
    ResearchContextBuilder,
    ResearchEvidenceRetriever,
    ResearchLLMGenerator,
    ResearchSynthesisService,
)


class _ScriptedHybridSearch:
    """Offline HybridSearchService test double returning per-paper hits deterministically."""

    def __init__(self, hits_by_paper: dict[int, list[HybridSearchHitResponse]]) -> None:
        self.hits_by_paper = hits_by_paper

    async def hybrid_search(
        self,
        project_id: int,
        request: HybridSearchRequest,
    ) -> HybridSearchResponse:
        target_pids = request.paper_ids or list(self.hits_by_paper.keys())
        collected: list[HybridSearchHitResponse] = []
        for pid in target_pids:
            collected.extend(self.hits_by_paper.get(pid, []))
        if request.top_k is not None:
            collected = collected[: request.top_k]
        return HybridSearchResponse(
            project_id=project_id,
            query=request.query,
            candidate_top_k=request.candidate_top_k or 12,
            top_k=request.top_k or 16,
            rrf_k=request.rrf_k or 60,
            bm25_candidate_count=len(collected),
            semantic_candidate_count=len(collected),
            searched_paper_count=len(target_pids),
            total_results=len(collected),
            results=collected,
        )


def _setup_test_project(
    tmp_path: Path,
    paper_specs: list[dict],
    *,
    openrouter_api_key: str | None = None,
    llm_max_retries: int = 1,
    llm_timeout_seconds: float = 60.0,
    max_repair_attempts: int = 1,
) -> tuple[Settings, sessionmaker, int, dict[int, int]]:
    """Create isolated SQLite DB and selected project papers without touching dev DB."""
    settings = Settings(
        _env_file=None,
        data_dir=tmp_path / "data",
        openrouter_api_key=openrouter_api_key,  # type: ignore[arg-type]
        llm_provider="openrouter" if openrouter_api_key else "mock",
        llm_model="openrouter/free" if openrouter_api_key else "mock-research-llm",
        llm_max_retries=llm_max_retries,
        llm_timeout_seconds=llm_timeout_seconds,
        openrouter_reasoning_effort="low" if openrouter_api_key else None,
        research_synthesis_max_tokens=2400,
        research_synthesis_max_repair_attempts=max_repair_attempts,
    )
    init_db(database_url=settings.database_url)
    configure_database(settings.database_url)
    session_factory = get_session_factory()

    key_to_pid: dict[int, int] = {}
    with session_factory() as db:
        project = ResearchProject(
            name="Phase 4 Synthesis API Project",
            research_topic="Direct RAG Synthesis",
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
                publication_year=spec.get("year", 2024),
                venue=spec.get("venue", "ACL"),
                url=spec.get("url", "https://example.org/p"),
                source=spec.get("source", "openalex"),
            )
            db.add(paper)
            db.flush()
            key_to_pid[spec["key"]] = paper.id

            db.add(
                SelectedPaper(
                    project_id=project.id,
                    paper_id=paper.id,
                    is_selected=spec.get("is_selected", True),
                )
            )
            if spec.get("chunked", False):
                db.add(
                    PaperDocument(
                        paper_id=paper.id,
                        download_status="downloaded",
                        extraction_status="extracted",
                        cleaning_status="cleaned",
                        chunking_status="chunked",
                        chunks_file_path=f"processed/chunks/paper_{paper.id}.jsonl",
                        chunk_count=2,
                    )
                )

        db.commit()
        return settings, session_factory, project.id, key_to_pid


def _valid_synthesis_json(
    p1: int,
    p2: int,
    *,
    p2_abstract: bool = True,
    extra_bad_citation: bool = False,
) -> str:
    p2_source = f"PAPER-{p2}-ABS-1" if p2_abstract else f"PAPER-{p2}-S1"
    p2_cov = "abstract_only" if p2_abstract else "full_text"
    p1_findings = [
        {
            "statement": "Hybrid retrieval improved recall over standalone BM25.",
            "citations": [{"source_id": f"PAPER-{p1}-S1", "paper_id": p1}],
        }
    ]
    if extra_bad_citation:
        p1_findings.append(
            {
                "statement": "Hallucinated claim referencing non-existent source.",
                "citations": [{"source_id": f"PAPER-{p1}-S99", "paper_id": p1}],
            }
        )

    payload = {
        "executive_summary": "Combined evidence across the two selected papers highlights lexical-dense synergy.",
        "paper_analyses": [
            {
                "paper_id": p1,
                "evidence_coverage": "full_text",
                "objective_or_focus": "Evaluate BM25 + MiniLM hybrid search.",
                "methodology_summary": "Uses reciprocal rank fusion across chunked PDFs.",
                "datasets_and_domain": "Academic PDF chunks",
                "key_findings": p1_findings,
                "author_reported_limitations": [
                    {
                        "statement": "Sensitive to PDF extraction quality.",
                        "citations": [{"source_id": f"PAPER-{p1}-S1", "paper_id": p1}],
                    }
                ],
            },
            {
                "paper_id": p2,
                "evidence_coverage": p2_cov,
                "objective_or_focus": "Examine retrieval under domain shift.",
                "methodology_summary": "Evaluates out-of-domain terminology matching.",
                "datasets_and_domain": None,
                "key_findings": [
                    {
                        "statement": "Exact lexical terms remain crucial out-of-domain.",
                        "citations": [{"source_id": p2_source, "paper_id": p2}],
                    }
                ],
                "author_reported_limitations": [],
            },
        ],
        "methodology_comparison": {
            "overview": "Contrasts full-text RRF fusion with out-of-domain analysis.",
            "comparison_rows": [
                {
                    "paper_id": p1,
                    "approach_or_method": "BM25 + Semantic RRF",
                    "datasets_or_domain": "Academic PDF chunks",
                    "evaluation_metrics": "Recall@10",
                    "key_strengths": "Balances keyword and semantic matching",
                    "methodological_limitations": "Requires clean extraction",
                    "citations": [{"source_id": f"PAPER-{p1}-S1", "paper_id": p1}],
                }
            ],
            "key_differences": [
                {
                    "statement": "Paper 1 inspects full-text chunks whereas Paper 2 relies on limited coverage.",
                    "citations": [
                        {"source_id": f"PAPER-{p1}-S1", "paper_id": p1},
                        {"source_id": p2_source, "paper_id": p2},
                    ],
                }
            ],
        },
        "findings_comparison": {
            "overview": "Both papers agree on lexical complementarity.",
            "comparison_rows": [
                {
                    "theme": "Terminology Recall",
                    "agreement_level": "consistent",
                    "synthesis_summary": "Lexical signals help preserve technical terms.",
                    "paper_results": [
                        {
                            "paper_id": p1,
                            "reported_outcome": "Recall gains with RRF",
                            "reported_metrics": "Recall@10",
                            "citations": [{"source_id": f"PAPER-{p1}-S1", "paper_id": p1}],
                        },
                        {
                            "paper_id": p2,
                            "reported_outcome": "Out-of-domain lexical necessity",
                            "reported_metrics": None,
                            "citations": [{"source_id": p2_source, "paper_id": p2}],
                        },
                    ],
                    "citations": [
                        {"source_id": f"PAPER-{p1}-S1", "paper_id": p1},
                        {"source_id": p2_source, "paper_id": p2},
                    ],
                }
            ],
            "key_agreements": [
                {
                    "statement": "Lexical matching complements dense representations.",
                    "citations": [
                        {"source_id": f"PAPER-{p1}-S1", "paper_id": p1},
                        {"source_id": p2_source, "paper_id": p2},
                    ],
                }
            ],
            "key_disagreements": [],
        },
        "limitations": {
            "author_reported_limitations": [
                {
                    "statement": "Extraction artifacts degrade downstream retrieval.",
                    "citations": [{"source_id": f"PAPER-{p1}-S1", "paper_id": p1}],
                }
            ],
            "ai_interpretations": [
                {
                    "statement": "Uneven evidence depth limits fine-grained benchmark comparison.",
                    "related_paper_ids": [p1, p2],
                    "basis_citations": [{"source_id": p2_source, "paper_id": p2}],
                    "is_ai_interpretation": True,
                }
            ],
            "corpus_and_evidence_limitations": [
                "One selected paper relied on abstract-only evidence." if p2_abstract else "Small 2-paper corpus."
            ],
        },
        "potential_research_gaps": [
            {
                "gap_id": "GAP-1",
                "title": "OCR noise impact on cross-domain RRF",
                "description": "Assess RRF robustness under scanned document degradation.",
                "rationale": "Combines extraction sensitivity from Paper 1 and domain shift in Paper 2.",
                "related_paper_ids": [p1, p2],
                "supporting_citations": [
                    {"source_id": f"PAPER-{p1}-S1", "paper_id": p1},
                    {"source_id": p2_source, "paper_id": p2},
                ],
                "is_verified_finding": False,
                "verification_note": "Candidate research gap inferred from retrieved evidence; requires empirical validation.",
            }
        ],
        "literature_review": {
            "introduction_and_scope": "Reviews two selected studies on retrieval grounding.",
            "thematic_sections": [
                {
                    "heading": "Hybrid Grounding",
                    "narrative": "Combining BM25 and dense vectors mitigates isolated retrieval weaknesses.",
                    "citations": [
                        {"source_id": f"PAPER-{p1}-S1", "paper_id": p1},
                        {"source_id": p2_source, "paper_id": p2},
                    ],
                }
            ],
            "cross_paper_synthesis": "Evidence supports hybrid fusion while underscoring extraction quality.",
            "conclusion": "Additional full-text multi-domain studies are warranted.",
        },
    }
    return json.dumps(payload)


def _make_hybrid_hit(paper_id: int, text: str) -> HybridSearchHitResponse:
    return HybridSearchHitResponse(
        chunk_id=f"paper_{paper_id}_c0000_cafe1234",
        paper_id=paper_id,
        chunk_index=0,
        text=text,
        page_start=1,
        page_end=2,
        title=f"Paper {paper_id}",
        doi=f"10.1000/p{paper_id}",
        publication_year=2024,
        source="openalex",
        bm25_rank=1,
        bm25_score=3.1,
        semantic_rank=1,
        semantic_score=0.92,
        rrf_score=0.0328,
        rank=1,
    )


def test_synthesis_api_end_to_end_mock_provider_and_history_endpoints(tmp_path: Path) -> None:
    """POST/GET/LIST/DELETE research-analysis endpoints execute cleanly, hydrate metadata, and persist records."""
    settings, session_factory, project_id, id_map = _setup_test_project(
        tmp_path,
        [
            {
                "key": 1,
                "title": "Trusted Title One",
                "authors": ["Alice Author"],
                "doi": "10.1000/p1",
                "venue": "NeurIPS",
                "year": 2024,
                "chunked": True,
            },
            {
                "key": 2,
                "title": "Trusted Abstract Two",
                "authors": ["Bob Scientist"],
                "doi": "10.1000/p2",
                "venue": "SIGIR",
                "year": 2023,
                "chunked": False,
                "abstract": "Out-of-domain terminology challenges dense vectors alone.",
            },
        ],
    )
    p1, p2 = id_map[1], id_map[2]
    mock_llm = MockProvider(
        settings=settings,
        response_text=_valid_synthesis_json(p1, p2, p2_abstract=True),
    )
    service = ResearchSynthesisService(
        settings=settings,
        llm_provider=mock_llm,
        hybrid_search_service=_ScriptedHybridSearch({p1: [_make_hybrid_hit(p1, "Hybrid RRF chunk text.")]}),  # type: ignore[arg-type]
        session_factory_provider=lambda: session_factory,
    )

    app = create_app(settings_override=settings)
    app.dependency_overrides[get_settings] = lambda: settings
    app.dependency_overrides[get_research_synthesis_service] = lambda: service

    with TestClient(app) as client:
        resp = client.post(
            f"/api/v1/projects/{project_id}/research-analysis",
            json={
                "research_goal": "Compare hybrid retrieval and domain shift handling",
                "include_abstract_fallback": True,
            },
        )
        assert resp.status_code == 201
        body = resp.json()
        assert body["status"] == "completed"
        assert body["project_id"] == project_id
        analysis_id = body["analysis_id"]

        result = body["result"]
        assert result["citation_audit"]["all_citations_valid"] is True
        assert result["citation_audit"]["verified_claims"] is False
        assert f"PAPER-{p2}-ABS-1" in result["citation_audit"]["abstract_only_source_ids"]
        assert result["diagnostics"]["max_tokens_budget"] == 2400
        assert result["diagnostics"]["repair_attempts_used"] == 0

        synth = result["synthesis"]
        assert synth["paper_analyses"][0]["authors"] == ["Alice Author"]
        assert synth["paper_analyses"][0]["venue"] == "NeurIPS"
        assert synth["paper_analyses"][1]["evidence_coverage"] == "abstract_only"
        assert synth["paper_analyses"][1]["is_abstract_only"] is True
        assert synth["potential_research_gaps"][0]["is_verified_finding"] is False
        assert len(mock_llm.calls) == 1
        assert mock_llm.calls[0].max_tokens == 2400

        # Retrieve detail and project list
        get_resp = client.get(f"/api/v1/research-analyses/{analysis_id}")
        assert get_resp.status_code == 200
        assert get_resp.json()["result"]["synthesis"]["executive_summary"] == synth["executive_summary"]

        list_resp = client.get(f"/api/v1/projects/{project_id}/research-analyses")
        assert list_resp.status_code == 200
        assert list_resp.json()["total"] == 1
        assert list_resp.json()["items"][0]["id"] == analysis_id

        # Delete record and confirm 404 on refetch
        del_resp = client.delete(f"/api/v1/research-analyses/{analysis_id}")
        assert del_resp.status_code == 204
        assert client.get(f"/api/v1/research-analyses/{analysis_id}").status_code == 404

        # Unknown project returns 404
        assert (
            client.post(
                "/api/v1/projects/999999/research-analysis",
                json={"research_goal": "Missing project check"},
            ).status_code
            == 404
        )


def test_insufficient_evidence_short_circuits_without_llm_call(tmp_path: Path) -> None:
    """When selected papers lack chunks and abstract fallback is disabled, LLM is never called."""
    settings, session_factory, project_id, id_map = _setup_test_project(
        tmp_path,
        [
            {
                "key": 1,
                "title": "Unchunked Paper",
                "chunked": False,
                "abstract": "Present abstract unused when fallback disabled.",
            }
        ],
    )
    mock_llm = MockProvider(settings=settings, response_text='{"should": "never run"}')
    service = ResearchSynthesisService(
        settings=settings,
        llm_provider=mock_llm,
        hybrid_search_service=_ScriptedHybridSearch({}),  # type: ignore[arg-type]
        session_factory_provider=lambda: session_factory,
    )

    app = create_app(settings_override=settings)
    app.dependency_overrides[get_settings] = lambda: settings
    app.dependency_overrides[get_research_synthesis_service] = lambda: service

    with TestClient(app) as client:
        resp = client.post(
            f"/api/v1/projects/{project_id}/research-analysis",
            json={
                "research_goal": "Synthesize unavailable chunks",
                "include_abstract_fallback": False,
            },
        )
        assert resp.status_code == 201
        data = resp.json()
        assert data["status"] == "insufficient_evidence"
        assert data["result"]["synthesis"] is None
        assert len(mock_llm.calls) == 0

        fetched = client.get(f"/api/v1/research-analyses/{data['analysis_id']}")
        assert fetched.status_code == 200
        assert fetched.json()["status"] == "insufficient_evidence"


@pytest.mark.anyio
async def test_bounded_json_repair_success_exhaustion_and_citation_quarantine(
    tmp_path: Path,
) -> None:
    """Generator performs at most one bounded repair for malformed JSON/citations and quarantines final bad citations."""
    settings, session_factory, project_id, id_map = _setup_test_project(
        tmp_path,
        [
            {"key": 1, "title": "Paper One", "chunked": True},
            {"key": 2, "title": "Paper Two", "chunked": False, "abstract": "Paper 2 abstract evidence."},
        ],
        max_repair_attempts=1,
    )
    p1, p2 = id_map[1], id_map[2]
    retriever = ResearchEvidenceRetriever(
        settings=settings,
        hybrid_search_service=_ScriptedHybridSearch({p1: [_make_hybrid_hit(p1, "Evidence 1")]}),  # type: ignore[arg-type]
        session_factory_provider=lambda: session_factory,
    )
    bundle = await retriever.retrieve(
        project_id,
        research_goal="Verify repair logic",
        include_abstract_fallback=True,
    )
    prepared = ResearchContextBuilder(settings=settings).build(bundle)

    # 1. Malformed JSON on call 1 -> recovers valid JSON on bounded repair attempt 1
    state_repair = {"calls": 0}

    def repair_factory(_req: LLMRequest, _model: str) -> str:
        state_repair["calls"] += 1
        if state_repair["calls"] == 1:
            return '{"executive_summary": "Truncated output without closing'
        return _valid_synthesis_json(p1, p2, p2_abstract=True)

    provider_repair = MockProvider(settings=settings, response_factory=repair_factory)
    gen_repair = ResearchLLMGenerator(llm_provider=provider_repair, settings=settings)
    pkg = await gen_repair.generate(bundle, prepared)
    assert len(provider_repair.calls) == 2
    assert pkg.repair_attempts_used == 1
    assert pkg.outcome.citation_audit.all_citations_valid is True

    # 2. Repeated malformed JSON exhausts repair budget cleanly (2 total calls -> 502)
    always_broken = MockProvider(settings=settings, response_text="Not valid JSON at all")
    gen_broken = ResearchLLMGenerator(llm_provider=always_broken, settings=settings)
    with pytest.raises(ResearchSynthesisError, match="after 1 repair attempt") as broken_exc:
        await gen_broken.generate(bundle, prepared)
    assert broken_exc.value.status_code == 502
    assert len(always_broken.calls) == 2

    # 3. Unknown citation on attempt 1 triggers repair; if repaired output still keeps one bad
    #    citation alongside valid ones, invalid claim is quarantined with warnings instead of trusted.
    partial_bad = _valid_synthesis_json(p1, p2, p2_abstract=True, extra_bad_citation=True)
    provider_quarantine = MockProvider(settings=settings, response_text=partial_bad)
    gen_quarantine = ResearchLLMGenerator(llm_provider=provider_quarantine, settings=settings)
    pkg_q = await gen_quarantine.generate(bundle, prepared)
    assert len(provider_quarantine.calls) == 2
    assert pkg_q.repair_attempts_used == 1
    assert pkg_q.outcome.citation_audit.all_citations_valid is False
    assert f"PAPER-{p1}-S99" in pkg_q.outcome.citation_audit.unknown_source_ids
    assert any("excluded ungrounded statement" in w for w in pkg_q.outcome.warnings)


def test_openrouter_failure_and_timeout_persist_single_sanitized_failed_run(
    tmp_path: Path,
) -> None:
    """OpenRouter failure (empty/401) and timeout return 502/504 cleanly and persist one scrubbed failed row."""
    secret = "sk-or-v1-phase4-secret-token-777"
    settings, session_factory, project_id, id_map = _setup_test_project(
        tmp_path,
        [{"key": 1, "title": "Paper One", "chunked": True}],
        openrouter_api_key=secret,
        llm_max_retries=1,
    )
    p1 = id_map[1]

    # 1. OpenRouter empty generation with reasoning tokens -> HTTP 502, zero reasoning leak, 1 failed DB row
    def openrouter_empty_handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "model": "openrouter/free",
                "choices": [
                    {
                        "finish_reason": "length",
                        "message": {
                            "role": "assistant",
                            "content": None,
                            "reasoning": f"SECRET REASONING SCRATCHPAD {secret}",
                        },
                    }
                ],
                "usage": {
                    "prompt_tokens": 100,
                    "completion_tokens": 2400,
                    "total_tokens": 2500,
                    "completion_tokens_details": {"reasoning_tokens": 2400},
                },
            },
        )

    async def no_sleep(_s: float) -> None:
        return None

    openrouter_provider = OpenRouterProvider(
        settings=settings,
        transport=httpx.MockTransport(openrouter_empty_handler),
        sleep_fn=no_sleep,
    )
    service_or = ResearchSynthesisService(
        settings=settings,
        llm_provider=openrouter_provider,
        hybrid_search_service=_ScriptedHybridSearch({p1: [_make_hybrid_hit(p1, "Evidence chunk")]}),  # type: ignore[arg-type]
        session_factory_provider=lambda: session_factory,
    )
    app = create_app(settings_override=settings)
    app.dependency_overrides[get_settings] = lambda: settings
    app.dependency_overrides[get_research_synthesis_service] = lambda: service_or

    with TestClient(app) as client:
        fail_resp = client.post(
            f"/api/v1/projects/{project_id}/research-analysis",
            json={"research_goal": "Test OpenRouter exhaustion"},
        )
        assert fail_resp.status_code == 502
        detail = fail_resp.json()["detail"]
        assert secret not in detail
        assert "SECRET REASONING SCRATCHPAD" not in detail
        assert "reasoning_tokens=2400/2400" in detail

    with session_factory() as db:
        rows = list(db.scalars(select(ResearchAnalysisRun)).all())
        assert len(rows) == 1
        assert rows[0].status == "failed"
        assert rows[0].provider == "openrouter"
        assert rows[0].model == "openrouter/free"
        assert secret not in (rows[0].error_message or "")

    # 2. Timeout -> HTTP 504 and persists second single failed audit record
    class _SlowProvider(BaseLLMProvider):
        @property
        def provider_name(self) -> str:
            return "openrouter"

        @property
        def default_model(self) -> str:
            return "openrouter/free"

        async def generate(self, request: LLMRequest):  # type: ignore[override]
            await asyncio.sleep(0.35)
            return request

    timeout_settings = settings.model_copy(update={"research_synthesis_max_duration_seconds": 0.12})
    object.__setattr__(timeout_settings, "research_synthesis_max_duration_seconds", 0.12)
    service_slow = ResearchSynthesisService(
        settings=timeout_settings,
        llm_provider=_SlowProvider(settings=timeout_settings),
        hybrid_search_service=_ScriptedHybridSearch({p1: [_make_hybrid_hit(p1, "Evidence chunk")]}),  # type: ignore[arg-type]
        session_factory_provider=lambda: session_factory,
    )
    app.dependency_overrides[get_settings] = lambda: timeout_settings
    app.dependency_overrides[get_research_synthesis_service] = lambda: service_slow

    with TestClient(app) as client:
        timeout_resp = client.post(
            f"/api/v1/projects/{project_id}/research-analysis",
            json={"research_goal": "Test timeout"},
        )
        assert timeout_resp.status_code == 504
        assert "timed out" in timeout_resp.json()["detail"]

    with session_factory() as db:
        rows = list(db.scalars(select(ResearchAnalysisRun).order_by(ResearchAnalysisRun.id)).all())
        assert len(rows) == 2
        assert rows[1].status == "failed"
        assert "timed out" in (rows[1].error_message or "")
        assert rows[1].diagnostics_json is not None
        assert rows[1].diagnostics_json["failed_stage"] == "initial_generation"


@pytest.mark.anyio
async def test_retry_recovery_cumulative_beyond_single_attempt_timeout_and_attempt_diagnostics(
    tmp_path: Path,
) -> None:
    """Retry recovers cleanly even when cumulative duration exceeds per-attempt timeout, and preserves routed diagnostics."""
    settings, session_factory, project_id, id_map = _setup_test_project(
        tmp_path,
        [
            {"key": 1, "title": "Paper One", "chunked": True},
            {"key": 2, "title": "Paper Two", "chunked": False, "abstract": "Paper 2 abstract."},
        ],
        openrouter_api_key="sk-or-v1-retry-test-0001",
        llm_max_retries=2,
        llm_timeout_seconds=1.0,
    )
    object.__setattr__(settings, "llm_timeout_seconds", 0.06)
    object.__setattr__(settings, "research_synthesis_max_duration_seconds", 5.0)
    p1, p2 = id_map[1], id_map[2]

    call_count = {"n": 0}

    def retry_then_succeed_handler(_request: httpx.Request) -> httpx.Response:
        call_count["n"] += 1
        if call_count["n"] == 1:
            return httpx.Response(
                503,
                json={"error": {"code": 503, "message": "Temporary upstream overload"}},
            )
        if call_count["n"] == 2:
            return httpx.Response(
                200,
                json={
                    "model": "qwen/qwen3-coder:free",
                    "choices": [
                        {
                            "finish_reason": "length",
                            "message": {"role": "assistant", "content": None},
                        }
                    ],
                    "usage": {
                        "prompt_tokens": 200,
                        "completion_tokens": 50,
                        "total_tokens": 250,
                        "completion_tokens_details": {"reasoning_tokens": 50},
                    },
                },
            )
        return httpx.Response(
            200,
            json={
                "model": "qwen/qwen3-coder:free",
                "choices": [
                    {
                        "finish_reason": "stop",
                        "message": {
                            "role": "assistant",
                            "content": _valid_synthesis_json(p1, p2, p2_abstract=True),
                        },
                    }
                ],
                "usage": {
                    "prompt_tokens": 450,
                    "completion_tokens": 350,
                    "total_tokens": 800,
                    "completion_tokens_details": {"reasoning_tokens": 90},
                },
            },
        )

    async def small_delay(_s: float) -> None:
        # Exceed single-attempt 0.06s timeout cumulatively across retries to prove no conflicting outer 0.06s cut-off.
        await asyncio.sleep(0.04)

    provider = OpenRouterProvider(
        settings=settings,
        transport=httpx.MockTransport(retry_then_succeed_handler),
        sleep_fn=small_delay,
    )
    service = ResearchSynthesisService(
        settings=settings,
        llm_provider=provider,
        hybrid_search_service=_ScriptedHybridSearch({p1: [_make_hybrid_hit(p1, "Chunk 1")]}),  # type: ignore[arg-type]
        session_factory_provider=lambda: session_factory,
    )
    resp = await service.execute_analysis(
        project_id,
        request=__import__("app.synthesis.schemas", fromlist=["ResearchAnalysisRequest"]).ResearchAnalysisRequest(
            research_goal="Verify retry recovery and diagnostics",
            include_abstract_fallback=True,
        ),
    )

    assert resp.status == "completed"
    diag = resp.result.diagnostics
    assert diag.routed_model == "qwen/qwen3-coder:free"
    assert diag.http_attempts == 3
    assert len(diag.attempts) == 3
    assert [a.http_status for a in diag.attempts] == [503, 200, 200]
    assert diag.attempts[1].finish_reason == "length"
    assert diag.attempts[1].reasoning_tokens == 50
    assert diag.finish_reason == "stop"
    assert diag.usage is not None
    assert diag.usage.reasoning_tokens == 90


def test_http_429_and_503_and_repair_timeout_preserve_partial_diagnostics_and_single_row(
    tmp_path: Path,
) -> None:
    """HTTP 429/503 and timeout during repair persist accurate partial diagnostics without duplicate DB rows."""
    secret = "sk-or-v1-phase-fix-secret-888"
    settings, session_factory, project_id, id_map = _setup_test_project(
        tmp_path,
        [{"key": 1, "title": "Paper One", "chunked": True}],
        openrouter_api_key=secret,
        llm_max_retries=0,
        max_repair_attempts=1,
    )
    p1 = id_map[1]

    # 1. HTTP 429 and HTTP 503 surface exact status codes & sanitized attempt diagnostics
    for status_code, body in (
        (429, {"error": {"code": 429, "message": f"Rate limit hit with Bearer {secret}"}}),
        (503, {"error": {"code": "no_endpoints", "message": "No endpoints found for model"}}),
    ):
        or_provider = OpenRouterProvider(
            settings=settings,
            transport=httpx.MockTransport(lambda _req, sc=status_code, b=body: httpx.Response(sc, json=b)),
            sleep_fn=lambda _s: asyncio.sleep(0),
        )
        svc = ResearchSynthesisService(
            settings=settings,
            llm_provider=or_provider,
            hybrid_search_service=_ScriptedHybridSearch({p1: [_make_hybrid_hit(p1, "Evidence chunk")]}),  # type: ignore[arg-type]
            session_factory_provider=lambda: session_factory,
        )
        app = create_app(settings_override=settings)
        app.dependency_overrides[get_settings] = lambda: settings
        app.dependency_overrides[get_research_synthesis_service] = lambda svc=svc: svc
        with TestClient(app) as client:
            r = client.post(
                f"/api/v1/projects/{project_id}/research-analysis",
                json={"research_goal": f"Trigger {status_code}"},
            )
            assert r.status_code == status_code
            assert secret not in r.json()["detail"]

    # Confirm rotating log file created cleanly under data/logs without secrets
    log_file = settings.logs_dir / "backend.log"
    assert log_file.is_file()
    assert secret not in log_file.read_text(encoding="utf-8")

    # 2. Timeout during repair preserves partial initial usage, repair_attempts_used=1, and failed_stage='json_repair'
    repair_timeout_settings = settings.model_copy(update={"research_synthesis_max_duration_seconds": 0.12})
    object.__setattr__(repair_timeout_settings, "research_synthesis_max_duration_seconds", 0.12)

    class _InitialMalformedThenSlowRepairProvider(BaseLLMProvider):
        def __init__(self, s: Settings) -> None:
            super().__init__(settings=s)
            self.calls = 0

        @property
        def provider_name(self) -> str:
            return "openrouter"

        @property
        def default_model(self) -> str:
            return "openrouter/free"

        async def generate(self, request: LLMRequest):  # type: ignore[override]
            from app.schemas.llm import LLMResponse, LLMUsage

            self.calls += 1
            if self.calls == 1:
                return LLMResponse(
                    text='{"executive_summary": "Broken malformed JSON',
                    provider="openrouter",
                    model="meta-llama/llama-3.3-70b-instruct:free",
                    is_mock=False,
                    finish_reason="length",
                    usage=LLMUsage(prompt_tokens=320, completion_tokens=180, total_tokens=500, reasoning_tokens=40),
                )
            await asyncio.sleep(0.3)
            return LLMResponse(text="{}", provider="openrouter", model="openrouter/free", is_mock=False)

    svc_repair_timeout = ResearchSynthesisService(
        settings=repair_timeout_settings,
        llm_provider=_InitialMalformedThenSlowRepairProvider(repair_timeout_settings),
        hybrid_search_service=_ScriptedHybridSearch({p1: [_make_hybrid_hit(p1, "Evidence chunk")]}),  # type: ignore[arg-type]
        session_factory_provider=lambda: session_factory,
    )
    app_repair = create_app(settings_override=repair_timeout_settings)
    app_repair.dependency_overrides[get_settings] = lambda: repair_timeout_settings
    app_repair.dependency_overrides[get_research_synthesis_service] = lambda: svc_repair_timeout

    with TestClient(app_repair) as client:
        timeout_repair_resp = client.post(
            f"/api/v1/projects/{project_id}/research-analysis",
            json={"research_goal": "Repair timeout diagnostic check"},
        )
        assert timeout_repair_resp.status_code == 504

    with session_factory() as db:
        rows = list(db.scalars(select(ResearchAnalysisRun).order_by(ResearchAnalysisRun.id)).all())
        # Exactly 3 failed rows total (429, 503, repair timeout) — no duplicates
        assert len(rows) == 3
        repair_row = rows[-1]
        assert repair_row.status == "failed"
        assert repair_row.model == "meta-llama/llama-3.3-70b-instruct:free"
        diag = repair_row.diagnostics_json
        assert diag is not None
        assert diag["repair_attempts_used"] == 1
        assert diag["failed_stage"] == "repair_generation"
        assert diag["finish_reason"] == "length"
        assert diag["usage"]["prompt_tokens"] == 320
        assert diag["usage"]["completion_tokens"] == 180
        assert diag["usage"]["reasoning_tokens"] == 40
        assert len(diag["attempts"]) >= 1
        assert secret not in json.dumps(diag)


@pytest.mark.anyio
async def test_compact_prompt_and_truncation_repair_telemetry_separation(tmp_path: Path) -> None:
    """Verify compact v1.0 prompt rules, truncation repair instructions, and per-attempt diagnostics."""
    from app.synthesis import ResearchPromptBuilder

    settings, session_factory, project_id, id_map = _setup_test_project(
        tmp_path,
        [
            {"key": 1, "title": "Paper One", "chunked": True},
            {"key": 2, "title": "Paper Two", "chunked": False, "abstract": "BM25 improves lexical recall."},
        ],
        openrouter_api_key="sk-or-v1-truncation-test-999",
        llm_max_retries=2,
        max_repair_attempts=1,
    )
    p1, p2 = id_map[1], id_map[2]

    retriever = ResearchEvidenceRetriever(
        settings=settings,
        hybrid_search_service=_ScriptedHybridSearch({p1: [_make_hybrid_hit(p1, "Hybrid RRF outperforms standalone search.")]}),  # type: ignore[arg-type]
        session_factory_provider=lambda: session_factory,
    )
    retrieval = await retriever.retrieve(
        project_id,
        research_goal="Compare hybrid retrieval methods",
        include_abstract_fallback=True,
    )
    context_pkg = ResearchContextBuilder(settings=settings).build(retrieval)
    llm_req, prompt_ver = ResearchPromptBuilder(settings=settings).build_request(retrieval, context_pkg)

    # 1. Verify compact synthesis-v1.0 prompt retains all 7 sections and concise bounds
    assert prompt_ver == "synthesis-v1.0"
    sys_txt = llm_req.system_instruction or ""
    usr_txt = llm_req.prompt
    for section_key in (
        "executive_summary",
        "paper_analyses",
        "methodology_comparison",
        "findings_comparison",
        "limitations",
        "potential_research_gaps",
        "literature_review",
    ):
        assert section_key in sys_txt
        assert section_key in usr_txt
    assert "<=70w" in sys_txt
    assert "is_verified_finding" in sys_txt
    assert "author_reported_limitations" in sys_txt
    assert "ai_interpretations" in sys_txt
    assert "abstract_only" in sys_txt

    # 2. Simulate empty response -> truncated JSON (finish_reason=length) -> compact repair recovery
    captured_requests: list[dict[str, object]] = []
    truncated_partial = '{"executive_summary": "Hybrid RRF balances semantic and lexical retrieval", "paper_analyses": [{"paper_id": '
    valid_repaired = _valid_synthesis_json(p1, p2, p2_abstract=True)

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        captured_requests.append(body)
        idx = len(captured_requests)
        if idx == 1:
            return httpx.Response(
                200,
                json={
                    "model": "nvidia/empty-attempt:free",
                    "choices": [{"finish_reason": "length", "message": {"role": "assistant", "content": None}}],
                    "usage": {
                        "prompt_tokens": 500,
                        "completion_tokens": 2400,
                        "total_tokens": 2900,
                        "completion_tokens_details": {"reasoning_tokens": 2400},
                    },
                },
            )
        if idx == 2:
            return httpx.Response(
                200,
                json={
                    "model": "nvidia/truncated-attempt:free",
                    "choices": [
                        {
                            "finish_reason": "length",
                            "message": {"role": "assistant", "content": truncated_partial},
                        }
                    ],
                    "usage": {
                        "prompt_tokens": 500,
                        "completion_tokens": 2400,
                        "total_tokens": 2900,
                        "completion_tokens_details": {"reasoning_tokens": 1400},
                    },
                },
            )
        return httpx.Response(
            200,
            json={
                "model": "qwen/repaired-attempt:free",
                "choices": [
                    {
                        "finish_reason": "stop",
                        "message": {"role": "assistant", "content": valid_repaired},
                    }
                ],
                "usage": {
                    "prompt_tokens": 620,
                    "completion_tokens": 880,
                    "total_tokens": 1500,
                    "completion_tokens_details": {"reasoning_tokens": 60},
                },
            },
        )

    provider = OpenRouterProvider(
        settings=settings,
        transport=httpx.MockTransport(handler),
        sleep_fn=lambda _s: asyncio.sleep(0),
    )
    service = ResearchSynthesisService(
        settings=settings,
        llm_provider=provider,
        hybrid_search_service=_ScriptedHybridSearch({p1: [_make_hybrid_hit(p1, "Hybrid RRF outperforms standalone search.")]}),  # type: ignore[arg-type]
        session_factory_provider=lambda: session_factory,
    )
    resp = await service.execute_analysis(
        project_id,
        request=__import__("app.synthesis.schemas", fromlist=["ResearchAnalysisRequest"]).ResearchAnalysisRequest(
            research_goal="Compare hybrid retrieval methods",
            include_abstract_fallback=True,
        ),
    )

    assert resp.status == "completed"
    assert resp.result is not None
    assert resp.result.synthesis is not None
    assert all(g.is_verified_finding is False for g in resp.result.synthesis.potential_research_gaps)
    diag = resp.result.diagnostics
    assert diag.repair_attempts_used == 1
    assert diag.routed_model == "qwen/repaired-attempt:free"
    assert len(diag.attempts) == 3

    # Distinct per-attempt telemetry distinguishes empty (0 chars), partial truncated (>0 chars), and repaired
    assert diag.attempts[0].phase == "initial"
    assert diag.attempts[0].output_chars == 0
    assert diag.attempts[0].returned_model == "nvidia/empty-attempt:free"
    assert diag.attempts[0].reasoning_tokens == 2400

    assert diag.attempts[1].phase == "initial"
    assert diag.attempts[1].output_chars == len(truncated_partial)
    assert diag.attempts[1].finish_reason == "length"
    assert diag.attempts[1].returned_model == "nvidia/truncated-attempt:free"
    assert diag.attempts[1].reasoning_tokens == 1400

    assert diag.attempts[2].phase == "repair"
    assert diag.attempts[2].output_chars == len(valid_repaired)
    assert diag.attempts[2].finish_reason == "stop"
    assert diag.attempts[2].returned_model == "qwen/repaired-attempt:free"
    assert diag.attempts[2].completion_tokens == 880
    assert diag.attempts[2].reasoning_tokens == 60

    # Repair prompt was truncation-aware and concise (no duplicated full context dump)
    repair_user_prompt = captured_requests[2]["messages"][1]["content"]  # type: ignore[index]
    assert "TRUNCATED" in repair_user_prompt
    assert "finish_reason=length" in repair_user_prompt
    assert f"PAPER-{p1}-S1" in repair_user_prompt
    assert f"PAPER-{p2}-ABS-1" in repair_user_prompt
    assert "NEVER invent" in repair_user_prompt
    assert "<RETRIEVED_EVIDENCE>" not in repair_user_prompt

    # 3. Exhausted truncation after 1 repair raises clear ResearchSynthesisError without fabricated output
    always_truncated_provider = OpenRouterProvider(
        settings=settings,
        transport=httpx.MockTransport(
            lambda _req: httpx.Response(
                200,
                json={
                    "model": "nvidia/still-truncated:free",
                    "choices": [
                        {
                            "finish_reason": "length",
                            "message": {"role": "assistant", "content": truncated_partial},
                        }
                    ],
                    "usage": {"prompt_tokens": 500, "completion_tokens": 2400, "total_tokens": 2900},
                },
            )
        ),
        sleep_fn=lambda _s: asyncio.sleep(0),
    )
    failing_service = ResearchSynthesisService(
        settings=settings,
        llm_provider=always_truncated_provider,
        hybrid_search_service=_ScriptedHybridSearch({p1: [_make_hybrid_hit(p1, "Hybrid RRF outperforms standalone search.")]}),  # type: ignore[arg-type]
        session_factory_provider=lambda: session_factory,
    )
    with pytest.raises(ResearchSynthesisError, match="after 1 repair attempt"):
        await failing_service.execute_analysis(
            project_id,
            request=__import__("app.synthesis.schemas", fromlist=["ResearchAnalysisRequest"]).ResearchAnalysisRequest(
                research_goal="Exhaust truncation repair",
                include_abstract_fallback=True,
            ),
        )


