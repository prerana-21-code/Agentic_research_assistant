"""Offline unit tests for the isolated NVIDIA V1.0 synthesis benchmark runner."""

import importlib.util
import json
from pathlib import Path
import sys
from typing import Any

import httpx
import pytest
from sqlalchemy import select
from sqlalchemy.orm import sessionmaker

from app.core.config import Settings
from app.database.models import (
    Paper,
    PaperDocument,
    ResearchAnalysisRun,
    ResearchProject,
    SelectedPaper,
)
from app.database.session import configure_database, get_session_factory, init_db
from app.schemas.retrieval import (
    HybridSearchHitResponse,
    HybridSearchRequest,
    HybridSearchResponse,
)

_SCRIPT_PATH = (
    Path(__file__).resolve().parents[1] / "scripts" / "nvidia_synthesis_benchmark.py"
)
_SPEC = importlib.util.spec_from_file_location("nvidia_synthesis_benchmark", _SCRIPT_PATH)
assert _SPEC is not None and _SPEC.loader is not None
_MOD = importlib.util.module_from_spec(_SPEC)
sys.modules[_SPEC.name] = _MOD
_SPEC.loader.exec_module(_MOD)

NvidiaBenchmarkSettings = _MOD.NvidiaBenchmarkSettings
run_nvidia_synthesis_benchmark = _MOD.run_nvidia_synthesis_benchmark


class _ScriptedHybridSearch:
    """Deterministic offline HybridSearchService stub per selected paper."""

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


def _make_hybrid_hit(paper_id: int, text: str, chunk_idx: int = 0) -> HybridSearchHitResponse:
    return HybridSearchHitResponse(
        rank=chunk_idx + 1,
        chunk_id=f"paper:{paper_id}:c{chunk_idx}",
        paper_id=paper_id,
        chunk_index=chunk_idx,
        text=text,
        page_start=1,
        page_end=2,
        bm25_rank=1,
        bm25_score=3.2,
        semantic_rank=1,
        semantic_score=0.84,
        rrf_score=0.032,
        sources=["bm25", "semantic"],
        title=f"Paper {paper_id}",
        doi=f"10.1000/test.{paper_id}",
        publication_year=2022,
    )


def _setup_isolated_benchmark_db(
    tmp_path: Path,
    *,
    with_baseline_run: bool = True,
) -> tuple[Settings, sessionmaker, int, int, int]:
    settings = Settings(
        _env_file=None,
        data_dir=tmp_path / "data",
        llm_provider="openrouter",
        llm_model="openrouter/free",
        openrouter_api_key="sk-or-v1-keep-intact-0001",  # type: ignore[arg-type]
        openrouter_reasoning_effort="minimal",
        research_synthesis_max_tokens=2400,
    )
    init_db(database_url=settings.database_url)
    configure_database(settings.database_url)
    session_factory = get_session_factory()

    with session_factory() as db:
        project = ResearchProject(
            name="Benchmark Project",
            research_topic="ML, DL, and Causality",
        )
        db.add(project)
        db.flush()

        p91 = Paper(
            title="Machine learning and deep learning",
            normalized_title="machine learning and deep learning",
            authors=["Christian Janiesch", "Patrick Zschech", "Kai Heinrich"],
            abstract="Overview of shallow and deep machine learning.",
            doi="10.1007/s12525-021-00475-2",
            publication_year=2021,
            venue="Electronic Markets",
            url="https://example.org/91",
            source="openalex",
        )
        p99 = Paper(
            title="Causality for Machine Learning",
            normalized_title="causality for machine learning",
            authors=["Bernhard Scholkopf"],
            abstract="Causal inference bridges i.i.d. limitations in ML.",
            doi="10.1145/3501714.3501755",
            publication_year=2022,
            venue="ACM eBooks",
            url="https://example.org/99",
            source="openalex",
        )
        db.add_all([p91, p99])
        db.flush()

        for paper in (p91, p99):
            db.add(SelectedPaper(project_id=project.id, paper_id=paper.id, is_selected=True))
            db.add(
                PaperDocument(
                    paper_id=paper.id,
                    download_status="downloaded",
                    extraction_status="extracted",
                    cleaning_status="cleaned",
                    chunking_status="chunked",
                    chunks_file_path=f"processed/chunks/paper_{paper.id}.jsonl",
                    chunk_count=3,
                )
            )

        if with_baseline_run:
            baseline_run = ResearchAnalysisRun(
                id=5,
                project_id=project.id,
                status="completed",
                research_goal="Compare ML, DL, and causality",
                provider="openrouter",
                model="meta/muse-ember-1.1:free",
                is_mock=False,
                selected_paper_count=2,
                analyzed_paper_count=2,
                include_abstract_fallback=False,
                diagnostics_json={
                    "routed_model": "meta/muse-ember-1.1:free",
                    "finish_reason": "stop",
                    "repair_attempts_used": 0,
                    "duration_ms": 38594.0,
                    "usage": {
                        "prompt_tokens": 4443,
                        "completion_tokens": 2203,
                        "total_tokens": 6646,
                        "reasoning_tokens": 88,
                    },
                    "attempts": [{"output_chars": 10491}],
                },
                result_json={
                    "citation_audit": {
                        "all_citations_valid": True,
                        "citations_grounded": True,
                        "cited_source_ids": [f"PAPER-{p91.id}-S1", f"PAPER-{p99.id}-S1"],
                    },
                    "synthesis": {
                        "executive_summary": "Baseline synthesis summary.",
                        "paper_analyses": [{}, {}],
                        "methodology_comparison": {"comparison_rows": [{}, {}]},
                        "findings_comparison": {"comparison_rows": [{}]},
                        "limitations": {
                            "author_reported_limitations": [{}, {}],
                            "ai_interpretations": [{}],
                            "corpus_and_evidence_limitations": ["chunk subset"],
                        },
                        "potential_research_gaps": [{}, {}],
                        "literature_review": {"thematic_sections": [{}, {}]},
                    },
                },
            )
            db.add(baseline_run)

        db.commit()
        return settings, session_factory, project.id, p91.id, p99.id


def _valid_synthesis_json(p1: int, p2: int, *, unknown_cite: bool = False) -> str:
    bad_or_good_sid = f"PAPER-{p1}-S99" if unknown_cite else f"PAPER-{p1}-S1"
    return json.dumps(
        {
            "executive_summary": "Paper 1 contrasts shallow and deep ML while Paper 2 frames causality for domain shift.",
            "paper_analyses": [
                {
                    "paper_id": p1,
                    "evidence_coverage": "full_text",
                    "objective_or_focus": "Explain ML, shallow models, and deep learning.",
                    "methodology_summary": "Conceptual survey and comparative taxonomy.",
                    "datasets_and_domain": "Electronic markets",
                    "key_findings": [
                        {
                            "statement": "Deep learning reduces manual feature engineering over shallow ML.",
                            "citations": [{"source_id": bad_or_good_sid, "paper_id": p1}],
                        }
                    ],
                    "author_reported_limitations": [
                        {
                            "statement": "Deep neural models remain difficult to interpret.",
                            "citations": [{"source_id": f"PAPER-{p1}-S1", "paper_id": p1}],
                        }
                    ],
                },
                {
                    "paper_id": p2,
                    "evidence_coverage": "full_text",
                    "objective_or_focus": "Link causal reasoning with machine learning generalization.",
                    "methodology_summary": "Conceptual analysis of structural causal models and interventions.",
                    "datasets_and_domain": "Machine learning theory",
                    "key_findings": [
                        {
                            "statement": "Statistical ML assumes i.i.d. data and fails under interventions.",
                            "citations": [{"source_id": f"PAPER-{p2}-S1", "paper_id": p2}],
                        }
                    ],
                    "author_reported_limitations": [
                        {
                            "statement": "Causal structure learning from observational data remains challenging.",
                            "citations": [{"source_id": f"PAPER-{p2}-S1", "paper_id": p2}],
                        }
                    ],
                },
            ],
            "methodology_comparison": {
                "overview": "Both works are conceptual syntheses rather than empirical benchmarks.",
                "comparison_rows": [
                    {
                        "paper_id": p1,
                        "approach_or_method": "Analytical taxonomy",
                        "datasets_or_domain": "Business & markets",
                        "evaluation_metrics": None,
                        "key_strengths": "Clear hierarchy from AI to deep learning.",
                        "methodological_limitations": "No new empirical benchmarks reported.",
                        "citations": [{"source_id": f"PAPER-{p1}-S1", "paper_id": p1}],
                    },
                    {
                        "paper_id": p2,
                        "approach_or_method": "Structural causal framing",
                        "datasets_or_domain": "General ML",
                        "evaluation_metrics": None,
                        "key_strengths": "Connects graphical causality with invariant learning.",
                        "methodological_limitations": "Conceptual scope without benchmark tables.",
                        "citations": [{"source_id": f"PAPER-{p2}-S1", "paper_id": p2}],
                    },
                ],
                "key_differences": [
                    {
                        "statement": "Paper 1 details predictive architectures whereas Paper 2 emphasizes causal interventions.",
                        "citations": [
                            {"source_id": f"PAPER-{p1}-S1", "paper_id": p1},
                            {"source_id": f"PAPER-{p2}-S1", "paper_id": p2},
                        ],
                    }
                ],
            },
            "findings_comparison": {
                "overview": "Predictive scalability complements causal generalization.",
                "comparison_rows": [
                    {
                        "theme": "Generalization vs representation learning",
                        "agreement_level": "consistent",
                        "synthesis_summary": "Deep representation capacity alone does not solve distribution shift.",
                        "paper_results": [
                            {
                                "paper_id": p1,
                                "reported_outcome": "Deep architectures excel at representation extraction.",
                                "reported_metrics": None,
                                "citations": [{"source_id": f"PAPER-{p1}-S1", "paper_id": p1}],
                            },
                            {
                                "paper_id": p2,
                                "reported_outcome": "Causal mechanisms improve out-of-distribution transfer.",
                                "reported_metrics": None,
                                "citations": [{"source_id": f"PAPER-{p2}-S1", "paper_id": p2}],
                            },
                        ],
                        "citations": [
                            {"source_id": f"PAPER-{p1}-S1", "paper_id": p1},
                            {"source_id": f"PAPER-{p2}-S1", "paper_id": p2},
                        ],
                    }
                ],
                "key_agreements": [
                    {
                        "statement": "Both acknowledge interpretability and transfer challenges.",
                        "citations": [
                            {"source_id": f"PAPER-{p1}-S1", "paper_id": p1},
                            {"source_id": f"PAPER-{p2}-S1", "paper_id": p2},
                        ],
                    }
                ],
                "key_disagreements": [],
            },
            "limitations": {
                "author_reported_limitations": [
                    {
                        "statement": "Deep learning models lack straightforward interpretability.",
                        "citations": [{"source_id": f"PAPER-{p1}-S1", "paper_id": p1}],
                    }
                ],
                "ai_interpretations": [
                    {
                        "statement": "Neither paper includes shared empirical benchmarks across causal and deep models.",
                        "related_paper_ids": [p1, p2],
                        "basis_citations": [
                            {"source_id": f"PAPER-{p1}-S1", "paper_id": p1},
                            {"source_id": f"PAPER-{p2}-S1", "paper_id": p2},
                        ],
                        "is_ai_interpretation": True,
                    }
                ],
                "corpus_and_evidence_limitations": ["Assessment relies on retrieved full-text chunks."],
            },
            "potential_research_gaps": [
                {
                    "gap_id": "GAP-1",
                    "title": "Causal benchmarks for deep learning",
                    "description": "Evaluate causal regularization inside deep architectures under domain shift.",
                    "rationale": "Combines deep feature learning from Paper 1 with causal invariance from Paper 2.",
                    "related_paper_ids": [p1, p2],
                    "supporting_citations": [
                        {"source_id": f"PAPER-{p1}-S1", "paper_id": p1},
                        {"source_id": f"PAPER-{p2}-S1", "paper_id": p2},
                    ],
                    "is_verified_finding": False,
                    "verification_note": "Candidate research gap inferred from retrieved evidence; requires empirical validation.",
                }
            ],
            "literature_review": {
                "introduction_and_scope": "Compares predictive ML/DL foundations with causal ML concepts.",
                "thematic_sections": [
                    {
                        "heading": "From shallow features to causal mechanisms",
                        "narrative": "Deep networks automate representation learning while causality targets robustness under intervention.",
                        "citations": [
                            {"source_id": f"PAPER-{p1}-S1", "paper_id": p1},
                            {"source_id": f"PAPER-{p2}-S1", "paper_id": p2},
                        ],
                    }
                ],
                "cross_paper_synthesis": "Integrating causal constraints into deep models may improve transferability.",
                "conclusion": "Both works motivate hybrid predictive-causal research.",
            },
        }
    )


@pytest.mark.anyio
async def test_nvidia_benchmark_valid_synthesis_comparison_and_db_read_only(tmp_path: Path) -> None:
    """Verify exact NVIDIA payload (no reasoning param), 7-section hydration, comparison, and zero DB writes."""
    settings, session_factory, project_id, p1, p2 = _setup_isolated_benchmark_db(tmp_path)
    nv_secret = "nvapi-benchmark-secret-0001"
    nv_settings = NvidiaBenchmarkSettings(
        _env_file=None,
        nvidia_api_key=nv_secret,
    )
    hybrid = _ScriptedHybridSearch(
        {
            p1: [_make_hybrid_hit(p1, "Deep learning automates representation learning compared with shallow ML.")],
            p2: [_make_hybrid_hit(p2, "Causality addresses interventions and domain shifts beyond i.i.d. ML.")],
        }
    )

    captured_payloads: list[dict[str, Any]] = []
    captured_urls: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        captured_urls.append(str(request.url))
        captured_payloads.append(json.loads(request.content.decode("utf-8")))
        return httpx.Response(
            200,
            json={
                "model": "private/nvidia/nemotron-3.5-super-120b-a12b",
                "choices": [
                    {
                        "finish_reason": "stop",
                        "message": {
                            "role": "assistant",
                            "content": _valid_synthesis_json(p1, p2),
                        },
                    }
                ],
                "usage": {
                    "prompt_tokens": 4450,
                    "completion_tokens": 1820,
                    "total_tokens": 6270,
                    "completion_tokens_details": {"reasoning_tokens": 420},
                },
            },
        )

    with session_factory() as db:
        before_count = len(list(db.scalars(select(ResearchAnalysisRun)).all()))

    report = await run_nvidia_synthesis_benchmark(
        app_settings=settings,
        nvidia_settings=nv_settings,
        project_id=project_id,
        paper_ids=[p1, p2],
        hybrid_search_service=hybrid,  # type: ignore[arg-type]
        session_factory_provider=lambda: session_factory,
        transport=httpx.MockTransport(handler),
    )

    # Zero mutations to ResearchAnalysisRun
    with session_factory() as db:
        after_count = len(list(db.scalars(select(ResearchAnalysisRun)).all()))
    assert before_count == 1
    assert after_count == 1

    # Exactly 1 HTTP call, exact params, NO unverified reasoning param
    assert len(captured_payloads) == 1
    assert captured_urls == ["https://integrate.api.nvidia.com/v1/chat/completions"]
    req_body = captured_payloads[0]
    assert req_body["model"] == "nvidia/nemotron-3.5-super-vl-120b-a12b"
    assert req_body["max_tokens"] == 4096
    assert req_body["stream"] is False
    assert "reasoning" not in req_body
    assert "reasoning_effort" not in req_body
    assert "chat_template_kwargs" not in req_body

    # Safe diagnostics, 7 sections, citations, and OpenRouter ID 5 comparison
    assert report.ok is True
    diag = report.nvidia_diagnostics
    assert diag.http_status == 200
    assert diag.returned_model == "private/nvidia/nemotron-3.5-super-120b-a12b"
    assert diag.visible_completion_tokens == 1400
    assert diag.reasoning_tokens == 420
    assert diag.valid_json is True
    assert diag.schema_valid is True
    assert diag.citations_valid is True
    assert diag.citations_grounded is True
    assert diag.gaps_all_unverified is True
    assert diag.limitations_separated is True
    assert all(diag.sections_present.values()) and len(diag.sections_present) == 7

    # Canonical metadata hydrated from DB Paper records
    assert report.validated_synthesis is not None
    assert report.validated_synthesis["paper_analyses"][0]["title"] == "Machine learning and deep learning"
    assert report.validated_synthesis["paper_analyses"][1]["doi"] == "10.1145/3501714.3501755"

    assert report.openrouter_baseline is not None
    assert report.openrouter_baseline.run_id == 5
    assert report.comparison_summary.baseline_available is True
    assert report.comparison_summary.visible_tokens_openrouter == 2115
    assert report.comparison_summary.visible_tokens_nvidia == 1400
    assert nv_secret not in json.dumps(report.model_dump(mode="json"))


@pytest.mark.anyio
async def test_nvidia_benchmark_zero_retries_on_errors_truncation_and_bad_citations(
    tmp_path: Path,
) -> None:
    """Verify zero retries on 429/timeout/truncated JSON/unknown citations and strict secret scrubbing."""
    settings, session_factory, project_id, p1, p2 = _setup_isolated_benchmark_db(tmp_path)
    secret = "nvapi-secret-scrub-check-999"
    nv_settings = NvidiaBenchmarkSettings(_env_file=None, nvidia_api_key=secret)
    hybrid = _ScriptedHybridSearch(
        {
            p1: [_make_hybrid_hit(p1, "Paper 1 chunk.")],
            p2: [_make_hybrid_hit(p2, "Paper 2 chunk.")],
        }
    )

    # 1. Rate-limit 429 executes exactly once (no retry) and scrubs secret
    calls = {"n": 0}

    def handler_429(_req: httpx.Request) -> httpx.Response:
        calls["n"] += 1
        return httpx.Response(
            429,
            headers={"Retry-After": "15"},
            json={"error": {"message": f"Rate limit Bearer {secret}"}},
        )

    rep_429 = await run_nvidia_synthesis_benchmark(
        app_settings=settings,
        nvidia_settings=nv_settings,
        project_id=project_id,
        paper_ids=[p1, p2],
        hybrid_search_service=hybrid,  # type: ignore[arg-type]
        session_factory_provider=lambda: session_factory,
        transport=httpx.MockTransport(handler_429),
    )
    assert calls["n"] == 1
    assert rep_429.ok is False
    assert rep_429.nvidia_diagnostics.error_category == "rate_limited"
    assert secret not in json.dumps(rep_429.model_dump(mode="json"))

    # 2. Truncated JSON (`finish_reason="length"`) fails cleanly with invalid_json
    def handler_truncated(_req: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "model": "private/nvidia/nemotron-3.5-super-120b-a12b",
                "choices": [
                    {
                        "finish_reason": "length",
                        "message": {"role": "assistant", "content": '{"executive_summary": "Cut off'},
                    }
                ],
                "usage": {
                    "prompt_tokens": 4400,
                    "completion_tokens": 4096,
                    "total_tokens": 8496,
                    "completion_tokens_details": {"reasoning_tokens": 3900},
                },
            },
        )

    rep_trunc = await run_nvidia_synthesis_benchmark(
        app_settings=settings,
        nvidia_settings=nv_settings,
        project_id=project_id,
        paper_ids=[p1, p2],
        hybrid_search_service=hybrid,  # type: ignore[arg-type]
        session_factory_provider=lambda: session_factory,
        transport=httpx.MockTransport(handler_truncated),
    )
    assert rep_trunc.ok is False
    assert rep_trunc.nvidia_diagnostics.finish_reason == "length"
    assert rep_trunc.nvidia_diagnostics.error_category == "invalid_json"
    assert rep_trunc.nvidia_diagnostics.visible_completion_tokens == 196

    # 3. Unknown citation (`PAPER-{p1}-S99`) rejected strictly by ResearchOutputValidator
    def handler_bad_cite(_req: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "model": "private/nvidia/nemotron-3.5-super-120b-a12b",
                "choices": [
                    {
                        "finish_reason": "stop",
                        "message": {"role": "assistant", "content": _valid_synthesis_json(p1, p2, unknown_cite=True)},
                    }
                ],
            },
        )

    rep_cite = await run_nvidia_synthesis_benchmark(
        app_settings=settings,
        nvidia_settings=nv_settings,
        project_id=project_id,
        paper_ids=[p1, p2],
        hybrid_search_service=hybrid,  # type: ignore[arg-type]
        session_factory_provider=lambda: session_factory,
        transport=httpx.MockTransport(handler_bad_cite),
    )
    assert rep_cite.ok is False
    assert rep_cite.nvidia_diagnostics.error_category == "citation_validation_error"
    assert f"PAPER-{p1}-S99" in rep_cite.nvidia_diagnostics.unknown_source_ids
