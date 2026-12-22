"""Offline unit tests for the thinking-disabled isolated NVIDIA synthesis benchmark.

All tests use ``httpx.MockTransport`` and an isolated temporary SQLite database.
No live NVIDIA request and no ChromaDB access happen here.
"""

import importlib.util
import json
from pathlib import Path
import sys
from typing import Any

import httpx
import pytest
from sqlalchemy import select, text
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
    Path(__file__).resolve().parents[1]
    / "scripts"
    / "nvidia_synthesis_benchmark_thinking_off.py"
)
_SPEC = importlib.util.spec_from_file_location(
    "nvidia_synthesis_benchmark_thinking_off", _SCRIPT_PATH
)
assert _SPEC is not None and _SPEC.loader is not None
_MOD = importlib.util.module_from_spec(_SPEC)
sys.modules[_SPEC.name] = _MOD
_SPEC.loader.exec_module(_MOD)

NvidiaBenchmarkSettings = _MOD.NvidiaBenchmarkSettings
run_nvidia_synthesis_benchmark_thinking_off = (
    _MOD.run_nvidia_synthesis_benchmark_thinking_off
)
DEFAULT_OUTPUT_PATH = _MOD.DEFAULT_OUTPUT_PATH

_EXPECTED_CHAT_TEMPLATE_KWARGS = {"enable_thinking": False}
_EXPECTED_MODEL = "nvidia/nemotron-3.5-super-vl-120b-a12b"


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


def _success_payload(paper1: int, paper2: int) -> dict[str, Any]:
    return {
        "model": "private/nvidia/nemotron-3.5-super-120b-a12b",
        "choices": [
            {
                "finish_reason": "stop",
                "message": {
                    "role": "assistant",
                    "content": _valid_synthesis_json(paper1, paper2),
                },
            }
        ],
        "usage": {
            "prompt_tokens": 5229,
            "completion_tokens": 1880,
            "total_tokens": 7109,
            "completion_tokens_details": {"reasoning_tokens": 0},
        },
    }


@pytest.mark.anyio
async def test_payload_contract_thinking_disabled_and_success(tmp_path: Path) -> None:
    """Exact NVIDIA payload with enable_thinking=false, full validation, and zero DB writes."""
    settings, session_factory, project_id, p1, p2 = _setup_isolated_benchmark_db(tmp_path)
    nv_secret = "nvapi-thinking-off-secret-0001"
    nv_settings = NvidiaBenchmarkSettings(_env_file=None, nvidia_api_key=nv_secret)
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
        return httpx.Response(200, json=_success_payload(p1, p2))

    with session_factory() as db:
        before_count = len(list(db.scalars(select(ResearchAnalysisRun)).all()))

    report = await run_nvidia_synthesis_benchmark_thinking_off(
        app_settings=settings,
        nvidia_settings=nv_settings,
        project_id=project_id,
        paper_ids=[p1, p2],
        hybrid_search_service=hybrid,  # type: ignore[arg-type]
        session_factory_provider=lambda: session_factory,
        transport=httpx.MockTransport(handler),
    )

    # Zero mutations to ResearchAnalysisRun (strict read-only SQLite)
    with session_factory() as db:
        after_count = len(list(db.scalars(select(ResearchAnalysisRun)).all()))
    assert before_count == 1
    assert after_count == 1

    # Exactly 1 HTTP call with the exact thinking-disabled contract
    assert len(captured_payloads) == 1
    assert captured_urls == ["https://integrate.api.nvidia.com/v1/chat/completions"]
    req_body = captured_payloads[0]
    assert req_body["model"] == _EXPECTED_MODEL
    assert req_body["max_tokens"] == 4096
    assert req_body["stream"] is False
    assert req_body["temperature"] == 1.0
    assert req_body["top_p"] == 0.95
    assert req_body["chat_template_kwargs"] == _EXPECTED_CHAT_TEMPLATE_KWARGS
    assert "reasoning" not in req_body
    assert "reasoning_effort" not in req_body
    assert req_body["messages"][0]["role"] == "system"
    assert req_body["messages"][1]["role"] == "user"

    # Benchmarked configuration is recorded for audit
    config = report.benchmark_config
    assert config["chat_template_kwargs"] == _EXPECTED_CHAT_TEMPLATE_KWARGS
    assert config["reasoning_disabled"] is True
    assert config["max_tokens"] == 4096
    assert config["stream"] is False
    assert config["temperature"] == 1.0
    assert config["top_p"] == 0.95
    assert config["retries"] == 0
    assert config["timeout_seconds"] == 120.0
    assert config["paper_ids"] == [p1, p2]

    # Same evidence retrieval pipeline as the first benchmark
    assert report.retrieval_metrics is not None
    assert report.retrieval_metrics.selected_paper_count == 2
    assert report.retrieval_metrics.included_source_count == 2
    assert report.retrieval_metrics.per_paper_source_counts == {p1: 1, p2: 1}

    # Success diagnostics and seven hydrated sections
    assert report.ok is True
    diag = report.nvidia_diagnostics
    assert diag.http_status == 200
    assert diag.returned_model == "private/nvidia/nemotron-3.5-super-120b-a12b"
    assert diag.reasoning_tokens == 0
    assert diag.visible_completion_tokens == 1880
    assert diag.reasoning_disabled_requested is True
    assert diag.reasoning_disabled_confirmed is True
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

    # Baseline comparison still reads OpenRouter run 5
    assert report.openrouter_baseline is not None
    assert report.comparison_summary.baseline_available is True
    assert report.comparison_summary.visible_tokens_openrouter == 2115
    assert nv_secret not in json.dumps(report.model_dump(mode="json"))
    assert "sk-or-v1-keep-intact-0001" not in json.dumps(report.model_dump(mode="json"))


@pytest.mark.anyio
async def test_missing_key_fails_locally_without_network(tmp_path: Path) -> None:
    """Blank NVIDIA_API_KEY returns config_error and sends zero HTTP calls."""
    settings, session_factory, project_id, p1, p2 = _setup_isolated_benchmark_db(tmp_path)
    nv_settings = NvidiaBenchmarkSettings(_env_file=None, nvidia_api_key="   ")
    called = {"n": 0}

    def handler(_request: httpx.Request) -> httpx.Response:
        called["n"] += 1
        return httpx.Response(200)

    report = await run_nvidia_synthesis_benchmark_thinking_off(
        app_settings=settings,
        nvidia_settings=nv_settings,
        project_id=project_id,
        paper_ids=[p1, p2],
        session_factory_provider=lambda: session_factory,
        transport=httpx.MockTransport(handler),
    )

    assert called["n"] == 0
    assert report.ok is False
    assert report.nvidia_diagnostics.error_category == "config_error"
    assert report.retrieval_metrics is None


@pytest.mark.anyio
async def test_empty_content_and_length_returns_clear_diagnostic(tmp_path: Path) -> None:
    """Reasoning off must produce text; an empty content answer fails with empty_response."""
    settings, session_factory, project_id, p1, p2 = _setup_isolated_benchmark_db(tmp_path)
    nv_settings = NvidiaBenchmarkSettings(_env_file=None, nvidia_api_key="nvapi-empty-check-001")
    hybrid = _ScriptedHybridSearch(
        {
            p1: [_make_hybrid_hit(p1, "Paper 1 chunk.")],
            p2: [_make_hybrid_hit(p2, "Paper 2 chunk.")],
        }
    )

    def handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "model": "private/nvidia/nemotron-3.5-super-120b-a12b",
                "choices": [
                    {
                        "finish_reason": "length",
                        "message": {"role": "assistant", "content": ""},
                    }
                ],
                "usage": {
                    "prompt_tokens": 5229,
                    "completion_tokens": 4096,
                    "total_tokens": 9325,
                    "completion_tokens_details": {"reasoning_tokens": 4096},
                },
            },
        )

    report = await run_nvidia_synthesis_benchmark_thinking_off(
        app_settings=settings,
        nvidia_settings=nv_settings,
        project_id=project_id,
        paper_ids=[p1, p2],
        hybrid_search_service=hybrid,  # type: ignore[arg-type]
        session_factory_provider=lambda: session_factory,
        transport=httpx.MockTransport(handler),
    )

    diag = report.nvidia_diagnostics
    assert report.ok is False
    assert diag.finish_reason == "length"
    assert diag.error_category == "empty_response"
    assert diag.reasoning_tokens == 4096
    assert diag.visible_completion_tokens == 0
    assert diag.reasoning_disabled_confirmed is False
    assert report.validated_synthesis is None


@pytest.mark.anyio
async def test_zero_retries_429_timeout_and_truncated_json(tmp_path: Path) -> None:
    """429, timeout, and truncated JSON each make exactly one attempt with no retry."""
    settings, session_factory, project_id, p1, p2 = _setup_isolated_benchmark_db(tmp_path)
    secret = "nvapi-secret-scrub-check-999"
    nv_settings = NvidiaBenchmarkSettings(_env_file=None, nvidia_api_key=secret)
    hybrid = _ScriptedHybridSearch(
        {
            p1: [_make_hybrid_hit(p1, "Paper 1 chunk.")],
            p2: [_make_hybrid_hit(p2, "Paper 2 chunk.")],
        }
    )

    # 1. Rate limit 429 is not retried and the secret is scrubbed
    calls = {"n": 0}

    def handler_429(_req: httpx.Request) -> httpx.Response:
        calls["n"] += 1
        return httpx.Response(
            429,
            headers={"Retry-After": "15"},
            json={"error": {"message": f"Rate limit Bearer {secret}"}},
        )

    rep_429 = await run_nvidia_synthesis_benchmark_thinking_off(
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
    assert "Retry-After=15s" in (rep_429.nvidia_diagnostics.error_detail or "")
    assert secret not in json.dumps(rep_429.model_dump(mode="json"))

    # 2. Timeout is surfaced cleanly
    def handler_timeout(request: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout(f"Timeout with Bearer {secret}", request=request)

    rep_timeout = await run_nvidia_synthesis_benchmark_thinking_off(
        app_settings=settings,
        nvidia_settings=nv_settings,
        project_id=project_id,
        paper_ids=[p1, p2],
        hybrid_search_service=hybrid,  # type: ignore[arg-type]
        session_factory_provider=lambda: session_factory,
        transport=httpx.MockTransport(handler_timeout),
    )
    assert rep_timeout.ok is False
    assert rep_timeout.nvidia_diagnostics.error_category == "timeout"
    assert secret not in (rep_timeout.nvidia_diagnostics.error_detail or "")

    # 3. Truncated JSON after a full 4096-token budget fails as invalid_json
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
                    "prompt_tokens": 5229,
                    "completion_tokens": 4096,
                    "total_tokens": 9325,
                    "completion_tokens_details": {"reasoning_tokens": 0},
                },
            },
        )

    rep_trunc = await run_nvidia_synthesis_benchmark_thinking_off(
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
    assert rep_trunc.nvidia_diagnostics.visible_completion_tokens == 4096
    assert rep_trunc.nvidia_diagnostics.reasoning_disabled_confirmed is True


@pytest.mark.anyio
async def test_unknown_citation_rejected_by_existing_validator(tmp_path: Path) -> None:
    """The same strict citation validation rejects an unregistered source ID."""
    settings, session_factory, project_id, p1, p2 = _setup_isolated_benchmark_db(tmp_path)
    nv_settings = NvidiaBenchmarkSettings(_env_file=None, nvidia_api_key="nvapi-cite-check-001")
    hybrid = _ScriptedHybridSearch(
        {
            p1: [_make_hybrid_hit(p1, "Paper 1 chunk.")],
            p2: [_make_hybrid_hit(p2, "Paper 2 chunk.")],
        }
    )

    def handler_bad_cite(_req: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "model": "private/nvidia/nemotron-3.5-super-120b-a12b",
                "choices": [
                    {
                        "finish_reason": "stop",
                        "message": {
                            "role": "assistant",
                            "content": _valid_synthesis_json(p1, p2, unknown_cite=True),
                        },
                    }
                ],
            },
        )

    report = await run_nvidia_synthesis_benchmark_thinking_off(
        app_settings=settings,
        nvidia_settings=nv_settings,
        project_id=project_id,
        paper_ids=[p1, p2],
        hybrid_search_service=hybrid,  # type: ignore[arg-type]
        session_factory_provider=lambda: session_factory,
        transport=httpx.MockTransport(handler_bad_cite),
    )

    assert report.ok is False
    assert report.nvidia_diagnostics.error_category == "citation_validation_error"
    assert f"PAPER-{p1}-S99" in report.nvidia_diagnostics.unknown_source_ids


def test_cli_default_output_path_is_separate_report() -> None:
    """The new benchmark writes its own report file and never overwrites the first one."""
    assert DEFAULT_OUTPUT_PATH.name == "nvidia_nemotron_v1_benchmark_thinking_off.json"
    assert DEFAULT_OUTPUT_PATH.parent.name == "benchmarks"
    assert DEFAULT_OUTPUT_PATH.name != "nvidia_nemotron_v1_benchmark.json"
    assert _MOD.RAW_CAPTURE_DIR == DEFAULT_OUTPUT_PATH.parent / "raw"


def _payload_with_content(content: str) -> dict[str, Any]:
    return {
        "model": "private/nvidia/nemotron-3.5-super-120b-a12b",
        "choices": [
            {"finish_reason": "stop", "message": {"role": "assistant", "content": content}}
        ],
        "usage": {
            "prompt_tokens": 5229,
            "completion_tokens": 2600,
            "total_tokens": 7829,
            "completion_tokens_details": {"reasoning_tokens": 0},
        },
    }


def _recovery_runner(
    tmp_path: Path,
    *,
    content: str,
    capture_raw: bool = False,
    raw_output_path: Path | None = None,
):
    """Build an isolated benchmark call returning `content` from the mock NVIDIA transport."""
    settings, session_factory, project_id, p1, p2 = _setup_isolated_benchmark_db(tmp_path)
    nv_settings = NvidiaBenchmarkSettings(
        _env_file=None, nvidia_api_key="nvapi-recovery-check-001"
    )
    hybrid = _ScriptedHybridSearch(
        {
            p1: [_make_hybrid_hit(p1, "Paper 1 chunk.")],
            p2: [_make_hybrid_hit(p2, "Paper 2 chunk.")],
        }
    )
    calls = {"n": 0}

    def handler(_request: httpx.Request) -> httpx.Response:
        calls["n"] += 1
        return httpx.Response(200, json=_payload_with_content(content))

    async def _run():
        return await run_nvidia_synthesis_benchmark_thinking_off(
            app_settings=settings,
            nvidia_settings=nv_settings,
            project_id=project_id,
            paper_ids=[p1, p2],
            capture_raw=capture_raw,
            raw_output_path=raw_output_path,
            hybrid_search_service=hybrid,  # type: ignore[arg-type]
            session_factory_provider=lambda: session_factory,
            transport=httpx.MockTransport(handler),
        )

    return _run, calls, (p1, p2)


@pytest.mark.anyio
@pytest.mark.parametrize("suffix", ["}", "}\n", "}\n\n   "])
async def test_single_trailing_closing_brace_is_recovered(tmp_path: Path, suffix: str) -> None:
    """One extra closing brace plus whitespace is recovered with an explicit warning."""
    content = _valid_synthesis_json(1, 2) + suffix
    runner, calls, _ = _recovery_runner(tmp_path / "run", content=content)

    report = await runner()

    assert calls["n"] == 1
    assert report.ok is True
    diag = report.nvidia_diagnostics
    assert diag.json_recovery_warning == _MOD.JSON_RECOVERY_WARNING
    assert _MOD.JSON_RECOVERY_WARNING in diag.validation_warnings
    # Strict validation still ran on the recovered object
    assert diag.valid_json is True
    assert diag.schema_valid is True
    assert diag.citations_valid is True
    assert len(diag.sections_present) == 7 and all(diag.sections_present.values())
    assert report.validated_synthesis is not None


@pytest.mark.anyio
@pytest.mark.parametrize(
    "suffix",
    [
        "{}",  # second JSON object
        "}} ",  # two extra braces
        "}] ",  # extra brace then array close
        " Hope this helps.",  # unrelated trailing prose after brace
        "{]}",  # unrelated trailing structure
    ],
)
async def test_multiple_objects_or_other_trailing_data_are_rejected(
    tmp_path: Path, suffix: str
) -> None:
    """Multiple objects and unrelated trailing text are never recovered or stripped."""
    content = _valid_synthesis_json(1, 2) + suffix
    runner, calls, _ = _recovery_runner(tmp_path / "run", content=content)

    report = await runner()

    assert calls["n"] == 1
    assert report.ok is False
    diag = report.nvidia_diagnostics
    assert diag.error_category == "invalid_json"
    assert diag.json_recovery_warning is None
    assert diag.valid_json is False
    assert report.validated_synthesis is None


def test_recovery_helper_accepts_only_one_safe_trailing_brace() -> None:
    """Unit-level check of the conservative parser helper."""
    base = '{"a": 1, "b": "x}y"}'

    parsed, warning = _MOD._parse_first_json_object_conservative(base + "}")
    assert parsed == {"a": 1, "b": "x}y"}
    assert warning == _MOD.JSON_RECOVERY_WARNING

    parsed_clean, no_warning = _MOD._parse_first_json_object_conservative(base)
    assert parsed_clean == {"a": 1, "b": "x}y"}
    assert no_warning is None

    for bad in (base + "{}", base + "}}", base + "} trailing", base + "]", base + "{}"):
        with pytest.raises(_MOD._StructuredParseError):
            _MOD._parse_first_json_object_conservative(bad)


@pytest.mark.anyio
async def test_trailing_prose_after_balanced_object_is_rejected(tmp_path: Path) -> None:
    """Unrelated trailing prose is not stripped and fails as invalid_json."""
    content = _valid_synthesis_json(1, 2) + "\nHope this helps."
    runner, calls, _ = _recovery_runner(tmp_path, content=content)

    report = await runner()

    assert calls["n"] == 1
    assert report.ok is False
    assert report.nvidia_diagnostics.error_category == "invalid_json"
    assert report.nvidia_diagnostics.json_recovery_warning is None


@pytest.mark.anyio
@pytest.mark.parametrize(
    "content_builder",
    [
        lambda obj: f"```json\n{obj}\n```",
        lambda obj: f"Sure, here is the JSON:\n```json\n{obj}\n```",
        lambda obj: f"Here is the result:\n{obj}",
    ],
)
async def test_clean_object_with_fence_or_preamble_needs_no_recovery(
    tmp_path: Path, content_builder
) -> None:
    """Normal fenced or prefixed output still parses strictly with no recovery warning."""
    content = content_builder(_valid_synthesis_json(1, 2))
    runner, calls, _ = _recovery_runner(tmp_path, content=content)

    report = await runner()

    assert calls["n"] == 1
    assert report.ok is True
    assert report.nvidia_diagnostics.json_recovery_warning is None
    assert report.validated_synthesis is not None


@pytest.mark.anyio
async def test_raw_capture_writes_exact_visible_content_and_never_overwrites(
    tmp_path: Path,
) -> None:
    """Raw capture is opt-in, exact, separate from the report, and never overwrites."""
    content = _valid_synthesis_json(1, 2)
    raw_path = tmp_path / "raw" / "response.txt"
    runner, calls, _ = _recovery_runner(
        tmp_path / "run", content=content, capture_raw=True, raw_output_path=raw_path
    )

    first = await runner()
    second = await runner()

    assert calls["n"] == 2
    assert first.raw_response_path == str(raw_path)
    assert raw_path.read_text(encoding="utf-8") == content
    assert second.raw_response_path == str(tmp_path / "raw" / "response_1.txt")
    assert raw_path.read_text(encoding="utf-8") == content
    assert (tmp_path / "raw" / "response_1.txt").read_text(encoding="utf-8") == content
    # Secrets are never part of the visible text or the raw file
    assert "nvapi-" not in raw_path.read_text(encoding="utf-8")
    assert "Bearer" not in raw_path.read_text(encoding="utf-8")


def test_readonly_session_factory_rejects_writes(tmp_path: Path) -> None:
    """The benchmark session factory opens SQLite read-only and blocks DDL/DML."""
    settings = Settings(_env_file=None, data_dir=tmp_path / "data")
    init_db(database_url=settings.database_url)
    session_factory = _MOD._create_readonly_session_factory(settings)

    with session_factory() as db:
        assert db.execute(text("SELECT 1")).scalar() == 1
        with pytest.raises(Exception):
            db.execute(text("CREATE TABLE probe (id INTEGER)"))
            db.commit()


def test_non_overwriting_path_keeps_earlier_reports(tmp_path: Path) -> None:
    """An existing report path gets a new timestamped sibling instead of being overwritten."""
    target = tmp_path / "report.json"
    assert _MOD._non_overwriting_path(target) == target

    target.write_text("first", encoding="utf-8")
    second = _MOD._non_overwriting_path(target)
    assert second != target
    assert not second.exists()
    assert second.suffix == ".json"
    assert second.stem.startswith("report_")

    second.write_text("second", encoding="utf-8")
    third = _MOD._non_overwriting_path(target)
    assert third not in (target, second)
    assert target.read_text(encoding="utf-8") == "first"


@pytest.mark.anyio
async def test_raw_capture_disabled_by_default_writes_nothing(tmp_path: Path) -> None:
    """Without --capture-raw, no raw file is created and no path is reported."""
    content = _valid_synthesis_json(1, 2)
    raw_path = tmp_path / "raw" / "should_not_exist.txt"
    runner, calls, _ = _recovery_runner(
        tmp_path / "run", content=content, capture_raw=False, raw_output_path=raw_path
    )

    report = await runner()

    assert calls["n"] == 1
    assert report.raw_response_path is None
    assert not raw_path.exists()
    assert not raw_path.parent.exists()
