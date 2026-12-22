"""Offline end-to-end integration tests: NVIDIA provider through the real synthesis path.

Every HTTP call is answered by `httpx.MockTransport`. No live NVIDIA request is made,
and no real API key is used.
"""

import json
from pathlib import Path
from typing import Any

import httpx
import pytest
from sqlalchemy import select
from sqlalchemy.orm import sessionmaker

from app.core.config import Settings
from app.core.exceptions import ResearchSynthesisError
from app.database.models import Paper, PaperDocument, ResearchAnalysisRun, ResearchProject, SelectedPaper
from app.database.session import configure_database, get_session_factory, init_db
from app.llm import create_llm_provider
from app.llm.providers.nvidia_provider import NvidiaProvider
from app.schemas.retrieval import (
    HybridSearchHitResponse,
    HybridSearchRequest,
    HybridSearchResponse,
)
from app.synthesis import (
    ResearchContextBuilder,
    ResearchEvidenceRetriever,
    ResearchLLMGenerator,
    ResearchSynthesisService,
)
from app.synthesis.schemas import ResearchAnalysisRequest

_DUMMY_KEY = "nvapi-integration-test-secret-0001"
_NVIDIA_MODEL = "nvidia/nemotron-3.5-super-vl-120b-a12b"
_GOAL = "Compare machine learning, deep learning, and causality and identify research gaps."
_SECTIONS = (
    "executive_summary",
    "paper_analyses",
    "methodology_comparison",
    "findings_comparison",
    "limitations",
    "potential_research_gaps",
    "literature_review",
)


def _valid_synthesis_json(p1: int, p2: int, *, unknown_cite: bool = False) -> str:
    """Local seven-section payload citing only the two known chunk source IDs."""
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


class _ScriptedHybridSearch:
    """Deterministic offline HybridSearchService stub per selected paper."""

    def __init__(self, hits_by_paper: dict[int, list[HybridSearchHitResponse]]) -> None:
        self.hits_by_paper = hits_by_paper

    async def hybrid_search(
        self, project_id: int, request: HybridSearchRequest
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


def _make_hit(paper_id: int, text: str) -> HybridSearchHitResponse:
    return HybridSearchHitResponse(
        rank=1,
        chunk_id=f"paper:{paper_id}:c0",
        paper_id=paper_id,
        chunk_index=0,
        text=text,
        page_start=1,
        page_end=2,
        bm25_rank=1,
        bm25_score=3.0,
        semantic_rank=1,
        semantic_score=0.8,
        rrf_score=0.03,
        sources=["bm25", "semantic"],
        title=f"Paper {paper_id}",
        doi=f"10.1000/int.{paper_id}",
        publication_year=2022,
    )


def _setup_project(
    tmp_path: Path,
    *,
    llm_max_retries: int = 1,
    max_repair_attempts: int = 1,
) -> tuple[Settings, sessionmaker, Any, int, int, int]:
    """Create an isolated DB with two chunked papers plus scripted hybrid search."""
    settings = Settings(
        _env_file=None,
        data_dir=tmp_path / "data",
        llm_provider="nvidia",
        llm_model="mock-research-llm",
        llm_temperature=0.2,
        llm_max_retries=llm_max_retries,
        nvidia_api_key=_DUMMY_KEY,  # type: ignore[arg-type]
        nvidia_model=_NVIDIA_MODEL,
        nvidia_temperature=1.0,
        nvidia_top_p=0.95,
        nvidia_timeout_seconds=30.0,
        nvidia_enable_thinking=False,
        research_synthesis_max_tokens=2400,
        research_synthesis_max_repair_attempts=max_repair_attempts,
    )
    init_db(database_url=settings.database_url)
    configure_database(settings.database_url)
    session_factory = get_session_factory()

    with session_factory() as db:
        project = ResearchProject(name="NVIDIA Integration Project", research_topic="ML and causality")
        db.add(project)
        db.flush()
        p1 = Paper(
            title="Machine learning and deep learning",
            normalized_title="machine learning and deep learning",
            authors=["A. Author"],
            abstract="Shallow and deep machine learning overview.",
            doi="10.1007/int-1",
            publication_year=2021,
            source="openalex",
        )
        p2 = Paper(
            title="Causality for Machine Learning",
            normalized_title="causality for machine learning",
            authors=["B. Author"],
            abstract="Causal inference for machine learning.",
            doi="10.1145/int-2",
            publication_year=2022,
            source="openalex",
        )
        db.add_all([p1, p2])
        db.flush()
        for paper in (p1, p2):
            db.add(SelectedPaper(project_id=project.id, paper_id=paper.id, is_selected=True))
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
        project_id, p1_id, p2_id = project.id, p1.id, p2.id

    hybrid = _ScriptedHybridSearch(
        {
            p1_id: [_make_hit(p1_id, "Deep learning automates representation learning.")],
            p2_id: [_make_hit(p2_id, "Causality addresses interventions and domain shift.")],
        }
    )
    return settings, session_factory, hybrid, project_id, p1_id, p2_id


async def _build_bundle(settings, session_factory, hybrid, project_id, p1, p2):
    retriever = ResearchEvidenceRetriever(
        settings=settings,
        hybrid_search_service=hybrid,  # type: ignore[arg-type]
        session_factory_provider=lambda: session_factory,
    )
    bundle = await retriever.retrieve(
        project_id,
        research_goal=_GOAL,
        paper_ids=[p1, p2],
        include_abstract_fallback=False,
    )
    context = ResearchContextBuilder(settings=settings).build(bundle)
    return bundle, context


def _nvidia_response(content: str, *, finish_reason: str = "stop") -> dict[str, Any]:
    return {
        "id": "chatcmpl-nvidia-integration",
        "model": "private/nvidia/nemotron-3.5-super-120b-a12b",
        "choices": [
            {
                "finish_reason": finish_reason,
                "message": {"role": "assistant", "content": content},
            }
        ],
        "usage": {
            "prompt_tokens": 5229,
            "completion_tokens": 2100,
            "total_tokens": 7329,
            "completion_tokens_details": {"reasoning_tokens": 0},
        },
    }


def _recording_handler(captured: list[dict[str, Any]], content: str):
    def handler(request: httpx.Request) -> httpx.Response:
        captured.append(
            {
                "url": str(request.url),
                "headers": {k.lower(): v for k, v in request.headers.items()},
                "body": json.loads(request.content.decode("utf-8")),
            }
        )
        return httpx.Response(200, json=_nvidia_response(content))

    return handler


@pytest.mark.anyio
async def test_factory_nvidia_provider_full_seven_section_synthesis(tmp_path: Path) -> None:
    """Factory selects NVIDIA, and one mocked request yields valid seven-section synthesis."""
    settings, session_factory, hybrid, project_id, p1, p2 = _setup_project(tmp_path)
    bundle, context = await _build_bundle(settings, session_factory, hybrid, project_id, p1, p2)

    captured: list[dict[str, Any]] = []
    provider = create_llm_provider(
        settings=settings,
        transport=httpx.MockTransport(_recording_handler(captured, _valid_synthesis_json(p1, p2))),
    )

    # 1. The real factory returns the NVIDIA provider for LLM_PROVIDER=nvidia.
    assert isinstance(provider, NvidiaProvider)
    assert provider.provider_name == "nvidia"
    assert provider.default_model == _NVIDIA_MODEL

    generator = ResearchLLMGenerator(llm_provider=provider, settings=settings)
    package = await generator.generate(bundle, context)

    # 2. Exactly one request reached the NVIDIA endpoint with the validated contract.
    assert len(captured) == 1
    request = captured[0]
    assert request["url"] == "https://integrate.api.nvidia.com/v1/chat/completions"
    assert request["headers"]["authorization"] == f"Bearer {_DUMMY_KEY}"
    body = request["body"]
    assert body["model"] == _NVIDIA_MODEL
    assert body["temperature"] == 1.0
    assert body["top_p"] == 0.95
    assert body["max_tokens"] == 2400
    assert body["stream"] is False
    assert body["chat_template_kwargs"] == {"enable_thinking": False}
    assert "reasoning" not in body and "reasoning_effort" not in body

    # 3. All seven sections are present and hydrated.
    synthesis = package.outcome.synthesis.model_dump(mode="json")
    for section in _SECTIONS:
        assert section in synthesis and synthesis[section] is not None
    assert len(synthesis["paper_analyses"]) == 2
    assert synthesis["paper_analyses"][0]["title"] == "Machine learning and deep learning"
    assert synthesis["paper_analyses"][1]["doi"] == "10.1145/int-2"
    assert synthesis["methodology_comparison"]["comparison_rows"]
    assert synthesis["findings_comparison"]["comparison_rows"]
    assert synthesis["limitations"]["author_reported_limitations"]
    assert synthesis["potential_research_gaps"]
    assert synthesis["literature_review"]["thematic_sections"]

    # 4. Citation provenance is valid and grounded against known chunks.
    audit = package.outcome.citation_audit
    assert audit.all_citations_valid is True
    assert audit.citations_grounded is True
    assert audit.unknown_source_ids == []
    assert audit.paper_mismatched_source_ids == []
    assert set(audit.cited_source_ids) <= {f"PAPER-{p1}-S1", f"PAPER-{p2}-S1"}
    assert all(gap.is_verified_finding is False for gap in package.outcome.synthesis.potential_research_gaps)

    # 5. Telemetry matches the validated benchmark shape.
    assert package.provider == "nvidia"
    assert package.temperature == 1.0
    assert package.finish_reason == "stop"
    assert package.repair_attempts_used == 0
    assert package.usage is not None
    assert package.usage.reasoning_tokens == 0
    assert package.usage.completion_tokens == 2100
    assert _DUMMY_KEY not in json.dumps(package.attempts, default=str)


@pytest.mark.anyio
async def test_unknown_citation_is_rejected_then_flagged_after_repair(tmp_path: Path) -> None:
    """An unknown source ID is rejected strictly on the first attempt and never silently accepted."""
    settings, session_factory, hybrid, project_id, p1, p2 = _setup_project(tmp_path)
    bundle, context = await _build_bundle(settings, session_factory, hybrid, project_id, p1, p2)

    captured: list[dict[str, Any]] = []
    bad_json = _valid_synthesis_json(p1, p2, unknown_cite=True)
    provider = create_llm_provider(
        settings=settings,
        transport=httpx.MockTransport(_recording_handler(captured, bad_json)),
    )
    generator = ResearchLLMGenerator(llm_provider=provider, settings=settings)

    package = await generator.generate(bundle, context)

    # Both attempts happened; the strict rejection triggered the repair attempt.
    assert len(captured) == 2
    assert package.repair_attempts_used == 1
    assert package.http_attempts == 2
    assert len(package.attempts) == 2
    assert all(attempt.http_status == 200 for attempt in package.attempts)

    # Validation is not weakened: the unknown citation is still reported.
    audit = package.outcome.citation_audit
    assert audit.all_citations_valid is False
    assert f"PAPER-{p1}-S99" in audit.unknown_source_ids
    assert any("citation" in warning.lower() for warning in package.outcome.warnings)


@pytest.mark.anyio
async def test_repair_uses_nvidia_with_same_temperature_and_thinking(tmp_path: Path) -> None:
    """Invalid JSON on the first call and valid JSON on the second, both via NVIDIA."""
    settings, session_factory, hybrid, project_id, p1, p2 = _setup_project(tmp_path)
    bundle, context = await _build_bundle(settings, session_factory, hybrid, project_id, p1, p2)

    captured: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        captured.append(json.loads(request.content.decode("utf-8")))
        content = "this is not json" if len(captured) == 1 else _valid_synthesis_json(p1, p2)
        return httpx.Response(200, json=_nvidia_response(content))

    provider = create_llm_provider(settings=settings, transport=httpx.MockTransport(handler))
    generator = ResearchLLMGenerator(llm_provider=provider, settings=settings)

    package = await generator.generate(bundle, context)

    assert len(captured) == 2
    assert package.repair_attempts_used == 1
    assert package.http_attempts == 2
    assert len(package.attempts) == 2
    assert package.temperature == 1.0
    assert package.provider == "nvidia"

    for body in captured:
        assert body["model"] == _NVIDIA_MODEL
        assert body["temperature"] == 1.0
        assert body["top_p"] == 0.95
        assert body["chat_template_kwargs"] == {"enable_thinking": False}
        assert body["max_tokens"] == 2400

    # The repair prompt is the second request and carries a different user prompt.
    assert captured[0]["messages"] != captured[1]["messages"]


@pytest.mark.anyio
async def test_service_persists_nvidia_run_without_secret(tmp_path: Path) -> None:
    """A successful NVIDIA analysis is persisted with provider nvidia, temperature and usage."""
    settings, session_factory, hybrid, project_id, p1, p2 = _setup_project(tmp_path)
    provider = create_llm_provider(
        settings=settings,
        transport=httpx.MockTransport(_recording_handler([], _valid_synthesis_json(p1, p2))),
    )
    service = ResearchSynthesisService(
        settings=settings,
        llm_provider=provider,
        hybrid_search_service=hybrid,  # type: ignore[arg-type]
        session_factory_provider=lambda: session_factory,
    )

    response = await service.execute_analysis(
        project_id,
        ResearchAnalysisRequest(research_goal=_GOAL, include_abstract_fallback=False),
    )

    assert response.status == "completed"
    assert response.result.diagnostics.provider == "nvidia"
    assert response.result.diagnostics.temperature == 1.0
    assert response.result.diagnostics.usage is not None
    assert response.result.diagnostics.usage.reasoning_tokens == 0
    assert response.result.citation_audit.all_citations_valid is True

    with session_factory() as db:
        rows = list(db.scalars(select(ResearchAnalysisRun)).all())
    assert len(rows) == 1
    row = rows[0]
    assert row.id == response.analysis_id
    assert row.status == "completed"
    assert row.provider == "nvidia"
    assert row.model.startswith("private/nvidia/nemotron-3.5")
    assert row.is_mock is False
    assert row.error_message is None
    assert row.diagnostics_json["provider"] == "nvidia"
    assert row.diagnostics_json["temperature"] == 1.0
    assert row.diagnostics_json["usage"]["reasoning_tokens"] == 0
    assert row.diagnostics_json["finish_reason"] == "stop"

    serialized = json.dumps(
        {
            "provider": row.provider,
            "model": row.model,
            "diagnostics": row.diagnostics_json,
            "result": row.result_json,
            "warnings": row.warnings_json,
            "error": row.error_message,
        },
        default=str,
    )
    assert _DUMMY_KEY not in serialized
    assert "Bearer" not in serialized


@pytest.mark.anyio
async def test_service_persists_failed_nvidia_run_without_fallback(tmp_path: Path) -> None:
    """Exhausted NVIDIA errors persist one sanitized failed run and never switch provider."""
    settings, session_factory, hybrid, project_id, p1, p2 = _setup_project(
        tmp_path, llm_max_retries=0
    )
    calls = {"n": 0}

    def handler(_request: httpx.Request) -> httpx.Response:
        calls["n"] += 1
        return httpx.Response(503, json={"error": {"message": f"busy with Bearer {_DUMMY_KEY}"}})

    provider = create_llm_provider(settings=settings, transport=httpx.MockTransport(handler))
    service = ResearchSynthesisService(
        settings=settings,
        llm_provider=provider,
        hybrid_search_service=hybrid,  # type: ignore[arg-type]
        session_factory_provider=lambda: session_factory,
    )

    with pytest.raises(ResearchSynthesisError) as exc_info:
        await service.execute_analysis(
            project_id,
            ResearchAnalysisRequest(research_goal=_GOAL, include_abstract_fallback=False),
        )

    # No retry budget: exactly one NVIDIA call, and no OpenRouter fallback exists.
    assert calls["n"] == 1
    assert exc_info.value.status_code == 502
    assert _DUMMY_KEY not in exc_info.value.message

    with session_factory() as db:
        rows = list(db.scalars(select(ResearchAnalysisRun)).all())
    assert len(rows) == 1
    row = rows[0]
    assert row.status == "failed"
    assert row.provider == "nvidia"
    assert row.result_json is None
    assert row.error_message is not None
    assert _DUMMY_KEY not in row.error_message
    assert "503" in row.error_message or "provider failed" in row.error_message.lower()
    assert row.diagnostics_json is not None
    assert row.diagnostics_json["provider"] == "nvidia"
    assert _DUMMY_KEY not in json.dumps(row.diagnostics_json, default=str)
