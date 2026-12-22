"""Offline tests for provider-specific temperature resolution in the V1.0 generator.

The generator must not inject `settings.llm_temperature` itself. It passes
`temperature=None` unless the caller overrides it, so each provider resolves its
own default: NVIDIA 1.0, OpenRouter 0.2, mock settings.llm_temperature.
"""

import json
from pathlib import Path
from typing import Any

import httpx
import pytest
from sqlalchemy.orm import sessionmaker

from app.core.config import Settings
from app.core.exceptions import ResearchSynthesisError
from app.database.models import Paper, PaperDocument, ResearchProject, SelectedPaper
from app.database.session import configure_database, get_session_factory, init_db
from app.llm import MockProvider
from app.llm.providers.nvidia_provider import NvidiaProvider
from app.llm.providers.openrouter_provider import OpenRouterProvider
from app.schemas.llm import LLMRequest
from app.schemas.retrieval import (
    HybridSearchHitResponse,
    HybridSearchRequest,
    HybridSearchResponse,
)
from app.synthesis.context_builder import ResearchContextBuilder
from app.synthesis.generator import ResearchLLMGenerator
from app.synthesis.retriever import ResearchEvidenceRetriever
from app.synthesis.schemas import SynthesisDiagnostics
from tests.test_nvidia_synthesis_benchmark_thinking_off import _valid_synthesis_json

_RESEARCH_GOAL = "Compare the selected works and identify limitations and research gaps."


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
        doi=f"10.1000/temp.{paper_id}",
        publication_year=2022,
    )


def _setup_bundle(tmp_path: Path):
    """Create an isolated DB with two chunked papers and return settings, factory, bundle, context."""
    settings = Settings(
        _env_file=None,
        data_dir=tmp_path / "data",
        llm_provider="mock",
        llm_temperature=0.2,
        nvidia_api_key="nvapi-temperature-test-0001",  # type: ignore[arg-type]
        nvidia_temperature=1.0,
        openrouter_api_key="sk-or-v1-temperature-test-0001",  # type: ignore[arg-type]
        openrouter_base_url="https://openrouter.ai/api/v1/chat/completions",
        research_synthesis_max_tokens=2400,
        research_synthesis_max_repair_attempts=1,
    )
    init_db(database_url=settings.database_url)
    configure_database(settings.database_url)
    session_factory: sessionmaker = get_session_factory()

    with session_factory() as db:
        project = ResearchProject(name="Temperature Project", research_topic="ML")
        db.add(project)
        db.flush()
        p1 = Paper(
            title="Machine learning and deep learning",
            normalized_title="machine learning and deep learning",
            authors=["A. Author"],
            abstract="Shallow and deep machine learning overview.",
            doi="10.1007/temp-1",
            publication_year=2021,
            source="openalex",
        )
        p2 = Paper(
            title="Causality for Machine Learning",
            normalized_title="causality for machine learning",
            authors=["B. Author"],
            abstract="Causal inference for ML.",
            doi="10.1145/temp-2",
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


async def _build_bundle(settings, session_factory, hybrid, project_id, p1_id, p2_id):
    retriever = ResearchEvidenceRetriever(
        settings=settings,
        hybrid_search_service=hybrid,  # type: ignore[arg-type]
        session_factory_provider=lambda: session_factory,
    )
    bundle = await retriever.retrieve(
        project_id,
        research_goal=_RESEARCH_GOAL,
        paper_ids=[p1_id, p2_id],
        include_abstract_fallback=False,
    )
    context = ResearchContextBuilder(settings=settings).build(bundle)
    return bundle, context


def _invalid_json_handler(captured: list[dict[str, Any]]):
    def handler(request: httpx.Request) -> httpx.Response:
        captured.append(json.loads(request.content.decode("utf-8")))
        return httpx.Response(
            200,
            json={
                "model": "unit-test/model",
                "choices": [
                    {"finish_reason": "stop", "message": {"role": "assistant", "content": "not json"}}
                ],
                "usage": {"prompt_tokens": 10, "completion_tokens": 2, "total_tokens": 12},
            },
        )

    return handler


@pytest.mark.anyio
@pytest.mark.parametrize(
    ("provider_name", "expected_temperature"),
    [("nvidia", 1.0), ("openrouter", 0.2)],
)
async def test_no_override_uses_provider_default_for_all_attempts(
    tmp_path: Path, provider_name: str, expected_temperature: float
) -> None:
    """Without an explicit override, the generator passes None and every attempt sends the provider default."""
    settings, session_factory, hybrid, project_id, p1, p2 = _setup_bundle(tmp_path)
    bundle, context = await _build_bundle(settings, session_factory, hybrid, project_id, p1, p2)

    captured: list[dict[str, Any]] = []
    transport = httpx.MockTransport(_invalid_json_handler(captured))
    provider = (
        NvidiaProvider(settings=settings, transport=transport)
        if provider_name == "nvidia"
        else OpenRouterProvider(settings=settings, transport=transport)
    )
    generator = ResearchLLMGenerator(llm_provider=provider, settings=settings)

    # Initial attempt + one repair attempt: both must carry the provider default.
    with pytest.raises(ResearchSynthesisError) as exc_info:
        await generator.generate(bundle, context)

    assert len(captured) == 2
    assert [body["temperature"] for body in captured] == [expected_temperature] * 2
    assert exc_info.value.diagnostics is not None
    assert exc_info.value.diagnostics["temperature"] == expected_temperature


@pytest.mark.anyio
@pytest.mark.parametrize("provider_name", ["nvidia", "openrouter"])
async def test_explicit_override_wins_for_all_attempts(
    tmp_path: Path, provider_name: str
) -> None:
    """An explicit generator temperature overrides the provider default on every attempt."""
    settings, session_factory, hybrid, project_id, p1, p2 = _setup_bundle(tmp_path)
    bundle, context = await _build_bundle(settings, session_factory, hybrid, project_id, p1, p2)

    captured: list[dict[str, Any]] = []
    transport = httpx.MockTransport(_invalid_json_handler(captured))
    provider = (
        NvidiaProvider(settings=settings, transport=transport)
        if provider_name == "nvidia"
        else OpenRouterProvider(settings=settings, transport=transport)
    )
    generator = ResearchLLMGenerator(
        llm_provider=provider, settings=settings, temperature=0.4
    )

    with pytest.raises(ResearchSynthesisError) as exc_info:
        await generator.generate(bundle, context)

    assert len(captured) == 2
    assert [body["temperature"] for body in captured] == [0.4, 0.4]
    assert exc_info.value.diagnostics is not None
    assert exc_info.value.diagnostics["temperature"] == 0.4


@pytest.mark.anyio
async def test_mock_provider_behaviour_and_effective_temperature(tmp_path: Path) -> None:
    """Mock gets None in the request, keeps its own 0.2 default, and honours an explicit override."""
    settings, session_factory, hybrid, project_id, p1, p2 = _setup_bundle(tmp_path)
    bundle, context = await _build_bundle(settings, session_factory, hybrid, project_id, p1, p2)

    mock_provider = MockProvider(settings=settings, response_text="not json")
    generator = ResearchLLMGenerator(llm_provider=mock_provider, settings=settings)

    with pytest.raises(ResearchSynthesisError):
        await generator.generate(bundle, context)

    assert len(mock_provider.calls) == 2
    assert [call.temperature for call in mock_provider.calls] == [None, None]

    # The mock still resolves its documented default and reports it.
    direct = await mock_provider.generate(LLMRequest(prompt="mock temperature"))
    assert direct.request_metadata["temperature"] == 0.2

    override_generator = ResearchLLMGenerator(
        llm_provider=MockProvider(settings=settings, response_text="not json"),
        settings=settings,
        temperature=0.6,
    )
    with pytest.raises(ResearchSynthesisError):
        await override_generator.generate(bundle, context)
    override_provider = override_generator.llm_provider
    assert [call.temperature for call in override_provider.calls] == [0.6, 0.6]


@pytest.mark.anyio
async def test_successful_synthesis_reports_effective_temperature(tmp_path: Path) -> None:
    """A valid answer reports the resolved temperature, not None, to diagnostics."""
    settings, session_factory, hybrid, project_id, p1, p2 = _setup_bundle(tmp_path)
    bundle, context = await _build_bundle(settings, session_factory, hybrid, project_id, p1, p2)

    valid_json = _valid_synthesis_json(p1, p2)

    def handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "model": "private/nvidia/nemotron-3.5-super-120b-a12b",
                "choices": [
                    {
                        "finish_reason": "stop",
                        "message": {"role": "assistant", "content": valid_json},
                    }
                ],
                "usage": {
                    "prompt_tokens": 100,
                    "completion_tokens": 200,
                    "total_tokens": 300,
                    "completion_tokens_details": {"reasoning_tokens": 0},
                },
            },
        )

    provider = NvidiaProvider(
        settings=settings, transport=httpx.MockTransport(handler)
    )
    generator = ResearchLLMGenerator(llm_provider=provider, settings=settings)

    package = await generator.generate(bundle, context)

    assert package.provider == "nvidia"
    assert package.temperature == 1.0
    assert package.repair_attempts_used == 0

    diagnostics = SynthesisDiagnostics(
        provider=package.provider,
        model=package.model,
        prompt_version=package.prompt_version,
        max_tokens_budget=package.max_tokens_budget,
        temperature=package.temperature,
    )
    assert diagnostics.temperature == 1.0


def test_invalid_explicit_temperature_still_rejected(tmp_path: Path) -> None:
    """Explicit temperatures outside 0..2 fail fast."""
    settings = Settings(_env_file=None, data_dir=tmp_path / "data")
    provider = MockProvider(settings=settings)
    with pytest.raises(Exception):
        ResearchLLMGenerator(llm_provider=provider, settings=settings, temperature=2.5)
