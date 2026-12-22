"""Offline NVIDIA integration tests for the existing Version 2.0 multi-agent workflow.

Every HTTP call is answered by ``httpx.MockTransport``. No live NVIDIA or
OpenRouter request is made, and only a dummy test key is used.

These tests assert the workflow temperature policy: ``BaseStructuredAgent``
sends ``temperature=None`` unless an explicit override is provided, so each
provider resolves its own default (NVIDIA 1.0, OpenRouter 0.2, mock
``settings.llm_temperature``).
"""

import asyncio
import json
import re
import time
from pathlib import Path
from typing import Any, Callable

import httpx
import pytest
from fastapi.testclient import TestClient
from sqlalchemy import select
from sqlalchemy.orm import sessionmaker

from app.agents import (
    ComparisonAgent,
    EvidenceCitationAgent,
    MultiAgentWorkflowRequest,
    PaperAnalysisAgent,
    ResearchGapAgent,
    ResearchOrchestrator,
)
from app.agents.literature_reviewer import LiteratureReviewAgent
from app.agents.planner import ResearchPlannerAgent
from app.agents.registry import TrustedEvidenceRegistry
from app.agents.schemas import (
    CandidateEvidence,
    EvidenceRef,
    LiteratureReviewOutput,
    PaperOverview,
    ReviewSection,
)
from app.api.deps import get_research_orchestrator
from app.core.config import Settings, get_settings
from app.core.exceptions import (
    AgentExecutionError,
    EvidenceRegistryError,
    LLMConfigurationError,
)
from app.database.models import (
    Paper,
    PaperDocument,
    ResearchProject,
    SelectedPaper,
    WorkflowRun,
)
from app.database.session import configure_database, get_session_factory, init_db
from app.ingestion.chunker import ChunkPaperMetadata, SentenceChunker
from app.ingestion.text_cleaner import CleanedPage
from app.llm import MockProvider, NvidiaProvider, create_llm_provider
from app.llm.base import BaseLLMProvider
from app.main import create_app
from app.schemas.llm import LLMRequest, LLMResponse
from app.schemas.retrieval import (
    HybridSearchHitResponse,
    HybridSearchRequest,
    HybridSearchResponse,
)

_DUMMY_KEY = "nvapi-workflow-integration-secret-0001"
_MODEL = "nvidia/nemotron-3.5-super-vl-120b-a12b"
_RETURNED_MODEL = "private/nvidia/nemotron-3.5-super-120b-a12b"
_ENDPOINT = "https://integrate.api.nvidia.com/v1/chat/completions"
_GOAL = "Compare dense and lexical retrieval on recall and memory."


def _make_settings(tmp_path: Path, **overrides: Any) -> Settings:
    """Create isolated offline Settings that never read backend/.env."""
    base: dict[str, Any] = {
        "_env_file": None,
        "data_dir": tmp_path / "data",
        "llm_provider": "nvidia",
        "nvidia_api_key": _DUMMY_KEY,
        "nvidia_model": _MODEL,
        "nvidia_temperature": 1.0,
        "nvidia_top_p": 0.95,
        "nvidia_timeout_seconds": 30.0,
        "nvidia_enable_thinking": False,
        "llm_temperature": 0.2,
        "llm_max_retries": 0,
        "workflow_agent_max_tokens": 900,
        "workflow_max_repair_attempts": 0,
        "workflow_max_concurrent_llm_calls": 2,
    }
    base.update(overrides)
    return Settings(**base)  # type: ignore[arg-type]


def _seed_workspace(
    tmp_path: Path,
    **overrides: Any,
) -> tuple[Settings, sessionmaker, int]:
    """Seed an isolated SQLite DB with two selected chunked papers."""
    settings = _make_settings(tmp_path, **overrides)
    init_db(database_url=settings.database_url)
    configure_database(settings.database_url)
    session_factory = get_session_factory()
    chunker = SentenceChunker(settings=settings)

    with session_factory() as db:
        project = ResearchProject(
            name="NVIDIA Workflow Integration Project",
            research_topic="Dense and lexical retrieval",
        )
        db.add(project)
        db.flush()

        specs = [
            {
                "title": "Dense Passage Retrieval",
                "a": "Author One",
                "doi": "10.1000/dpr",
                "year": 2020,
                "chunk": "Dense retrieval achieves 78.4 percent recall on Natural Questions benchmarks.",
            },
            {
                "title": "Sparse Retrieval Baseline",
                "a": "Author Two",
                "doi": "10.1000/bm25",
                "year": 2021,
                "chunk": "Lexical BM25 search handles rare entity identifiers efficiently.",
            },
        ]
        for spec in specs:
            paper = Paper(
                title=spec["title"],
                normalized_title=spec["title"].lower(),
                authors=[spec["a"]],
                doi=spec["doi"],
                publication_year=spec["year"],
                source="openalex",
            )
            db.add(paper)
            db.flush()
            db.add(SelectedPaper(project_id=project.id, paper_id=paper.id, is_selected=True))

            cleaned_pages = [
                CleanedPage(page_number=1, text=spec["chunk"], char_count=len(spec["chunk"]))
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
    """Deterministic offline hybrid search stub that returns one extra paper-1 chunk."""

    def __init__(self) -> None:
        self.calls: list[tuple[int, HybridSearchRequest]] = []

    async def hybrid_search(
        self, project_id: int, request: HybridSearchRequest
    ) -> HybridSearchResponse:
        self.calls.append((project_id, request))
        hits: list[HybridSearchHitResponse] = []
        if request.query == "dense retrieval memory":
            hits.append(
                HybridSearchHitResponse(
                    rank=1,
                    chunk_id="p1-planner-extra",
                    paper_id=1,
                    chunk_index=9,
                    text="FAISS HNSW dense index consumes 14 GB memory.",
                    rrf_score=0.031,
                    page_start=5,
                    page_end=5,
                    title="Dense Passage Retrieval",
                    doi="10.1000/dpr",
                    publication_year=2020,
                    source="openalex",
                )
            )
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


def _nvidia_body(content: str) -> dict[str, Any]:
    """Deterministic NVIDIA Chat Completions response body."""
    return {
        "id": "chatcmpl-workflow-offline",
        "model": _RETURNED_MODEL,
        "choices": [
            {
                "finish_reason": "stop",
                "message": {"role": "assistant", "content": content},
            }
        ],
        "usage": {
            "prompt_tokens": 500,
            "completion_tokens": 200,
            "total_tokens": 700,
            "completion_tokens_details": {"reasoning_tokens": 0},
        },
    }


def _default_content(system: str, user: str) -> str:
    """Return a deterministic schema-valid agent response for each system prompt."""
    if "You are the Research Planner Agent" in system:
        return json.dumps(
            {
                "refined_goal": "Compare dense and lexical retrieval on recall and memory",
                "sub_questions": ["What recall and memory costs are reported?"],
                "comparison_dimensions": ["Recall", "Memory Overhead"],
                "retrieval_queries": [
                    {
                        "query": "dense retrieval memory",
                        "rationale": "Fetch extra memory evidence",
                        "target_paper_ids": [1],
                    }
                ],
                "review_outline_sections": ["Dense vs Lexical Findings"],
            }
        )

    if "You are the Paper Analysis Agent" in system:
        pid_match = re.search(r"Paper ID: (\d+)", user)
        assert pid_match is not None, "Paper ID missing from paper analysis prompt"
        pid = int(pid_match.group(1))
        if pid == 1:
            return json.dumps(
                {
                    "paper_id": 1,
                    "title": "Dense Passage Retrieval",
                    "evidence_coverage": "full_text",
                    "objective": "Evaluate dense retrieval recall and index memory.",
                    "methodology": "Dual encoder with a FAISS dense index.",
                    "datasets_and_benchmarks": ["Natural Questions"],
                    "metrics_and_results": ["78.4% recall", "14 GB index memory"],
                    "key_findings": [
                        {
                            "claim_id": "CLM-P1-1",
                            "statement": "DPR reaches 78.4% recall with 14 GB index memory.",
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
        return json.dumps(
            {
                "paper_id": 2,
                "title": "Sparse Retrieval Baseline",
                "evidence_coverage": "full_text",
                "objective": "Evaluate lexical retrieval on rare terms.",
                "methodology": "BM25 ranking over an inverted index.",
                "datasets_and_benchmarks": [],
                "metrics_and_results": [],
                "key_findings": [
                    {
                        "claim_id": "CLM-P2-1",
                        "statement": "BM25 handles rare lexical identifiers.",
                        "citations": [{"source_id": "PAPER-2-S1", "paper_id": 2}],
                    }
                ],
                "interpretations": [],
                "limitations": [],
                "evidence_notes": [],
                "cited_source_ids": ["PAPER-2-S1"],
            }
        )

    if "You are the Comparison Agent" in system:
        return json.dumps(
            {
                "dimension_comparisons": [
                    {
                        "dimension": "Recall",
                        "synthesis": "Dense retrieval leads on semantic recall.",
                        "paper_entries": [
                            {
                                "paper_id": 1,
                                "summary": "78.4% recall on Natural Questions.",
                                "citations": [{"source_id": "PAPER-1-S1", "paper_id": 1}],
                            },
                            {
                                "paper_id": 2,
                                "summary": "Strong on rare lexical terms.",
                                "citations": [{"source_id": "PAPER-2-S1", "paper_id": 2}],
                            },
                        ],
                        "agreements": [],
                        "contradictions": [],
                    }
                ],
                "cross_paper_themes": [
                    {
                        "claim_id": "CLM-CMP-1",
                        "statement": "Dense and sparse retrieval are complementary.",
                        "citations": [
                            {"source_id": "PAPER-1-S1", "paper_id": 1},
                            {"source_id": "PAPER-2-S1", "paper_id": 2},
                        ],
                    }
                ],
                "methodological_tradeoffs": [],
            }
        )

    if "You are the Research Gap Agent" in system:
        return json.dumps(
            {
                "candidate_gaps": [
                    {
                        "gap_id": "GAP-1",
                        "title": "Hybrid memory benchmarks needed",
                        "description": "Memory tradeoffs for hybrid indexes are understudied.",
                        "gap_category": "empirical_evaluation",
                        "supporting_claims": [
                            {
                                "claim_id": "CLM-GAP-1",
                                "statement": "Hybrid index memory cost is not measured.",
                                "citations": [
                                    {"source_id": "PAPER-1-S2", "paper_id": 1}
                                ],
                            }
                        ],
                        "related_paper_ids": [1, 2],
                        "suggested_direction": "Benchmark quantized hybrid indexes.",
                        "is_verified_finding": False,
                    }
                ],
                "evidence_insufficiencies": ["No shared benchmark across papers."],
            }
        )

    if "For each claim listed in <CLAIMS_TO_AUDIT>" in system:
        parsed = re.findall(r"claim_id=([^\s|]+) \| origin_stage=([a-z_]+)", user)
        assessments: list[dict[str, Any]] = []
        for claim_id, origin_stage in parsed:
            if claim_id == "CLM-CMP-1":
                status = "partially_supported"
            elif claim_id == "CLM-GAP-1":
                status = "uncertain"
            else:
                status = "supported"
            assessments.append(
                {
                    "claim_id": claim_id,
                    "origin_stage": origin_stage,
                    "support_status": status,
                    "support_rationale": "Assessed against the cited trusted evidence.",
                }
            )
        return json.dumps({"assessments": assessments})

    if "You are the Literature Review Agent" in system:
        verified_match = re.search(
            r"Verified Claim IDs \(safe for verified_claims_used\): ([^\n]+)", user
        )
        verified_ids: list[str] = []
        if verified_match is not None:
            verified_ids = [
                item.strip()
                for item in verified_match.group(1).split(",")
                if item.strip() and item.strip() != "none"
            ]
        return json.dumps(
            {
                "title": "Structured Review of Dense and Lexical Retrieval",
                "executive_summary": (
                    "DPR reaches 78.4% recall [PAPER-1-S1] with 14 GB index memory [PAPER-1-S2]."
                ),
                "research_background_and_scope": (
                    "Compares dense and lexical retrieval across the selected papers."
                ),
                "thematic_sections": [
                    {
                        "heading": "Dense vs Lexical Findings",
                        "narrative": (
                            "Dense retrieval reaches 78.4% recall [PAPER-1-S1] [PAPER-1-S2], "
                            "while BM25 covers rare terms [PAPER-2-S1]."
                        ),
                        "verified_claims_used": verified_ids,
                        "cited_source_ids": [
                            "PAPER-1-S1",
                            "PAPER-1-S2",
                            "PAPER-2-S1",
                        ],
                    }
                ],
                "comparison_synthesis": "Dense retrieval trades memory for semantic recall.",
                "findings_and_disagreements": (
                    "The comparison theme is partially supported by the audit."
                ),
                "evidence_limitations": [],
            }
        )

    raise AssertionError(f"Unexpected system prompt in offline NVIDIA test: {system[:120]}")


def _make_provider(
    settings: Settings,
    captured: list[dict[str, Any]],
    *,
    content_override: Callable[[str, str], str] | None = None,
    response_status: int | None = None,
) -> NvidiaProvider:
    """Build NvidiaProvider via the real factory with an offline MockTransport."""

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        messages = body["messages"]
        system = messages[0]["content"]
        user = messages[1]["content"]
        captured.append(
            {
                "url": str(request.url),
                "method": request.method,
                "headers": {k.lower(): v for k, v in request.headers.items()},
                "body": body,
                "system": system,
                "user": user,
            }
        )
        if response_status is not None:
            return httpx.Response(
                response_status,
                json={"error": {"message": "offline simulated upstream failure"}},
            )
        content = (
            content_override(system, user)
            if content_override is not None
            else _default_content(system, user)
        )
        return httpx.Response(200, json=_nvidia_body(content))

    provider = create_llm_provider(
        settings=settings,
        transport=httpx.MockTransport(handler),
    )
    assert isinstance(provider, NvidiaProvider)
    return provider


async def _no_sleep(_seconds: float) -> None:
    """Avoid real retry backoff delays in offline tests."""
    return None


class _DelayedNvidiaTransport(httpx.AsyncBaseTransport):
    """Offline async transport that delays planner response then answers with valid NVIDIA JSON."""

    def __init__(self, delay: float) -> None:
        self.delay = delay

    async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
        await asyncio.sleep(self.delay)
        body = json.loads(request.content.decode("utf-8"))
        system = body["messages"][0]["content"]
        user = body["messages"][1]["content"]
        return httpx.Response(200, json=_nvidia_body(_default_content(system, user)))


class _SlowTimeoutTransport(httpx.AsyncBaseTransport):
    """Offline async transport that outlasts the provider HTTP timeout."""

    def __init__(self, delay: float) -> None:
        self.delay = delay
        self.requests: list[httpx.Request] = []

    async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        await asyncio.sleep(self.delay)
        raise httpx.ReadTimeout("simulated NVIDIA timeout", request=request)


class _DeadlineRecorderProvider(BaseLLMProvider):
    """Offline NVIDIA-like provider that records deadline/history kwargs and sleeps."""

    def __init__(self, settings: Settings, delay: float = 0.06) -> None:
        super().__init__(settings=settings)
        self.delay = delay
        self.seen_deadline: float | None = None
        self.seen_attempt_history: list[dict[str, Any]] | None = None

    @property
    def provider_name(self) -> str:
        return "nvidia"

    @property
    def default_model(self) -> str:
        return _MODEL

    async def generate(
        self,
        request: LLMRequest,
        *,
        deadline_monotonic: float | None = None,
        attempt_history: list[dict[str, Any]] | None = None,
    ) -> LLMResponse:
        self.seen_deadline = deadline_monotonic
        self.seen_attempt_history = attempt_history
        await asyncio.sleep(self.delay)
        return LLMResponse(
            text=_default_content(request.system_instruction or "", request.prompt),
            provider="nvidia",
            model=_MODEL,
            is_mock=False,
        )


def _stage_label(system: str) -> str:
    """Map an agent system prompt to a stable stage label."""
    if "You are the Research Planner Agent" in system:
        return "research_planner"
    if "You are the Paper Analysis Agent" in system:
        return "paper_analysis"
    if "You are the Comparison Agent" in system:
        return "comparison"
    if "You are the Research Gap Agent" in system:
        return "research_gap"
    if "For each claim listed in <CLAIMS_TO_AUDIT>" in system:
        return "evidence_citation"
    if "You are the Literature Review Agent" in system:
        return "literature_review"
    raise AssertionError(f"Unrecognized system prompt: {system[:100]}")


def _assert_nvidia_request_contract(
    captured: list[dict[str, Any]],
    settings: Settings,
) -> None:
    """Assert every captured request used the offline NVIDIA endpoint and contract."""
    assert captured, "Expected at least one NVIDIA request"
    for entry in captured:
        assert entry["url"] == _ENDPOINT
        assert entry["method"] == "POST"
        assert entry["headers"]["authorization"] == f"Bearer {_DUMMY_KEY}"
        body = entry["body"]
        assert body["model"] == _MODEL
        assert body["stream"] is False
        assert body["temperature"] == settings.nvidia_temperature
        assert body["top_p"] == settings.nvidia_top_p
        stage = _stage_label(entry["system"])
        expected_max_tokens = (
            settings.workflow_research_gap_max_tokens
            if stage == "research_gap"
            else settings.workflow_agent_max_tokens
        )
        assert body["max_tokens"] == expected_max_tokens
        assert body["chat_template_kwargs"] == {"enable_thinking": False}
        assert "reasoning" not in body
        assert "reasoning_effort" not in body


def test_provider_factory_selects_nvidia_and_never_falls_back(tmp_path: Path) -> None:
    """Factory returns NvidiaProvider for LLM_PROVIDER=nvidia and never substitutes."""
    settings = _make_settings(tmp_path)
    provider = create_llm_provider(settings=settings)
    assert isinstance(provider, NvidiaProvider)
    assert provider.provider_name == "nvidia"
    assert provider.default_model == _MODEL

    no_key_settings = Settings(
        _env_file=None,
        data_dir=tmp_path / "no_key",
        llm_provider="nvidia",
        nvidia_api_key=None,
    )
    with pytest.raises(LLMConfigurationError, match="NVIDIA_API_KEY"):
        create_llm_provider(settings=no_key_settings)

    with pytest.raises(LLMConfigurationError, match="Unsupported LLM provider"):
        create_llm_provider(settings=settings, provider_name="unknown-provider")


def test_orchestrator_supplies_nvidia_provider_to_all_six_agents_and_internal_helpers(
    tmp_path: Path,
) -> None:
    """Orchestrator uses the factory and passes one NVIDIA provider to all agents and helpers."""
    settings = _make_settings(tmp_path)
    provider = _make_provider(settings, captured=[])

    orchestrator = ResearchOrchestrator(settings=settings, llm_provider=provider)
    all_agents = (
        orchestrator.planner_agent,
        orchestrator.paper_analysis_agent,
        orchestrator.comparison_agent,
        orchestrator.research_gap_agent,
        orchestrator.citation_agent,
        orchestrator.literature_review_agent,
    )
    for agent in all_agents:
        assert agent.llm_provider is provider
        assert isinstance(agent.llm_provider, NvidiaProvider)
        expected_max_tokens = (
            settings.workflow_research_gap_max_tokens
            if agent is orchestrator.research_gap_agent
            else settings.workflow_agent_max_tokens
        )
        assert agent.max_tokens == expected_max_tokens
        assert agent.temperature is None

    # Internal helper agents must use the same NVIDIA provider and temperature policy.
    assert orchestrator.citation_agent._support_assessor.llm_provider is provider
    assert orchestrator.literature_review_agent._synthesizer.llm_provider is provider
    assert orchestrator.citation_agent._support_assessor.temperature is None
    assert orchestrator.literature_review_agent._synthesizer.temperature is None
    assert isinstance(
        orchestrator.citation_agent._support_assessor.llm_provider, NvidiaProvider
    )
    assert isinstance(
        orchestrator.literature_review_agent._synthesizer.llm_provider, NvidiaProvider
    )

    # With no explicit provider, the orchestrator builds NVIDIA through the shared factory.
    factory_orchestrator = ResearchOrchestrator(settings=settings)
    assert isinstance(factory_orchestrator.llm_provider, NvidiaProvider)
    assert factory_orchestrator.planner_agent.llm_provider is factory_orchestrator.llm_provider
    assert factory_orchestrator.paper_analysis_agent.llm_provider is factory_orchestrator.llm_provider
    assert factory_orchestrator.comparison_agent.llm_provider is factory_orchestrator.llm_provider
    assert factory_orchestrator.research_gap_agent.llm_provider is factory_orchestrator.llm_provider
    assert factory_orchestrator.citation_agent.llm_provider is factory_orchestrator.llm_provider
    assert (
        factory_orchestrator.literature_review_agent.llm_provider
        is factory_orchestrator.llm_provider
    )


@pytest.mark.anyio
async def test_research_gap_uses_separate_3200_budget_and_explicit_override_is_respected(
    tmp_path: Path,
) -> None:
    """Gap analyst gets 3200 tokens; other agents keep 1800; explicit overrides stay intact."""
    settings, session_factory, project_id = _seed_workspace(
        tmp_path,
        workflow_agent_max_tokens=1800,
        workflow_research_gap_max_tokens=3200,
    )
    captured: list[dict[str, Any]] = []
    provider = _make_provider(settings, captured)
    orchestrator = ResearchOrchestrator(
        settings=settings,
        llm_provider=provider,
        hybrid_search_service=_FakeHybridSearchService(),  # type: ignore[arg-type]
        session_factory_provider=lambda: session_factory,
    )

    assert orchestrator.research_gap_agent.max_tokens == 3200
    for agent in (
        orchestrator.planner_agent,
        orchestrator.paper_analysis_agent,
        orchestrator.comparison_agent,
        orchestrator.citation_agent,
        orchestrator.literature_review_agent,
    ):
        assert agent.max_tokens == 1800

    result = await orchestrator.run(
        project_id, MultiAgentWorkflowRequest(research_goal=_GOAL)
    )
    assert result.status == "completed"
    for entry in captured:
        stage = _stage_label(entry["system"])
        expected = 3200 if stage == "research_gap" else 1800
        assert entry["body"]["max_tokens"] == expected
    assert result.diagnostics.resource_limits.agent_max_tokens == 1800
    assert result.diagnostics.resource_limits.research_gap_max_tokens == 3200

    override_provider = _make_provider(settings, [])
    override_orchestrator = ResearchOrchestrator(
        settings=settings,
        llm_provider=override_provider,
        research_gap_agent=ResearchGapAgent(
            llm_provider=override_provider,
            settings=settings,
            max_tokens=1234,
        ),
        planner_agent=ResearchPlannerAgent(
            llm_provider=override_provider,
            settings=settings,
            max_tokens=777,
        ),
    )
    assert override_orchestrator.research_gap_agent.max_tokens == 1234
    assert override_orchestrator.planner_agent.max_tokens == 777


@pytest.mark.anyio
async def test_agent_requests_use_nvidia_temperature_and_agent_token_budget(
    tmp_path: Path,
) -> None:
    """Agents send temperature=None, so NVIDIA resolves nvidia_temperature (1.0 default)."""
    captured: list[dict[str, Any]] = []

    async def _run_planner(
        settings: Settings, *, temperature: float | None = None
    ) -> None:
        provider = _make_provider(settings, captured)
        registry = TrustedEvidenceRegistry()
        registry.register_batch(
            [
                CandidateEvidence(
                    paper_id=1,
                    chunk_id="p1-chunk-1",
                    chunk_index=0,
                    text="Dense retrieval evidence text.",
                    title="Dense Passage Retrieval",
                )
            ],
            batch_name="initial",
        )
        agent = ResearchPlannerAgent(
            llm_provider=provider, settings=settings, temperature=temperature
        )
        planner_input = agent.build_input(
            project_id=1,
            research_goal=_GOAL,
            selected_papers=[PaperOverview(paper_id=1, title="Dense Passage Retrieval")],
            registry=registry,
        )
        await agent.run(planner_input)

    default_like = _make_settings(
        tmp_path / "default_like",
        llm_temperature=0.2,
        nvidia_temperature=1.0,
        workflow_agent_max_tokens=900,
    )
    await _run_planner(default_like)
    body = captured[-1]["body"]
    assert default_like.llm_temperature == 0.2
    assert default_like.nvidia_temperature == 1.0
    assert body["temperature"] == 1.0
    assert body["max_tokens"] == 900
    assert body["top_p"] == 0.95
    assert body["chat_template_kwargs"] == {"enable_thinking": False}

    tuned = _make_settings(
        tmp_path / "tuned",
        llm_temperature=0.2,
        nvidia_temperature=0.7,
        workflow_agent_max_tokens=1500,
    )
    await _run_planner(tuned)
    body = captured[-1]["body"]
    assert body["temperature"] == 0.7
    assert body["max_tokens"] == 1500

    override = _make_settings(tmp_path / "override")
    await _run_planner(override, temperature=0.4)
    body = captured[-1]["body"]
    assert body["temperature"] == 0.4
    assert body["max_tokens"] == 900


@pytest.mark.anyio
async def test_all_six_agents_and_internal_helpers_use_nvidia_default_and_explicit_override(
    tmp_path: Path,
) -> None:
    """All six agents and both internal helpers get NVIDIA 1.0 by default and keep overrides."""
    settings, session_factory, project_id = _seed_workspace(tmp_path)
    captured: list[dict[str, Any]] = []
    provider = _make_provider(settings, captured)
    orchestrator = ResearchOrchestrator(
        settings=settings,
        llm_provider=provider,
        hybrid_search_service=_FakeHybridSearchService(),  # type: ignore[arg-type]
        session_factory_provider=lambda: session_factory,
    )

    agents = [
        orchestrator.planner_agent,
        orchestrator.paper_analysis_agent,
        orchestrator.comparison_agent,
        orchestrator.research_gap_agent,
        orchestrator.citation_agent,
        orchestrator.literature_review_agent,
    ]
    helpers = [
        orchestrator.citation_agent._support_assessor,
        orchestrator.literature_review_agent._synthesizer,
    ]
    for agent in agents + helpers:
        assert agent.temperature is None
        expected_max_tokens = (
            settings.workflow_research_gap_max_tokens
            if agent is orchestrator.research_gap_agent
            else settings.workflow_agent_max_tokens
        )
        assert agent.max_tokens == expected_max_tokens
        assert agent.llm_provider is provider

    result = await orchestrator.run(
        project_id, MultiAgentWorkflowRequest(research_goal=_GOAL)
    )
    assert result.status == "completed"
    labels = [_stage_label(entry["system"]) for entry in captured]
    assert labels.count("research_planner") == 1
    assert labels.count("paper_analysis") == 2
    assert labels.count("comparison") == 1
    assert labels.count("research_gap") == 1
    assert labels.count("evidence_citation") == 1
    assert labels.count("literature_review") == 1
    assert len(captured) == 7
    assert all(entry["body"]["temperature"] == 1.0 for entry in captured)
    for trace in result.diagnostics.stage_traces:
        assert trace.provider == "nvidia"

    # Explicit temperature overrides on every agent and helper are preserved.
    override_captured: list[dict[str, Any]] = []
    override_provider = _make_provider(settings, override_captured)

    def _agent_kwargs() -> dict[str, Any]:
        return {"llm_provider": override_provider, "settings": settings, "temperature": 0.4}

    override_orchestrator = ResearchOrchestrator(
        settings=settings,
        llm_provider=override_provider,
        hybrid_search_service=_FakeHybridSearchService(),  # type: ignore[arg-type]
        session_factory_provider=lambda: session_factory,
        planner_agent=ResearchPlannerAgent(**_agent_kwargs()),
        paper_analysis_agent=PaperAnalysisAgent(**_agent_kwargs()),
        comparison_agent=ComparisonAgent(**_agent_kwargs()),
        research_gap_agent=ResearchGapAgent(**_agent_kwargs()),
        citation_agent=EvidenceCitationAgent(**_agent_kwargs()),
        literature_review_agent=LiteratureReviewAgent(**_agent_kwargs()),
    )
    override_agents = [
        override_orchestrator.planner_agent,
        override_orchestrator.paper_analysis_agent,
        override_orchestrator.comparison_agent,
        override_orchestrator.research_gap_agent,
        override_orchestrator.citation_agent,
        override_orchestrator.literature_review_agent,
        override_orchestrator.citation_agent._support_assessor,
        override_orchestrator.literature_review_agent._synthesizer,
    ]
    for agent in override_agents:
        assert agent.temperature == 0.4

    override_result = await override_orchestrator.run(
        project_id, MultiAgentWorkflowRequest(research_goal=_GOAL)
    )
    assert override_result.status == "completed"
    assert len(override_captured) == 7
    assert all(entry["body"]["temperature"] == 0.4 for entry in override_captured)


@pytest.mark.anyio
async def test_workflow_agents_keep_openrouter_default_and_mock_behaviour(
    tmp_path: Path,
) -> None:
    """OpenRouter agents resolve llm_temperature (0.2); mock sees None and keeps its default."""
    registry = TrustedEvidenceRegistry()
    registry.register_batch(
        [
            CandidateEvidence(
                paper_id=1,
                chunk_id="p1-chunk-1",
                chunk_index=0,
                text="Dense retrieval evidence text.",
                title="Dense Passage Retrieval",
            )
        ],
        batch_name="initial",
    )

    # OpenRouter: temperature=None in the agent request resolves to llm_temperature 0.2.
    openrouter_settings = _make_settings(
        tmp_path / "openrouter",
        llm_provider="openrouter",
        llm_temperature=0.2,
        nvidia_temperature=1.0,
        openrouter_api_key="sk-or-v1-workflow-temperature-0001",  # type: ignore[arg-type]
        openrouter_base_url="https://openrouter.ai/api/v1/chat/completions",
    )
    openrouter_captured: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        openrouter_captured.append(body)
        system = body["messages"][0]["content"]
        user = body["messages"][1]["content"]
        return httpx.Response(
            200,
            json={
                "model": "openrouter/free",
                "choices": [
                    {
                        "finish_reason": "stop",
                        "message": {
                            "role": "assistant",
                            "content": _default_content(system, user),
                        },
                    }
                ],
                "usage": {
                    "prompt_tokens": 10,
                    "completion_tokens": 5,
                    "total_tokens": 15,
                },
            },
        )

    openrouter_provider = create_llm_provider(
        settings=openrouter_settings,
        transport=httpx.MockTransport(handler),
    )
    openrouter_agent = ResearchPlannerAgent(
        llm_provider=openrouter_provider, settings=openrouter_settings
    )
    assert openrouter_agent.temperature is None
    planner_input = openrouter_agent.build_input(
        project_id=1,
        research_goal=_GOAL,
        selected_papers=[PaperOverview(paper_id=1, title="Dense Passage Retrieval")],
        registry=registry,
    )
    openrouter_result = await openrouter_agent.run(planner_input)
    assert openrouter_result.trace.provider == "openrouter"
    assert len(openrouter_captured) == 1
    assert openrouter_captured[0]["temperature"] == 0.2

    # Mock: the agent still sends None and the mock keeps llm_temperature (0.2 default).
    mock_settings = _make_settings(
        tmp_path / "mock",
        llm_provider="mock",
        llm_temperature=0.2,
        nvidia_temperature=1.0,
    )
    mock_provider = MockProvider(
        settings=mock_settings,
        response_factory=lambda request, _model: _default_content(
            request.system_instruction or "", request.prompt
        ),
    )
    mock_agent = ResearchPlannerAgent(
        llm_provider=mock_provider, settings=mock_settings
    )
    assert mock_agent.temperature is None
    mock_result = await mock_agent.run(planner_input)
    assert mock_result.trace.provider == "mock"
    assert mock_result.trace.is_mock is True
    assert [call.temperature for call in mock_provider.calls] == [None]
    assert mock_provider.resolve_temperature(mock_provider.calls[0]) == 0.2

    override_mock_agent = ResearchPlannerAgent(
        llm_provider=MockProvider(
            settings=mock_settings,
            response_factory=lambda request, _model: _default_content(
                request.system_instruction or "", request.prompt
            ),
        ),
        settings=mock_settings,
        temperature=0.6,
    )
    assert override_mock_agent.temperature == 0.6
    await override_mock_agent.run(planner_input)
    assert [
        call.temperature for call in override_mock_agent.llm_provider.calls
    ] == [0.6]


@pytest.mark.anyio
async def test_nvidia_workflow_runs_all_six_agents_in_dependency_order_with_shared_registry(
    tmp_path: Path,
) -> None:
    """Full six-agent workflow through NvidiaProvider keeps order, registry, and citation rules."""
    settings, session_factory, project_id = _seed_workspace(tmp_path)
    captured: list[dict[str, Any]] = []
    provider = _make_provider(settings, captured)
    hybrid = _FakeHybridSearchService()

    orchestrator = ResearchOrchestrator(
        settings=settings,
        llm_provider=provider,
        hybrid_search_service=hybrid,  # type: ignore[arg-type]
        session_factory_provider=lambda: session_factory,
    )
    result = await orchestrator.run(
        project_id,
        MultiAgentWorkflowRequest(research_goal=_GOAL),
    )

    # 1. Successful workflow result and diagnostics.
    assert result.status == "completed"
    assert result.selected_paper_ids == [1, 2]
    assert result.failed_paper_ids == []
    assert result.insufficient_paper_ids == []
    assert result.registry_frozen is True
    assert result.registered_evidence_count == 3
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

    # 2. All seven LLM calls (including internal helper agents) used NVIDIA only.
    labels = [_stage_label(entry["system"]) for entry in captured]
    assert labels.count("research_planner") == 1
    assert labels.count("paper_analysis") == 2
    assert labels.count("comparison") == 1
    assert labels.count("research_gap") == 1
    assert labels.count("evidence_citation") == 1
    assert labels.count("literature_review") == 1
    assert len(captured) == 7

    # 3. Dependency order: planner -> analysis -> comparison -> gap -> audit -> review.
    assert labels[0] == "research_planner"
    last_analysis = max(i for i, label in enumerate(labels) if label == "paper_analysis")
    assert last_analysis < labels.index("comparison")
    assert labels.index("comparison") < labels.index("research_gap")
    assert labels.index("research_gap") < labels.index("evidence_citation")
    assert labels.index("evidence_citation") < labels.index("literature_review")

    assert result.diagnostics.total_llm_calls == 7
    assert result.diagnostics.usage_reported_calls == 7
    assert result.diagnostics.total_prompt_tokens == 3500
    assert result.diagnostics.total_completion_tokens == 1400
    assert result.diagnostics.total_tokens == 4900
    assert result.diagnostics.models_used == [_RETURNED_MODEL]
    assert result.diagnostics.resource_limits.agent_max_tokens == 900
    assert result.diagnostics.resource_limits.research_gap_max_tokens == 3200
    for trace in result.diagnostics.stage_traces:
        assert trace.provider == "nvidia"
        assert trace.requested_model == _MODEL
        assert trace.actual_model == _RETURNED_MODEL
        assert trace.is_mock is False

    # 4. NVIDIA request contract: model, top_p, thinking off, agent token budget.
    _assert_nvidia_request_contract(captured, settings)
    assert settings.nvidia_temperature == 1.0
    assert settings.llm_temperature == 0.2

    # 5. Shared TrustedEvidenceRegistry feeds planner retrieval and every downstream prompt.
    assert len(hybrid.calls) == 1
    assert hybrid.calls[0][0] == project_id
    assert hybrid.calls[0][1].query == "dense retrieval memory"
    assert hybrid.calls[0][1].paper_ids == [1]

    planner_entry = captured[0]
    assert "PAPER-1-S1, PAPER-2-S1" in planner_entry["user"]

    analysis_entries = [e for e in captured if _stage_label(e["system"]) == "paper_analysis"]
    paper1_entry = next(e for e in analysis_entries if "Paper ID: 1" in e["user"])
    paper2_entry = next(e for e in analysis_entries if "Paper ID: 2" in e["user"])
    assert "[PAPER-1-S1]" in paper1_entry["user"]
    assert "[PAPER-1-S2]" in paper1_entry["user"]
    assert "[PAPER-2-S1]" in paper2_entry["user"]
    assert "[PAPER-2-S1]" not in paper1_entry["user"]

    comparison_entry = next(e for e in captured if _stage_label(e["system"]) == "comparison")
    assert "[PAPER-1-S1]" in comparison_entry["user"]
    assert "[PAPER-2-S1]" in comparison_entry["user"]

    # 6. Intermediate outputs are passed to downstream agents.
    assert "CLM-P1-1" in comparison_entry["user"]
    assert "DPR reaches 78.4% recall with 14 GB index memory." in comparison_entry["user"]

    gap_entry = next(e for e in captured if _stage_label(e["system"]) == "research_gap")
    assert "CLM-CMP-1" in gap_entry["user"]
    assert "Dense and sparse retrieval are complementary." in gap_entry["user"]

    audit_entry = next(e for e in captured if _stage_label(e["system"]) == "evidence_citation")
    assert "CLM-P1-1" in audit_entry["user"]
    assert "CLM-P2-1" in audit_entry["user"]
    assert "CLM-CMP-1" in audit_entry["user"]
    assert "CLM-GAP-1" in audit_entry["user"]

    review_entry = next(e for e in captured if _stage_label(e["system"]) == "literature_review")
    assert "GAP-1" in review_entry["user"]
    assert "Hybrid memory benchmarks needed" in review_entry["user"]
    assert "CLM-CMP-1" in review_entry["user"]
    assert "CLM-P1-1" in review_entry["user"]
    assert "Verified Claim IDs (safe for verified_claims_used): CLM-P1-1, CLM-P2-1" in review_entry["user"]

    # 7. Citation audit and final citation validation.
    assert result.citation_audit.assessment_mode == "llm_and_rules"
    assert result.citation_audit.verified_claim_ids == ["CLM-P1-1", "CLM-P2-1"]
    assert result.citation_audit.partially_supported_claim_ids == ["CLM-CMP-1"]

    review = result.literature_review
    assert review.status == "completed"
    assert [c.claim_id for c in review.verified_observations] == ["CLM-P1-1", "CLM-P2-1"]
    assert [c.claim_id for c in review.partially_supported_claims] == ["CLM-CMP-1"]
    assert [g.gap_id for g in review.candidate_research_gaps] == ["GAP-1"]
    assert all(g.is_verified_finding is False for g in review.candidate_research_gaps)
    assert [entry.paper_id for entry in review.referenced_sources] == [1, 2]
    assert review.final_citation_validation is not None
    assert review.final_citation_validation.all_citations_valid is True
    assert set(review.final_citation_validation.valid_source_ids) == {
        "PAPER-1-S1",
        "PAPER-1-S2",
        "PAPER-2-S1",
    }
    assert review.final_citation_validation.unknown_source_ids == []
    assert review.final_citation_validation.provenance_mismatch_ids == []

    # 8. No API key leak in the result payload.
    dumped = result.model_dump_json()
    assert _DUMMY_KEY not in dumped
    assert "Bearer" not in dumped


def test_workflow_api_persists_nvidia_run_without_key_leak(tmp_path: Path) -> None:
    """Successful NVIDIA workflow is persisted by the existing API with provider nvidia."""
    settings, session_factory, project_id = _seed_workspace(tmp_path)
    captured: list[dict[str, Any]] = []
    provider = _make_provider(settings, captured)
    hybrid = _FakeHybridSearchService()

    app = create_app(settings_override=settings)
    app.dependency_overrides[get_settings] = lambda: settings
    app.dependency_overrides[get_research_orchestrator] = lambda: ResearchOrchestrator(
        settings=settings,
        llm_provider=provider,
        hybrid_search_service=hybrid,  # type: ignore[arg-type]
    )

    with TestClient(app) as client:
        resp = client.post(
            f"/api/v1/projects/{project_id}/workflows",
            json={"research_goal": _GOAL},
        )
        assert resp.status_code == 201, resp.text
        body = resp.json()
        assert body["status"] == "completed"
        workflow_id = body["workflow_id"]
        assert body["result"]["registered_evidence_count"] == 3
        assert body["result"]["literature_review"]["final_citation_validation"][
            "all_citations_valid"
        ] is True
        assert _DUMMY_KEY not in resp.text

        detail_resp = client.get(f"/api/v1/workflows/{workflow_id}")
        assert detail_resp.status_code == 200
        assert detail_resp.json()["status"] == "completed"
        assert _DUMMY_KEY not in detail_resp.text

        listed = client.get(f"/api/v1/projects/{project_id}/workflows").json()
        assert listed["total"] == 1
        assert listed["items"][0]["id"] == workflow_id
        assert listed["items"][0]["status"] == "completed"

    app.dependency_overrides.clear()

    with session_factory() as db:
        rows = list(db.scalars(select(WorkflowRun)).all())
    assert len(rows) == 1
    row = rows[0]
    assert row.id == workflow_id
    assert row.project_id == project_id
    assert row.status == "completed"
    assert row.query_focus == _GOAL
    assert row.provider == "nvidia"
    assert row.model == _RETURNED_MODEL
    assert row.is_mock is False
    assert row.selected_paper_count == 2
    assert row.error_message is None
    assert row.diagnostics_json["resource_limits"]["agent_max_tokens"] == 900
    assert row.diagnostics_json["resource_limits"]["research_gap_max_tokens"] == 3200
    assert row.result_json["registered_evidence_count"] == 3
    for trace in row.diagnostics_json["stage_traces"]:
        assert trace["provider"] == "nvidia"
        assert trace["is_mock"] is False

    serialized = json.dumps(
        {
            "provider": row.provider,
            "model": row.model,
            "result": row.result_json,
            "warnings": row.warnings_json,
            "diagnostics": row.diagnostics_json,
            "error": row.error_message,
        },
        default=str,
    )
    assert _DUMMY_KEY not in serialized
    assert "Bearer" not in serialized
    assert len(captured) == 7
    _assert_nvidia_request_contract(captured, settings)


@pytest.mark.anyio
async def test_workflow_rejects_unknown_source_id_from_llm_output(tmp_path: Path) -> None:
    """An unknown source ID from the NVIDIA-backed review is strictly rejected."""

    def override(system: str, user: str) -> str:
        content = _default_content(system, user)
        if "You are the Literature Review Agent" in system:
            payload = json.loads(content)
            payload["thematic_sections"][0]["cited_source_ids"] = ["PAPER-1-S99"]
            payload["executive_summary"] = "Unknown citation [PAPER-1-S99]."
            return json.dumps(payload)
        return content

    settings, session_factory, project_id = _seed_workspace(tmp_path)
    captured: list[dict[str, Any]] = []
    provider = _make_provider(settings, captured, content_override=override)
    orchestrator = ResearchOrchestrator(
        settings=settings,
        llm_provider=provider,
        hybrid_search_service=_FakeHybridSearchService(),  # type: ignore[arg-type]
        session_factory_provider=lambda: session_factory,
    )

    with pytest.raises(AgentExecutionError) as exc_info:
        await orchestrator.run(project_id, MultiAgentWorkflowRequest(research_goal=_GOAL))

    message = str(exc_info.value)
    assert "PAPER-1-S99" in message
    assert "unknown" in message.lower()
    assert exc_info.value.stage_name == "literature_review"
    assert all(entry["url"] == _ENDPOINT for entry in captured)
    review_calls = [
        e for e in captured if _stage_label(e["system"]) == "literature_review"
    ]
    assert len(review_calls) == 1


@pytest.mark.anyio
async def test_workflow_rejects_mismatched_paper_id_and_final_gate_rejects_bad_citations(
    tmp_path: Path,
) -> None:
    """Mismatched paper_id citations fail the paper stage; final gate rejects unknown/mismatch."""

    def override(system: str, user: str) -> str:
        content = _default_content(system, user)
        if "You are the Paper Analysis Agent" in system and "Paper ID: 1" in user:
            payload = json.loads(content)
            payload["key_findings"][0]["citations"] = [
                {"source_id": "PAPER-2-S1", "paper_id": 1}
            ]
            return json.dumps(payload)
        if "You are the Comparison Agent" in system:
            payload = json.loads(content)
            payload["dimension_comparisons"][0]["paper_entries"] = [
                entry
                for entry in payload["dimension_comparisons"][0]["paper_entries"]
                if entry["paper_id"] == 2
            ]
            payload["cross_paper_themes"][0]["statement"] = (
                "BM25 handles rare lexical terms."
            )
            payload["cross_paper_themes"][0]["citations"] = [
                {"source_id": "PAPER-2-S1", "paper_id": 2}
            ]
            return json.dumps(payload)
        if "You are the Research Gap Agent" in system:
            payload = json.loads(content)
            payload["candidate_gaps"][0]["related_paper_ids"] = [2]
            payload["candidate_gaps"][0]["supporting_claims"][0]["citations"] = [
                {"source_id": "PAPER-2-S1", "paper_id": 2}
            ]
            return json.dumps(payload)
        return content

    settings, session_factory, project_id = _seed_workspace(tmp_path)
    captured: list[dict[str, Any]] = []
    provider = _make_provider(settings, captured, content_override=override)
    orchestrator = ResearchOrchestrator(
        settings=settings,
        llm_provider=provider,
        hybrid_search_service=_FakeHybridSearchService(),  # type: ignore[arg-type]
        session_factory_provider=lambda: session_factory,
    )

    result = await orchestrator.run(project_id, MultiAgentWorkflowRequest(research_goal=_GOAL))

    assert result.status == "partial_failure"
    assert result.failed_paper_ids == [1]
    assert result.insufficient_paper_ids == []
    assert any(
        "Paper analysis failed for paper_id=1" in warning
        and "conflicts with paper_id=1" in warning
        for warning in result.warnings
    )
    assert [a.paper_id for a in result.paper_analyses] == [2]
    assert result.literature_review.final_citation_validation is not None
    assert result.literature_review.final_citation_validation.all_citations_valid is True
    assert all(entry["url"] == _ENDPOINT for entry in captured)

    # Deterministic final citation gate rejects both unknown and mismatched source IDs.
    registry = TrustedEvidenceRegistry()
    registry.register_batch(
        [
            CandidateEvidence(
                paper_id=1,
                chunk_id="p1-c1",
                chunk_index=0,
                text="Dense retrieval evidence.",
                title="Paper One",
            ),
            CandidateEvidence(
                paper_id=2,
                chunk_id="p2-c1",
                chunk_index=0,
                text="Lexical retrieval evidence.",
                title="Paper Two",
            ),
        ],
        batch_name="initial",
    )
    registry.freeze()
    unknown_ref = EvidenceRef(source_id="PAPER-9-S1", paper_id=9)
    mismatched_ref = EvidenceRef(source_id="PAPER-1-S1", paper_id=2)

    summary = LiteratureReviewAgent.validate_final_citations(
        thematic_sections=[
            ReviewSection(
                heading="Findings",
                narrative="Mismatched provenance.",
                citations=[mismatched_ref],
            )
        ],
        cited_sources=[unknown_ref],
        verified_count=0,
        non_verified_count=0,
        registry=registry,
    )
    assert summary.all_citations_valid is False
    assert summary.unknown_source_ids == ["PAPER-9-S1"]
    assert summary.provenance_mismatch_ids == ["PAPER-1-S1"]
    assert summary.valid_source_ids == []

    bad_review = LiteratureReviewOutput(
        title="Invalid Citations Review",
        executive_summary="Has invalid citations.",
        research_background_and_scope="Scope.",
        thematic_sections=[
            ReviewSection(
                heading="Findings",
                narrative="Mismatched provenance.",
                citations=[mismatched_ref],
            )
        ],
        comparison_synthesis="Synthesis.",
        findings_and_disagreements="Disagreements.",
        cited_sources=[unknown_ref],
    )
    with pytest.raises(EvidenceRegistryError, match="Final citation validation failed"):
        ResearchOrchestrator._run_final_validation(
            review_out=bad_review,
            registry=registry,
        )


@pytest.mark.anyio
async def test_truncated_research_gap_response_persists_truncation_diagnostics(
    tmp_path: Path,
) -> None:
    """finish_reason=length on gap responses is diagnosed as truncation and repair stays bounded."""
    settings, session_factory, project_id = _seed_workspace(
        tmp_path,
        workflow_agent_max_tokens=1800,
        workflow_research_gap_max_tokens=3200,
        workflow_max_repair_attempts=1,
    )
    gap_calls = {"count": 0, "max_tokens": []}

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        system = body["messages"][0]["content"]
        user = body["messages"][1]["content"]
        if "You are the Research Gap Agent" in system:
            gap_calls["count"] += 1
            gap_calls["max_tokens"].append(body["max_tokens"])
            return httpx.Response(
                200,
                json={
                    "model": _RETURNED_MODEL,
                    "choices": [
                        {
                            "finish_reason": "length",
                            "message": {
                                "role": "assistant",
                                "content": '{"candidate_gaps": [{"gap_id": "GAP-1"',
                            },
                        }
                    ],
                    "usage": {
                        "prompt_tokens": 100,
                        "completion_tokens": 1800,
                        "total_tokens": 1900,
                        "completion_tokens_details": {"reasoning_tokens": 0},
                    },
                },
            )
        return httpx.Response(200, json=_nvidia_body(_default_content(system, user)))

    provider = NvidiaProvider(
        settings=settings,
        transport=httpx.MockTransport(handler),
        sleep_fn=_no_sleep,
    )
    orchestrator = ResearchOrchestrator(
        settings=settings,
        llm_provider=provider,
        hybrid_search_service=_FakeHybridSearchService(),  # type: ignore[arg-type]
        session_factory_provider=lambda: session_factory,
    )

    with pytest.raises(AgentExecutionError) as exc_info:
        await orchestrator.run(
            project_id, MultiAgentWorkflowRequest(research_goal=_GOAL)
        )

    assert "Output truncated by token limit (finish_reason=length)" in str(exc_info.value)
    assert gap_calls["count"] == 2
    assert gap_calls["max_tokens"] == [3200, 3200]
    diag = exc_info.value.diagnostics
    assert diag is not None
    assert diag["finish_reason"] == "length"
    assert diag["truncation_detected"] is True
    assert len(diag["attempt_diagnostics"]) == 2
    assert all(a["finish_reason"] == "length" for a in diag["attempt_diagnostics"])


def test_nvidia_failure_does_not_switch_provider_and_persists_failed_run(
    tmp_path: Path,
) -> None:
    """NVIDIA 404 fails closed with 503 and persists a failed nvidia run; no fallback occurs."""
    settings, session_factory, project_id = _seed_workspace(tmp_path)
    captured: list[dict[str, Any]] = []
    provider = _make_provider(settings, captured, response_status=404)
    hybrid = _FakeHybridSearchService()
    orchestrator = ResearchOrchestrator(
        settings=settings,
        llm_provider=provider,
        hybrid_search_service=hybrid,  # type: ignore[arg-type]
    )
    assert orchestrator.llm_provider.provider_name == "nvidia"
    assert isinstance(orchestrator.llm_provider, NvidiaProvider)

    app = create_app(settings_override=settings)
    app.dependency_overrides[get_settings] = lambda: settings
    app.dependency_overrides[get_research_orchestrator] = lambda: orchestrator

    with TestClient(app) as client:
        resp = client.post(
            f"/api/v1/projects/{project_id}/workflows",
            json={"research_goal": _GOAL},
        )
        assert resp.status_code == 503, resp.text
        assert "NVIDIA" in resp.json()["detail"]
        assert _DUMMY_KEY not in resp.text

        listed = client.get(f"/api/v1/projects/{project_id}/workflows").json()
        assert listed["total"] == 1
        assert listed["items"][0]["status"] == "failed"

    app.dependency_overrides.clear()

    # Exactly one NVIDIA HTTP attempt; no retry or switch to another provider.
    assert len(captured) == 1
    assert captured[0]["url"] == _ENDPOINT
    assert captured[0]["body"]["model"] == _MODEL
    assert all(entry["url"] != "https://openrouter.ai/api/v1/chat/completions" for entry in captured)

    with session_factory() as db:
        rows = list(db.scalars(select(WorkflowRun)).all())
    assert len(rows) == 1
    row = rows[0]
    assert row.status == "failed"
    assert row.provider == "nvidia"
    assert row.model == _MODEL
    assert row.is_mock is False
    assert row.result_json is None
    assert row.selected_paper_count == 2
    assert row.error_message is not None
    assert "NVIDIA" in row.error_message
    assert _DUMMY_KEY not in row.error_message
    assert _DUMMY_KEY not in json.dumps(row.warnings_json, default=str)

    # Failed-run diagnostics preserve stage, provider/model, attempts, and timeout details.
    assert row.diagnostics_json is not None
    diag = row.diagnostics_json
    assert diag["failed_stage"] == "research_planner"
    assert diag["provider"] == "nvidia"
    assert diag["model"] == _MODEL
    assert diag["stage_traces"][-1]["stage_name"] == "research_planner"
    assert diag["stage_traces"][-1]["status"] == "failed"
    assert diag["attempt_diagnostics"]
    assert diag["attempt_diagnostics"][0]["http_status"] == 404
    assert diag["timeout_info"]["agent_call_timeout_seconds"] == 180.0
    assert diag["timeout_info"]["provider_http_timeout_seconds"] == 30.0
    assert diag["timeout_info"]["llm_max_retries"] == 0
    assert "started" not in diag
    serialized_diag = json.dumps(diag, default=str)
    assert _DUMMY_KEY not in serialized_diag
    assert "Bearer" not in serialized_diag


def test_active_settings_select_nvidia_from_backend_env() -> None:
    """Active backend .env selects NVIDIA Nemotron with approved timeouts and token budget."""
    active_env = Path(__file__).resolve().parents[1] / ".env"
    if not active_env.exists():
        pytest.skip("backend/.env is not present")
    loaded = Settings()
    assert loaded.llm_provider == "nvidia"
    assert loaded.nvidia_model == _MODEL
    assert loaded.nvidia_base_url == "https://integrate.api.nvidia.com/v1"
    assert loaded.nvidia_temperature == 1.0
    assert loaded.nvidia_enable_thinking is False
    assert loaded.nvidia_timeout_seconds == 120.0
    assert loaded.workflow_agent_max_tokens == 1800
    assert loaded.workflow_research_gap_max_tokens == 3200
    assert loaded.workflow_agent_call_timeout_seconds == 180.0
    assert loaded.workflow_max_duration_seconds == 420.0
    provider = create_llm_provider(settings=loaded)
    assert isinstance(provider, NvidiaProvider)
    assert provider.provider_name == "nvidia"
    assert provider.default_model == _MODEL


@pytest.mark.anyio
async def test_agent_call_timeout_controls_call_and_passes_deadline_and_history(
    tmp_path: Path,
) -> None:
    """Agent timeout uses workflow_agent_call_timeout_seconds, not llm_timeout_seconds."""
    settings = _make_settings(tmp_path / "agent_timeout")
    object.__setattr__(settings, "llm_timeout_seconds", 0.01)
    provider = _DeadlineRecorderProvider(settings, delay=0.05)
    registry = TrustedEvidenceRegistry()
    registry.register_batch(
        [
            CandidateEvidence(
                paper_id=1,
                chunk_id="p1-chunk-1",
                chunk_index=0,
                text="Dense retrieval evidence text.",
                title="Dense Passage Retrieval",
            )
        ],
        batch_name="initial",
    )
    agent = ResearchPlannerAgent(llm_provider=provider, settings=settings)
    planner_input = agent.build_input(
        project_id=1,
        research_goal=_GOAL,
        selected_papers=[PaperOverview(paper_id=1, title="Dense Passage Retrieval")],
        registry=registry,
    )
    started = time.monotonic()
    result = await agent.run(planner_input)
    assert result.trace.provider == "nvidia"
    assert time.monotonic() - started >= 0.04
    assert provider.seen_deadline is not None
    assert provider.seen_deadline > time.monotonic() + 0.5
    assert provider.seen_attempt_history is not None


@pytest.mark.anyio
async def test_nvidia_provider_timeout_is_not_preempted_by_llm_timeout_seconds(
    tmp_path: Path,
) -> None:
    """Delayed NVIDIA HTTP response succeeds because the agent uses the 180s-style call timeout."""
    settings = _make_settings(tmp_path / "no_preempt")
    object.__setattr__(settings, "llm_timeout_seconds", 0.01)
    object.__setattr__(settings, "nvidia_timeout_seconds", 1.0)
    object.__setattr__(settings, "workflow_agent_call_timeout_seconds", 1.0)
    transport = _DelayedNvidiaTransport(delay=0.08)
    provider = NvidiaProvider(
        settings=settings, transport=transport, sleep_fn=_no_sleep
    )
    registry = TrustedEvidenceRegistry()
    registry.register_batch(
        [
            CandidateEvidence(
                paper_id=1,
                chunk_id="p1-chunk-1",
                chunk_index=0,
                text="Dense retrieval evidence text.",
                title="Dense Passage Retrieval",
            )
        ],
        batch_name="initial",
    )
    agent = ResearchPlannerAgent(llm_provider=provider, settings=settings)
    planner_input = agent.build_input(
        project_id=1,
        research_goal=_GOAL,
        selected_papers=[PaperOverview(paper_id=1, title="Dense Passage Retrieval")],
        registry=registry,
    )
    result = await agent.run(planner_input)
    assert result.trace.provider == "nvidia"
    assert result.trace.duration_ms >= 70.0


@pytest.mark.anyio
async def test_nvidia_retries_recover_and_workflow_deadline_bounds_retries(
    tmp_path: Path,
) -> None:
    """Bounded NVIDIA retries recover once, and an expired call deadline stops further retries."""
    settings = _make_settings(
        tmp_path / "retries",
        llm_max_retries=2,
        nvidia_timeout_seconds=5.0,
        workflow_agent_call_timeout_seconds=5.0,
        workflow_max_duration_seconds=10.0,
    )
    retry_count = {"count": 0}

    def recover_handler(request: httpx.Request) -> httpx.Response:
        retry_count["count"] += 1
        if retry_count["count"] <= 2:
            return httpx.Response(503, json={"error": {"message": "temporary overload"}})
        body = json.loads(request.content.decode("utf-8"))
        system = body["messages"][0]["content"]
        user = body["messages"][1]["content"]
        return httpx.Response(200, json=_nvidia_body(_default_content(system, user)))

    provider = NvidiaProvider(
        settings=settings,
        transport=httpx.MockTransport(recover_handler),
        sleep_fn=_no_sleep,
    )
    registry = TrustedEvidenceRegistry()
    registry.register_batch(
        [
            CandidateEvidence(
                paper_id=1,
                chunk_id="p1-chunk-1",
                chunk_index=0,
                text="Dense retrieval evidence text.",
                title="Dense Passage Retrieval",
            )
        ],
        batch_name="initial",
    )
    agent = ResearchPlannerAgent(llm_provider=provider, settings=settings)
    planner_input = agent.build_input(
        project_id=1,
        research_goal=_GOAL,
        selected_papers=[PaperOverview(paper_id=1, title="Dense Passage Retrieval")],
        registry=registry,
    )
    result = await agent.run(planner_input)
    assert result.trace.provider == "nvidia"
    assert retry_count["count"] == 3

    deadline_count = {"count": 0}

    def failing_handler(_request: httpx.Request) -> httpx.Response:
        deadline_count["count"] += 1
        return httpx.Response(503, json={"error": {"message": "temporary overload"}})

    deadline_provider = NvidiaProvider(
        settings=settings,
        transport=httpx.MockTransport(failing_handler),
        sleep_fn=_no_sleep,
    )
    deadline_agent = ResearchPlannerAgent(
        llm_provider=deadline_provider, settings=settings
    )
    with pytest.raises(AgentExecutionError) as deadline_exc:
        await deadline_agent.run(
            planner_input,
            deadline_monotonic=time.monotonic() + 0.1,
        )
    assert deadline_exc.value.status_code == 504
    assert "deadline" in str(deadline_exc.value).lower()
    assert deadline_count["count"] == 1
    assert deadline_exc.value.diagnostics is not None
    assert len(deadline_exc.value.diagnostics["attempts"]) == 1
    assert deadline_exc.value.diagnostics["attempts"][0]["http_status"] == 503


@pytest.mark.anyio
async def test_nvidia_provider_timeout_persists_attempt_and_timeout_diagnostics_via_api(
    tmp_path: Path,
) -> None:
    """Provider HTTP timeout persists attempt/timeout diagnostics and never uses OpenRouter."""
    settings, session_factory, project_id = _seed_workspace(
        tmp_path,
        nvidia_timeout_seconds=1.0,
        llm_max_retries=0,
        workflow_agent_call_timeout_seconds=1.0,
        workflow_max_duration_seconds=10.0,
    )
    object.__setattr__(settings, "llm_timeout_seconds", 0.01)
    object.__setattr__(settings, "nvidia_timeout_seconds", 0.05)
    transport = _SlowTimeoutTransport(delay=0.4)
    provider = NvidiaProvider(settings=settings, transport=transport, sleep_fn=_no_sleep)
    orchestrator = ResearchOrchestrator(
        settings=settings,
        llm_provider=provider,
        hybrid_search_service=_FakeHybridSearchService(),  # type: ignore[arg-type]
    )
    app = create_app(settings_override=settings)
    app.dependency_overrides[get_settings] = lambda: settings
    app.dependency_overrides[get_research_orchestrator] = lambda: orchestrator

    with TestClient(app) as client:
        resp = client.post(
            f"/api/v1/projects/{project_id}/workflows",
            json={"research_goal": _GOAL},
        )
        assert resp.status_code == 504, resp.text
        assert "timed out" in resp.json()["detail"].lower()
        assert _DUMMY_KEY not in resp.text
        listed = client.get(f"/api/v1/projects/{project_id}/workflows").json()
        assert listed["total"] == 1
        item = listed["items"][0]
        assert item["status"] == "failed"
        assert item["provider"] == "nvidia"
        diag = item["diagnostics"]
        assert diag is not None
        assert diag["failed_stage"] == "research_planner"
        assert diag["provider"] == "nvidia"
        assert diag["model"] == _MODEL
        assert diag["attempt_diagnostics"]
        assert "NVIDIA HTTP attempt timed out" in diag["attempt_diagnostics"][0]["error_detail"]
        assert diag["timeout_info"]["timeout_kind"] == "provider_timeout"
        assert diag["timeout_info"]["agent_call_timeout_seconds"] == 1.0
        assert diag["timeout_info"]["provider_http_timeout_seconds"] == 0.05
        assert diag["stage_traces"][-1]["status"] == "failed"
        assert diag["selected_paper_ids"] == [1, 2]
        assert _DUMMY_KEY not in json.dumps(item, default=str)

    app.dependency_overrides.clear()
    assert transport.requests
    assert all(str(r.url) == _ENDPOINT for r in transport.requests)
    assert all(
        "openrouter.ai" not in str(r.url) for r in transport.requests
    )

    with session_factory() as db:
        rows = list(db.scalars(select(WorkflowRun)).all())
    assert len(rows) == 1
    row = rows[0]
    assert row.provider == "nvidia"
    assert row.status == "failed"
    assert row.selected_paper_count == 2
    assert row.diagnostics_json is not None
    assert row.diagnostics_json["failed_stage"] == "research_planner"
    assert _DUMMY_KEY not in json.dumps(row.diagnostics_json, default=str)
