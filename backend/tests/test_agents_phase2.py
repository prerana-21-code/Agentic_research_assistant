"""Unit tests for Module 9 Phase 2: workflow config, contracts, registry lifecycle, and BaseStructuredAgent."""

import asyncio
import json
from pathlib import Path
import time

from pydantic import BaseModel, ConfigDict, Field, ValidationError
import pytest

from app.agents import (
    AgentExecutionResult,
    AgentStageTrace,
    AuditedClaim,
    BaseStructuredAgent,
    CandidateEvidence,
    CandidateResearchGap,
    EvidenceRef,
    PaperOverview,
    ResearchPlannerInput,
    ResearchPlannerOutput,
    TrustedEvidenceRegistry,
    WorkflowExecutionDiagnostics,
    WorkflowResourceLimits,
    extract_json_object,
    sanitize_workflow_error,
    validate_workflow_source_id,
)
from app.core.config import Settings
from app.core.exceptions import (
    AgentExecutionError,
    EvidenceRegistryError,
    WorkflowConfigurationError,
    WorkflowTimeoutError,
)
from app.ingestion.chunker import ChunkRecord
from app.llm import MockProvider
from app.rag.schemas import RAGSourceRecord
from app.schemas.llm import LLMRequest, LLMResponse, LLMUsage
from app.schemas.retrieval import HybridSearchHitResponse


class _DummyInput(BaseModel):
    model_config = ConfigDict(extra="forbid")
    topic: str


class _DummyOutput(BaseModel):
    model_config = ConfigDict(extra="forbid")
    summary: str = Field(..., min_length=3)
    score: int = Field(..., ge=1, le=10)


class _DummyStructuredAgent(BaseStructuredAgent[_DummyInput, _DummyOutput]):
    @property
    def agent_name(self) -> str:
        return "dummy_agent"

    @property
    def output_schema(self) -> type[_DummyOutput]:
        return _DummyOutput

    def build_system_instruction(self, agent_input: _DummyInput) -> str:
        return "Respond strictly in JSON."

    def build_user_prompt(self, agent_input: _DummyInput) -> str:
        return f"Analyze topic: {agent_input.topic}"


def _make_candidate(
    *,
    paper_id: int,
    chunk_index: int,
    chunk_id: str | None = None,
    text: str | None = None,
    doi: str | None = None,
    page_start: int | None = 1,
    page_end: int | None = 1,
    evidence_kind: str = "chunk",
) -> CandidateEvidence:
    resolved_chunk_id = chunk_id or f"p{paper_id}-c{chunk_index}"
    resolved_text = text or f"Evidence chunk {chunk_index} from paper {paper_id}."
    return CandidateEvidence(
        paper_id=paper_id,
        chunk_id=resolved_chunk_id,
        chunk_index=chunk_index,
        text=resolved_text,
        evidence_kind=evidence_kind,  # type: ignore[arg-type]
        page_start=page_start,
        page_end=page_end,
        title=f"Paper {paper_id} Title",
        doi=doi or f"10.1000/paper.{paper_id}",
        publication_year=2024,
        source="openalex",
    )


def test_workflow_config_defaults_and_bounds() -> None:
    """Settings exposes safe free-tier Module 9 defaults and rejects invalid bounds."""
    settings = Settings(_env_file=None)
    assert settings.workflow_max_papers == 8
    assert settings.workflow_max_concurrent_llm_calls == 2
    assert settings.workflow_agent_max_tokens == 900
    assert settings.workflow_research_gap_max_tokens == 3200
    assert settings.workflow_agent_call_timeout_seconds == 180.0
    assert settings.workflow_max_duration_seconds == 420.0
    assert settings.workflow_max_repair_attempts == 1
    assert settings.workflow_version == "agentic-v1.0"

    with pytest.raises(ValidationError):
        Settings(_env_file=None, workflow_max_papers=0)
    with pytest.raises(ValidationError):
        Settings(_env_file=None, workflow_max_concurrent_llm_calls=0)
    with pytest.raises(ValidationError):
        Settings(_env_file=None, workflow_agent_max_tokens=16)
    with pytest.raises(ValidationError):
        Settings(_env_file=None, workflow_research_gap_max_tokens=16)
    with pytest.raises(ValidationError):
        Settings(_env_file=None, workflow_agent_call_timeout_seconds=0.5)
    with pytest.raises(ValidationError):
        Settings(_env_file=None, workflow_max_duration_seconds=1.0)
    with pytest.raises(ValidationError):
        Settings(_env_file=None, workflow_max_repair_attempts=-1)


def test_workflow_source_id_validation_and_adapters() -> None:
    """Workflow source IDs follow strict PAPER-{id}-S{seq} or PAPER-{id}-ABS-1 format."""
    assert validate_workflow_source_id("PAPER-12-S1") == "PAPER-12-S1"
    assert validate_workflow_source_id("  PAPER-3-ABS-1 ") == "PAPER-3-ABS-1"

    for invalid in ("S1", "PAPER-0-S1", "PAPER-1-S0", "PAPER-1-ABS-2", "paper-1-s1", "PAPER-1"):
        with pytest.raises(ValidationError if isinstance(invalid, int) else ValueError):
            validate_workflow_source_id(invalid)

    chunk = ChunkRecord(
        chunk_id="c-10",
        paper_id=7,
        chunk_index=2,
        text="Transformers use self-attention.",
        page_start=3,
        page_end=4,
        char_count=32,
        word_count=4,
        title="Attention Study",
        doi="10.1000/attn",
        publication_year=2023,
        source="openalex",
    )
    cand_chunk = CandidateEvidence.from_chunk_record(chunk)
    assert (cand_chunk.paper_id, cand_chunk.chunk_id, cand_chunk.page_start, cand_chunk.page_end) == (
        7,
        "c-10",
        3,
        4,
    )

    rag_src = RAGSourceRecord(
        source_id="S1",
        chunk_id="c-11",
        paper_id=7,
        chunk_index=3,
        rank=1,
        title="Attention Study",
        doi="10.1000/attn",
        publication_year=2023,
        source="openalex",
        page_start=5,
        page_end=5,
        rrf_score=0.032,
        text="Scaled dot-product attention scales quadratically.",
        original_char_count=50,
        included_char_count=50,
    )
    assert CandidateEvidence.from_rag_source(rag_src).chunk_id == "c-11"

    hybrid_hit = HybridSearchHitResponse(
        rank=1,
        chunk_id="c-12",
        paper_id=7,
        chunk_index=4,
        text="Sparse attention lowers memory footprint.",
        rrf_score=0.031,
        page_start=6,
        page_end=6,
        title="Attention Study",
    )
    assert CandidateEvidence.from_hybrid_hit(hybrid_hit).chunk_index == 4


def test_audited_claim_distinguishes_citation_validity_from_claim_support() -> None:
    """Valid citation provenance never implies claim support on its own."""
    ref = EvidenceRef(source_id="PAPER-12-S1", paper_id=12, chunk_id="p12-c0")

    valid_but_unsupported = AuditedClaim(
        claim_id="CLM-1",
        origin_stage="paper_analysis",
        statement="Model achieves 99% F1 on ImageNet.",
        citations=[ref],
        citation_validity="valid_provenance",
        support_status="unsupported",
        assessment_mode="llm_and_rules",
        issues=["Cited chunk discusses CIFAR-10 accuracy, not ImageNet F1."],
    )
    assert valid_but_unsupported.citation_validity == "valid_provenance"
    assert valid_but_unsupported.is_fully_verified is False

    valid_but_mock_uncertain = AuditedClaim(
        claim_id="CLM-2",
        origin_stage="comparison",
        statement="Both models reduce latency.",
        citations=[ref],
        citation_validity="valid_provenance",
        support_status="uncertain",
        assessment_mode="mock",
    )
    assert valid_but_mock_uncertain.is_fully_verified is False

    verified = AuditedClaim(
        claim_id="CLM-3",
        origin_stage="paper_analysis",
        statement="Chunk reports 84.2% accuracy on SST-2.",
        citations=[ref],
        citation_validity="valid_provenance",
        support_status="supported",
        assessment_mode="llm_and_rules",
    )
    assert verified.is_fully_verified is True

    # CandidateResearchGap cannot be marked as a verified empirical finding.
    with pytest.raises(ValidationError):
        CandidateResearchGap(
            gap_id="GAP-1",
            title="Cross-domain evaluation missing",
            description="Only single-domain benchmarks were tested.",
            suggested_direction="Evaluate across clinical datasets.",
            is_verified_finding=True,  # type: ignore[arg-type]
        )


def test_registry_lifecycle_canonical_ordering_append_only_and_freeze() -> None:
    """Registry assigns deterministic canonical IDs, appends planner hits without reassignment, and freezes cleanly."""
    registry = TrustedEvidenceRegistry()
    assert registry.is_frozen is False

    # Pass initial evidence intentionally out of canonical order.
    initial_batch = [
        _make_candidate(paper_id=12, chunk_index=5, chunk_id="p12-c5"),
        _make_candidate(paper_id=3, chunk_index=1, chunk_id="p3-c1"),
        _make_candidate(paper_id=12, chunk_index=0, chunk_id="p12-c0"),
        _make_candidate(
            paper_id=9,
            chunk_index=0,
            chunk_id="paper:9:abstract",
            evidence_kind="abstract",
            page_start=None,
            page_end=None,
        ),
    ]
    initial_registered = registry.register_batch(initial_batch, batch_name="initial")

    # Sorted canonically: paper 3 chunk 1, paper 9 abstract, paper 12 chunk 0, paper 12 chunk 5
    assert [r.source_id for r in initial_registered] == [
        "PAPER-3-S1",
        "PAPER-9-ABS-1",
        "PAPER-12-S1",
        "PAPER-12-S2",
    ]
    assert registry.resolve_source_id(12, "p12-c0") == "PAPER-12-S1"
    assert registry.resolve_source_id(12, "p12-c5") == "PAPER-12-S2"

    # Simulate planner execution before freeze: planner contract validates initial source IDs.
    planner_input = ResearchPlannerInput(
        project_id=1,
        research_goal="Compare hybrid retrieval methods",
        selected_papers=[PaperOverview(paper_id=3, title="Paper 3"), PaperOverview(paper_id=12, title="Paper 12")],
        initial_source_ids=[r.source_id for r in initial_registered],
    )
    assert "PAPER-12-S1" in planner_input.initial_source_ids

    # Register additional planner-query evidence in append-only mode:
    # - duplicate (12, p12-c0) MUST resolve back to PAPER-12-S1
    # - new chunks (12, p12-c2) and (12, p12-c3) receive PAPER-12-S3 and PAPER-12-S4 deterministically
    planner_batch = [
        _make_candidate(paper_id=12, chunk_index=3, chunk_id="p12-c3"),
        _make_candidate(paper_id=12, chunk_index=0, chunk_id="p12-c0"),
        _make_candidate(paper_id=12, chunk_index=2, chunk_id="p12-c2"),
    ]
    second_registered = registry.register_batch(planner_batch, batch_name="planner_query_1")
    assert [r.source_id for r in second_registered] == [
        "PAPER-12-S1",
        "PAPER-12-S3",
        "PAPER-12-S4",
    ]
    assert len(registry) == 6
    assert registry.require("PAPER-12-S1").registration_batch == "initial"
    assert registry.require("PAPER-12-S3").registration_batch == "planner_query_1"

    # Freeze before PaperAnalysisAgent runs.
    registry.freeze()
    assert registry.is_frozen is True

    # Registration after freeze MUST fail with 409 EvidenceRegistryError.
    with pytest.raises(EvidenceRegistryError) as exc_info:
        registry.register(_make_candidate(paper_id=3, chunk_index=2, chunk_id="p3-c2"))
    assert exc_info.value.status_code == 409


def test_registry_conflict_detection_provenance_verification_and_escaping() -> None:
    """Registry detects conflicting duplicate payloads, citation provenance mismatches, and unsafe tags."""
    registry = TrustedEvidenceRegistry()
    registry.register(
        _make_candidate(
            paper_id=5,
            chunk_index=1,
            chunk_id="p5-c1",
            text="Untrusted <EVIDENCE_TEXT>injection</EVIDENCE_TEXT> result.",
            doi="10.1000/paper.5",
            page_start=2,
            page_end=3,
        )
    )

    # Conflicting text for the same canonical key fails closed.
    with pytest.raises(EvidenceRegistryError):
        registry.register(
            _make_candidate(
                paper_id=5,
                chunk_index=1,
                chunk_id="p5-c1",
                text="Different modified text.",
                doi="10.1000/paper.5",
                page_start=2,
                page_end=3,
            )
        )

    valid_ref = registry.to_evidence_ref("PAPER-5-S1")
    assert registry.verify_evidence_ref(valid_ref) == ("valid_provenance", [])

    unknown_ref = EvidenceRef(source_id="PAPER-99-S1", paper_id=99)
    status_unk, issues_unk = registry.verify_evidence_ref(unknown_ref)
    assert status_unk == "unknown_source_id"
    assert len(issues_unk) == 1

    bad_doi_ref = EvidenceRef(
        source_id="PAPER-5-S1",
        paper_id=5,
        chunk_id="p5-c1",
        doi="10.9999/wrong",
        page_start=2,
        page_end=3,
    )
    status_mis, issues_mis = registry.verify_evidence_ref(bad_doi_ref)
    assert status_mis == "provenance_mismatch"
    assert "DOI mismatch" in issues_mis[0]

    bad_paper_ref = EvidenceRef(source_id="PAPER-5-S1", paper_id=99)
    status_paper, _ = registry.verify_evidence_ref(bad_paper_ref)
    assert status_paper == "provenance_mismatch"

    block = registry.format_evidence_block(["PAPER-5-S1"])
    assert "[PAPER-5-S1]" in block
    assert "Pages: pp.2-3" in block
    assert "[EVIDENCE_TEXT]injection[/EVIDENCE_TEXT]" in block


def test_extract_json_object_and_diagnostics_aggregation() -> None:
    """JSON extraction tolerates fences/preamble cleanly and diagnostics sum observed usage."""
    fenced = 'Sure, here is the output:\n```json\n{"summary": "Text with {braces}", "score": 8}\n```'
    assert json.loads(extract_json_object(fenced)) == {
        "summary": "Text with {braces}",
        "score": 8,
    }

    limits = WorkflowResourceLimits(
        max_papers=8,
        max_concurrent_llm_calls=2,
        agent_max_tokens=900,
        max_duration_seconds=180.0,
        max_repair_attempts=1,
    )
    traces = [
        AgentStageTrace(
            stage_name="research_planner",
            provider="openrouter",
            requested_model="openrouter/free",
            actual_model="meta-llama/llama-3.3-70b-instruct:free",
            models_observed=["meta-llama/llama-3.3-70b-instruct:free"],
            is_mock=False,
            usage=LLMUsage(prompt_tokens=120, completion_tokens=45, total_tokens=165),
            usage_calls=1,
            total_calls=1,
            repair_attempts_used=0,
            duration_ms=250.0,
            status="completed",
        ),
        AgentStageTrace(
            stage_name="paper_analysis:1",
            provider="openrouter",
            requested_model="openrouter/free",
            actual_model="qwen/qwen-2.5-72b-instruct:free",
            models_observed=[
                "meta-llama/llama-3.3-70b-instruct:free",
                "qwen/qwen-2.5-72b-instruct:free",
            ],
            is_mock=False,
            usage=None,
            usage_calls=0,
            total_calls=1,
            repair_attempts_used=0,
            duration_ms=300.0,
            status="completed",
        ),
    ]
    diag = WorkflowExecutionDiagnostics.from_stage_traces(
        workflow_version="agentic-v1.0",
        resource_limits=limits,
        stage_traces=traces,
        total_duration_ms=550.0,
    )
    assert diag.total_prompt_tokens == 120
    assert diag.total_completion_tokens == 45
    assert diag.total_tokens == 165
    assert diag.usage_reported_calls == 1
    assert diag.total_llm_calls == 2
    assert diag.models_used == [
        "meta-llama/llama-3.3-70b-instruct:free",
        "qwen/qwen-2.5-72b-instruct:free",
    ]


@pytest.mark.anyio
async def test_base_structured_agent_success_and_bounded_repair() -> None:
    """BaseStructuredAgent validates structured JSON via MockProvider and recovers within repair budget."""
    settings = Settings(_env_file=None, workflow_agent_max_tokens=750, workflow_max_repair_attempts=1)

    calls_seen = 0

    def repair_factory(req: LLMRequest, model: str) -> str:
        nonlocal calls_seen
        calls_seen += 1
        if calls_seen == 1:
            return '{"summary": "too", "score": 99}'  # Invalid score (>10) triggers repair
        assert "Validation error:" in (req.prompt or "")
        return '```json\n{"summary": "Valid synthesized finding", "score": 9}\n```'

    provider = MockProvider(settings=settings, response_factory=repair_factory)
    agent = _DummyStructuredAgent(llm_provider=provider, settings=settings)

    result = await agent.run(_DummyInput(topic="Hybrid retrieval"), stage_name="dummy_stage")
    assert isinstance(result, AgentExecutionResult)
    assert result.output.summary == "Valid synthesized finding"
    assert result.output.score == 9
    assert result.trace.stage_name == "dummy_stage"
    assert result.trace.provider == "mock"
    assert result.trace.is_mock is True
    assert result.trace.total_calls == 2
    assert result.trace.repair_attempts_used == 1
    assert result.trace.usage is not None
    assert result.trace.usage.total_tokens > 0
    assert provider.calls[0].max_tokens == 750


@pytest.mark.anyio
async def test_base_structured_agent_failure_modes_timeout_and_sanitization(tmp_path: Path) -> None:
    """BaseStructuredAgent enforces repair budget, catches provider/timeout errors, and strips secrets."""
    settings = Settings(
        _env_file=None,
        data_dir=tmp_path,
        openrouter_api_key="sk-or-secret-test-key",  # type: ignore[arg-type]
        workflow_max_repair_attempts=1,
    )

    # 1. Exhausted repair attempts raises AgentExecutionError with sanitized details.
    bad_provider = MockProvider(settings=settings, response_text="not valid json at all")
    agent = _DummyStructuredAgent(llm_provider=bad_provider, settings=settings)
    with pytest.raises(AgentExecutionError) as parse_exc:
        await agent.run(_DummyInput(topic="BM25"))
    assert parse_exc.value.repair_attempts_used == 1
    assert parse_exc.value.stage_name == "dummy_agent"
    assert len(bad_provider.calls) == 2

    # 2. Provider failure sanitizes secrets and host filesystem paths.
    failing_provider = MockProvider(
        settings=settings,
        fail_with=f"Bearer sk-or-secret-test-key leaked at {tmp_path / 'secret.txt'}",
    )
    failing_agent = _DummyStructuredAgent(llm_provider=failing_provider, settings=settings)
    with pytest.raises(AgentExecutionError) as provider_exc:
        await failing_agent.run(_DummyInput(topic="RRF"))
    msg = str(provider_exc.value)
    assert "sk-or-secret-test-key" not in msg
    assert str(tmp_path) not in msg
    assert "[REDACTED]" in msg

    # 3. Expired workflow deadline raises WorkflowTimeoutError before/during LLM call.
    valid_provider = MockProvider(settings=settings, response_text='{"summary": "Valid ok", "score": 5}')
    slow_agent = _DummyStructuredAgent(llm_provider=valid_provider, settings=settings)
    with pytest.raises(WorkflowTimeoutError):
        await slow_agent.run(_DummyInput(topic="Timeout"), deadline_monotonic=0.0)

    # 4. max_repair_attempts=0 makes strictly 1 call without repair retries.
    zero_repair_provider = MockProvider(settings=settings, response_text="{bad json")
    zero_repair_agent = _DummyStructuredAgent(
        llm_provider=zero_repair_provider,
        settings=settings,
        max_repair_attempts=0,
    )
    with pytest.raises(AgentExecutionError) as zero_exc:
        await zero_repair_agent.run(_DummyInput(topic="Zero repairs"))
    assert zero_exc.value.repair_attempts_used == 0
    assert len(zero_repair_provider.calls) == 1

    # 5. Reject invalid provider type cleanly.
    with pytest.raises(WorkflowConfigurationError):
        _DummyStructuredAgent(llm_provider="not-a-provider", settings=settings)  # type: ignore[arg-type]

    sanitized = sanitize_workflow_error(f"Error with Bearer abc.xyz and {tmp_path / 'db.sqlite'}", settings)
    assert "abc.xyz" not in sanitized
    assert str(tmp_path) not in sanitized


@pytest.mark.anyio
async def test_base_structured_agent_catches_asyncio_wait_for_timeout(tmp_path: Path) -> None:
    """BaseStructuredAgent catches asyncio.TimeoutError from asyncio.wait_for on Python 3.10+."""
    from app.llm.base import BaseLLMProvider

    class _SlowLLMProvider(BaseLLMProvider):
        @property
        def provider_name(self) -> str:
            return "openrouter"

        @property
        def default_model(self) -> str:
            return "openrouter/free"

        async def generate(self, request):  # type: ignore[override]
            await asyncio.sleep(0.25)
            return request

    fast_timeout_settings = Settings(_env_file=None, data_dir=tmp_path)
    object.__setattr__(fast_timeout_settings, "workflow_agent_call_timeout_seconds", 0.03)
    agent = _DummyStructuredAgent(
        llm_provider=_SlowLLMProvider(settings=fast_timeout_settings),
        settings=fast_timeout_settings,
    )

    with pytest.raises(AgentExecutionError) as timeout_exc:
        await agent.run(_DummyInput(topic="Stage timeout"))
    assert timeout_exc.value.status_code == 504
    assert "timed out while waiting for LLM response" in str(timeout_exc.value)
    assert timeout_exc.value.diagnostics is not None
    assert timeout_exc.value.diagnostics["timeout_kind"] == "agent_call_timeout"

    normal_settings = Settings(_env_file=None, data_dir=tmp_path)
    budget_agent = _DummyStructuredAgent(
        llm_provider=_SlowLLMProvider(settings=normal_settings),
        settings=normal_settings,
    )
    with pytest.raises(WorkflowTimeoutError, match="duration limit exceeded"):
        await budget_agent.run(
            _DummyInput(topic="Deadline mid-call"),
            deadline_monotonic=time.monotonic() + 0.03,
        )


@pytest.mark.anyio
async def test_base_structured_agent_handles_truncated_json_and_recovers(tmp_path: Path) -> None:
    """Truncated JSON (finish_reason=length) triggers bounded repair, recovers cleanly, or fails safely."""
    settings = Settings(
        _env_file=None,
        data_dir=tmp_path,
        workflow_max_repair_attempts=1,
    )

    # 1. Recovering from truncated JSON within bounded repair limit
    attempt_state = {"calls": 0}

    def recover_factory(_req, _model: str) -> str:
        attempt_state["calls"] += 1
        if attempt_state["calls"] == 1:
            return '{"summary": "Truncated mid-object due to token cap'
        return '{"summary": "Completed valid summary", "score": 8}'

    recovering_agent = _DummyStructuredAgent(
        llm_provider=MockProvider(settings=settings, response_factory=recover_factory),
        settings=settings,
    )
    recovered = await recovering_agent.run(_DummyInput(topic="Truncated recovery"))
    assert recovered.output.summary == "Completed valid summary"
    assert recovered.output.score == 8
    assert recovered.trace.repair_attempts_used == 1
    assert recovered.trace.total_calls == 2

    # 2. Exhausted repair after repeated truncated JSON raises clean AgentExecutionError
    always_truncated = MockProvider(settings=settings, response_text='{"summary": "Cut off')
    failing_agent = _DummyStructuredAgent(llm_provider=always_truncated, settings=settings)
    with pytest.raises(AgentExecutionError, match="Incomplete/unbalanced JSON object"):
        await failing_agent.run(_DummyInput(topic="Always truncated"))
    assert len(always_truncated.calls) == 2


@pytest.mark.anyio
async def test_base_structured_agent_diagnoses_finish_reason_length_as_truncation() -> None:
    """finish_reason=length is reported as output truncation and repair stays bounded."""
    from app.llm.base import BaseLLMProvider

    class _TruncatedProvider(BaseLLMProvider):
        def __init__(self, settings: Settings) -> None:
            super().__init__(settings=settings)
            self.calls: list[LLMRequest] = []

        @property
        def provider_name(self) -> str:
            return "nvidia"

        @property
        def default_model(self) -> str:
            return "test-model"

        async def generate(self, request: LLMRequest) -> LLMResponse:  # type: ignore[override]
            self.calls.append(request)
            return LLMResponse(
                text='{"summary": "Cut off',
                provider="nvidia",
                model="test-model",
                is_mock=False,
                finish_reason="length",
                usage=LLMUsage(prompt_tokens=10, completion_tokens=5, total_tokens=15),
            )

    settings = Settings(_env_file=None, workflow_max_repair_attempts=1)
    provider = _TruncatedProvider(settings)
    agent = _DummyStructuredAgent(llm_provider=provider, settings=settings)

    with pytest.raises(AgentExecutionError) as exc_info:
        await agent.run(_DummyInput(topic="Truncated diagnostics"))

    assert "Output truncated by token limit (finish_reason=length)" in str(exc_info.value)
    assert exc_info.value.diagnostics is not None
    assert exc_info.value.diagnostics["finish_reason"] == "length"
    assert exc_info.value.diagnostics["truncation_detected"] is True
    assert len(provider.calls) == 2
    assert "Output truncated by token limit" in (provider.calls[1].prompt or "")


@pytest.mark.anyio
async def test_active_env_configuration_and_agent_completion_budget_1800(tmp_path: Path) -> None:
    """Verify active .env budget/reasoning values and end-to-end agent propagation via OpenRouter."""
    import json
    import httpx
    from app.llm.providers.openrouter_provider import OpenRouterProvider

    active_env = Path(__file__).resolve().parents[1] / ".env"
    if active_env.exists():
        loaded = Settings()
        assert loaded.llm_provider == "nvidia"
        assert loaded.workflow_agent_max_tokens == 1800
        assert loaded.workflow_research_gap_max_tokens == 3200
        assert loaded.workflow_agent_call_timeout_seconds == 180.0
        assert loaded.workflow_max_duration_seconds == 420.0
        assert loaded.openrouter_reasoning_effort == "minimal"
        assert loaded.research_synthesis_max_tokens == 2400
        assert loaded.llm_model == "openrouter/free"
        assert loaded.llm_max_retries == 2
        assert loaded.llm_timeout_seconds == 60.0
        assert loaded.nvidia_model == "nvidia/nemotron-3.5-super-vl-120b-a12b"
        assert loaded.nvidia_base_url == "https://integrate.api.nvidia.com/v1"
        assert loaded.nvidia_temperature == 1.0
        assert loaded.nvidia_enable_thinking is False
        assert loaded.nvidia_timeout_seconds == 120.0

    captured: list[dict[str, object]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        captured.append(json.loads(request.content.decode("utf-8")))
        return httpx.Response(
            200,
            json={
                "model": "openrouter/free",
                "choices": [
                    {
                        "finish_reason": "stop",
                        "message": {
                            "role": "assistant",
                            "content": '{"summary": "Completed structured output", "score": 9}',
                        },
                    }
                ],
                "usage": {"prompt_tokens": 20, "completion_tokens": 18, "total_tokens": 38},
            },
        )

    configured = Settings(
        _env_file=None,
        data_dir=tmp_path,
        llm_provider="openrouter",
        llm_model="openrouter/free",
        openrouter_api_key="sk-or-v1-unit-test-0001",  # type: ignore[arg-type]
        openrouter_reasoning_effort="low",
        workflow_agent_max_tokens=1800,
    )
    provider = OpenRouterProvider(settings=configured, transport=httpx.MockTransport(handler))
    agent = _DummyStructuredAgent(llm_provider=provider, settings=configured)
    result = await agent.run(_DummyInput(topic="Agent budget verification"))

    assert result.output.summary == "Completed structured output"
    assert result.output.score == 9
    assert len(captured) == 1
    assert captured[0]["model"] == "openrouter/free"
    assert captured[0]["max_tokens"] == 1800
    assert captured[0]["reasoning"] == {"effort": "low"}

    # MockProvider continues working independently with the 1800 workflow budget
    mock_provider = MockProvider(
        settings=configured,
        response_text='{"summary": "Mock unaffected", "score": 7}',
    )
    mock_agent = _DummyStructuredAgent(llm_provider=mock_provider, settings=configured)
    mock_result = await mock_agent.run(_DummyInput(topic="Mock check"))
    assert mock_result.output.summary == "Mock unaffected"
    assert mock_provider.calls[0].max_tokens == 1800



