"""ResearchOrchestrator coordinating all six specialized agents with short-lived DB reads."""

from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
import time
from typing import Any

from sqlalchemy.orm import Session, sessionmaker
from starlette.concurrency import run_in_threadpool

from app.agents.base import sanitize_workflow_error
from app.agents.citation_auditor import EvidenceCitationAgent
from app.agents.comparator import ComparisonAgent
from app.agents.gap_analyst import ResearchGapAgent
from app.agents.literature_reviewer import LiteratureReviewAgent
from app.agents.paper_analyst import PaperAnalysisAgent
from app.agents.planner import PlannerRetrieverFn, ResearchPlannerAgent
from app.agents.registry import TrustedEvidenceRegistry
from app.agents.schemas import (
    AgentStageTrace,
    CandidateEvidence,
    ComparisonOutput,
    EvidenceCitationOutput,
    FinalCitationValidationSummary,
    LiteratureReviewOutput,
    MultiAgentWorkflowRequest,
    PaperAnalysisOutput,
    PaperOverview,
    ResearchGapOutput,
    ResearchPlannerOutput,
    ResearchWorkflowResult,
    RetrievalPlanQuery,
    WorkflowExecutionDiagnostics,
    WorkflowResourceLimits,
    WorkflowResultStatus,
)
from app.core.config import Settings, get_settings
from app.core.exceptions import (
    AgentExecutionError,
    AppError,
    EvidenceRegistryError,
    WorkflowConfigurationError,
    WorkflowTimeoutError,
)
from app.core.logging import get_logger
from app.database.repositories import DocumentRepository, PaperRepository, ProjectRepository
from app.database.session import get_session_factory
from app.ingestion.chunker import SentenceChunker
from app.llm import BaseLLMProvider, create_llm_provider
from app.retrieval.hybrid_search import HybridSearchService
from app.schemas.llm import LLMUsage
from app.schemas.retrieval import HybridSearchRequest

logger = get_logger(__name__)


@dataclass(frozen=True)
class _SelectedPaperSnapshot:
    """Plain detached preflight snapshot loaded inside a short-lived SQLite session."""

    overview: PaperOverview
    chunks_file_path: str | None
    chunk_count: int
    abstract: str | None


@dataclass(frozen=True)
class _PreflightResult:
    """Detached preflight state returned after closing the SQLite session."""

    snapshots: tuple[_SelectedPaperSnapshot, ...]
    warnings: tuple[str, ...]


@dataclass
class _WorkflowRunState:
    """Mutable execution telemetry retained for both success and failure diagnostics."""

    started_monotonic: float
    deadline_monotonic: float
    limits: WorkflowResourceLimits
    execution_order: list[str] = field(default_factory=list)
    stage_traces: list[AgentStageTrace] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    selected_paper_ids: list[int] = field(default_factory=list)


class ResearchOrchestrator:
    """Deterministic multi-agent coordinator executing the full literature-review pipeline."""

    def __init__(
        self,
        settings: Settings | None = None,
        *,
        llm_provider: BaseLLMProvider | None = None,
        hybrid_search_service: HybridSearchService | None = None,
        session_factory_provider: Callable[[], sessionmaker[Session]] = get_session_factory,
        planner_agent: ResearchPlannerAgent | None = None,
        paper_analysis_agent: PaperAnalysisAgent | None = None,
        comparison_agent: ComparisonAgent | None = None,
        research_gap_agent: ResearchGapAgent | None = None,
        citation_agent: EvidenceCitationAgent | None = None,
        literature_review_agent: LiteratureReviewAgent | None = None,
        planner_retriever: PlannerRetrieverFn | None = None,
        allow_scripted_mock_audit: bool = False,
        use_deterministic_mock_review_fallback: bool = False,
        max_initial_chunks_per_paper: int | None = None,
    ) -> None:
        self.settings = settings or get_settings()
        self.llm_provider = llm_provider or create_llm_provider(settings=self.settings)
        self.hybrid_search_service = hybrid_search_service
        self._session_factory_provider = session_factory_provider
        self._planner_retriever = planner_retriever
        resolved_chunk_cap = (
            max_initial_chunks_per_paper
            if max_initial_chunks_per_paper is not None
            else self.settings.workflow_max_initial_chunks_per_paper
        )
        if resolved_chunk_cap < 1:
            raise WorkflowConfigurationError(
                f"max_initial_chunks_per_paper must be >= 1 (got {resolved_chunk_cap})."
            )
        self.max_initial_chunks_per_paper = resolved_chunk_cap

        self.planner_agent = planner_agent or ResearchPlannerAgent(
            llm_provider=self.llm_provider,
            settings=self.settings,
        )
        self.paper_analysis_agent = paper_analysis_agent or PaperAnalysisAgent(
            llm_provider=self.llm_provider,
            settings=self.settings,
        )
        self.comparison_agent = comparison_agent or ComparisonAgent(
            llm_provider=self.llm_provider,
            settings=self.settings,
        )
        self.research_gap_agent = research_gap_agent or ResearchGapAgent(
            llm_provider=self.llm_provider,
            settings=self.settings,
            max_tokens=self.settings.workflow_research_gap_max_tokens,
        )
        self.citation_agent = citation_agent or EvidenceCitationAgent(
            llm_provider=self.llm_provider,
            settings=self.settings,
            allow_scripted_mock_assessments=allow_scripted_mock_audit,
        )
        self.literature_review_agent = literature_review_agent or LiteratureReviewAgent(
            llm_provider=self.llm_provider,
            settings=self.settings,
            use_deterministic_mock_fallback=use_deterministic_mock_review_fallback,
        )

    def _resource_limits_snapshot(self) -> WorkflowResourceLimits:
        """Capture effective resource limits from active Settings."""
        return WorkflowResourceLimits(
            max_papers=self.settings.workflow_max_papers,
            max_concurrent_llm_calls=self.settings.workflow_max_concurrent_llm_calls,
            agent_max_tokens=self.settings.workflow_agent_max_tokens,
            research_gap_max_tokens=self.settings.workflow_research_gap_max_tokens,
            agent_call_timeout_seconds=self.settings.workflow_agent_call_timeout_seconds,
            max_duration_seconds=self.settings.workflow_max_duration_seconds,
            max_repair_attempts=self.settings.workflow_max_repair_attempts,
            max_initial_chunks_per_paper=self.max_initial_chunks_per_paper,
        )

    @staticmethod
    def _check_deadline(deadline_monotonic: float, stage_label: str) -> None:
        """Fail cleanly with WorkflowTimeoutError if the overall duration budget is exceeded."""
        if time.monotonic() >= deadline_monotonic:
            raise WorkflowTimeoutError(
                f"Multi-agent workflow exceeded configured duration limit before stage '{stage_label}'."
            )

    def _load_preflight_sync(
        self,
        project_id: int,
        request: MultiAgentWorkflowRequest,
    ) -> _PreflightResult:
        """Validate project and snapshot selected papers inside a short-lived SQLite session."""
        if (
            request.max_papers is not None
            and request.max_papers > self.settings.workflow_max_papers
        ):
            raise WorkflowConfigurationError(
                f"Requested max_papers ({request.max_papers}) exceeds configured "
                f"workflow_max_papers ({self.settings.workflow_max_papers})."
            )

        session_factory = self._session_factory_provider()
        with session_factory() as db:
            ProjectRepository(db).get_by_id(project_id)
            selected_links = PaperRepository(db).list_project_papers(
                project_id,
                selected_only=True,
            )

            warnings: list[str] = []
            ordered_links = sorted(selected_links, key=lambda link: link.paper_id)

            if request.paper_ids is not None:
                requested_set = set(request.paper_ids)
                present_ids = {link.paper_id for link in ordered_links}
                missing_or_unselected = sorted(requested_set - present_ids)
                if missing_or_unselected:
                    warnings.append(
                        f"Ignored requested paper_ids not selected in project {project_id}: {missing_or_unselected}."
                    )
                ordered_links = [
                    link for link in ordered_links if link.paper_id in requested_set
                ]

            if request.max_papers is None:
                if len(ordered_links) > self.settings.workflow_max_papers:
                    raise WorkflowConfigurationError(
                        f"Selected paper count ({len(ordered_links)}) exceeds configured "
                        f"workflow_max_papers ({self.settings.workflow_max_papers})."
                    )
            elif len(ordered_links) > request.max_papers:
                warnings.append(
                    f"Capped selected papers from {len(ordered_links)} to max_papers={request.max_papers}."
                )
                ordered_links = ordered_links[: request.max_papers]

            doc_repo = DocumentRepository(db)
            snapshots: list[_SelectedPaperSnapshot] = []
            for link in ordered_links:
                paper = link.paper
                doc = doc_repo.get_by_paper_id(paper.id)
                has_valid_chunks = bool(
                    doc is not None
                    and doc.chunking_status == "chunked"
                    and doc.chunks_file_path
                    and doc.chunk_count > 0
                )
                overview = PaperOverview(
                    paper_id=paper.id,
                    title=paper.title,
                    authors=list(paper.authors or []),
                    doi=paper.doi,
                    publication_year=paper.publication_year,
                    source=paper.source,
                    has_chunks=has_valid_chunks,
                )
                snapshots.append(
                    _SelectedPaperSnapshot(
                        overview=overview,
                        chunks_file_path=doc.chunks_file_path if has_valid_chunks and doc else None,
                        chunk_count=doc.chunk_count if has_valid_chunks and doc else 0,
                        abstract=paper.abstract,
                    )
                )

            return _PreflightResult(
                snapshots=tuple(snapshots),
                warnings=tuple(warnings),
            )

    def _load_initial_evidence_sync(
        self,
        *,
        snapshots: Sequence[_SelectedPaperSnapshot],
        include_abstract_fallback: bool,
    ) -> tuple[list[CandidateEvidence], list[PaperOverview], list[str]]:
        """Read initial chunks and optional abstracts outside any SQLite transaction."""
        candidates: list[CandidateEvidence] = []
        updated_overviews: list[PaperOverview] = []
        warnings: list[str] = []

        for snap in snapshots:
            pid = snap.overview.paper_id
            overview = snap.overview
            loaded_chunks: list[CandidateEvidence] = []

            if snap.chunks_file_path:
                try:
                    resolved_path = self.settings.resolve_data_path(snap.chunks_file_path)
                    if not resolved_path.is_file():
                        warnings.append(
                            f"Chunk file missing on disk for paper_id={pid}; falling back if enabled."
                        )
                    else:
                        chunk_records = SentenceChunker.read_chunks_jsonl(resolved_path)
                        chunk_records.sort(key=lambda c: (c.chunk_index, c.chunk_id))
                        total_available = len(chunk_records)
                        was_truncated = total_available > self.max_initial_chunks_per_paper
                        if was_truncated:
                            chunk_records = chunk_records[: self.max_initial_chunks_per_paper]
                            warnings.append(
                                f"Initial evidence for paper_id={pid} truncated to {len(chunk_records)} "
                                f"of {total_available} chunk(s) (workflow_max_initial_chunks_per_paper="
                                f"{self.max_initial_chunks_per_paper}); analysis reflects partial chunk coverage."
                            )
                        overview = overview.model_copy(
                            update={
                                "initial_evidence_truncated": was_truncated,
                                "total_available_chunks": total_available,
                                "loaded_initial_chunks": len(chunk_records),
                            }
                        )
                        loaded_chunks = [
                            CandidateEvidence.from_chunk_record(chunk) for chunk in chunk_records
                        ]
                except Exception as exc:
                    safe_err = sanitize_workflow_error(str(exc), self.settings)
                    warnings.append(
                        f"Failed reading chunks for paper_id={pid}: {safe_err}"
                    )

            updated_overviews.append(overview)
            if loaded_chunks:
                candidates.extend(loaded_chunks)
            elif include_abstract_fallback and snap.abstract and snap.abstract.strip():
                candidates.append(
                    CandidateEvidence(
                        paper_id=pid,
                        chunk_id=f"paper:{pid}:abstract",
                        chunk_index=0,
                        text=snap.abstract.strip(),
                        evidence_kind="abstract",
                        title=overview.title,
                        doi=overview.doi,
                        publication_year=overview.publication_year,
                        source=overview.source,
                    )
                )
            else:
                warnings.append(
                    f"No chunk or eligible abstract evidence loaded for paper_id={pid}."
                )

        return candidates, updated_overviews, warnings

    def _build_planner_retriever(
        self,
        *,
        project_id: int,
        selected_paper_ids: list[int],
    ) -> PlannerRetrieverFn | None:
        """Build a project- and paper-scoped retrieval callback for planner queries."""
        if self._planner_retriever is not None:
            selected_set = set(selected_paper_ids)

            async def _wrapped_custom(plan_query: RetrievalPlanQuery) -> list[CandidateEvidence]:
                maybe_hits = self._planner_retriever(plan_query)  # type: ignore[misc]
                import inspect

                raw_hits = (
                    list(await maybe_hits)
                    if inspect.isawaitable(maybe_hits)
                    else list(maybe_hits)
                )
                return [item for item in raw_hits if item.paper_id in selected_set]

            return _wrapped_custom

        if self.hybrid_search_service is None:
            return None

        selected_set = set(selected_paper_ids)
        hybrid_service = self.hybrid_search_service
        default_top_k = min(self.settings.rag_max_sources, 10)

        async def _hybrid_retriever(plan_query: RetrievalPlanQuery) -> list[CandidateEvidence]:
            target_ids = (
                [pid for pid in plan_query.target_paper_ids if pid in selected_set]
                if plan_query.target_paper_ids
                else list(selected_paper_ids)
            )
            if not target_ids:
                return []
            search_req = HybridSearchRequest(
                query=plan_query.query,
                paper_ids=target_ids,
                candidate_top_k=self.settings.hybrid_default_candidate_top_k,
                top_k=default_top_k,
            )
            response = await hybrid_service.hybrid_search(project_id, search_req)
            return [
                CandidateEvidence.from_hybrid_hit(hit)
                for hit in response.results
                if hit.paper_id in selected_set
            ]

        return _hybrid_retriever

    def _build_empty_review_bundle(
        self,
        *,
        project_id: int,
        research_goal: str,
        registry: TrustedEvidenceRegistry,
        reason: str,
    ) -> tuple[EvidenceCitationOutput, LiteratureReviewOutput]:
        """Build deterministic controlled insufficient-evidence review when zero selected papers exist."""
        mode = "mock" if self.llm_provider.provider_name == "mock" else "rules_only"
        audit = EvidenceCitationOutput(assessment_mode=mode)  # type: ignore[arg-type]
        validation = FinalCitationValidationSummary(
            all_citations_valid=True,
            total_cited_sources=0,
            valid_source_ids=[],
            unknown_source_ids=[],
            provenance_mismatch_ids=[],
            verified_claim_count=0,
            unsupported_or_uncertain_claim_count=0,
        )
        review = LiteratureReviewOutput(
            status="insufficient_evidence",
            title=f"Literature Review (Insufficient Evidence): {research_goal[:120]}",
            executive_summary=reason,
            research_background_and_scope=research_goal,
            thematic_sections=[],
            comparison_synthesis="No selected papers available to compare.",
            findings_and_disagreements="No selected papers available to analyze findings.",
            verified_observations=[],
            partially_supported_claims=[],
            unsupported_claims=[],
            contradicted_claims=[],
            uncertain_claims=[],
            candidate_research_gaps=[],
            evidence_limitations=[reason],
            unsupported_or_uncertain_claims=[],
            cited_sources=[],
            referenced_sources=[],
            final_citation_validation=validation,
        )
        _ = project_id
        _ = registry
        return audit, review

    def _build_failure_diagnostics(
        self,
        state: _WorkflowRunState,
        exc: AppError,
    ) -> dict[str, Any]:
        """Build sanitized failure telemetry from partial workflow and stage state."""
        elapsed_ms = round((time.monotonic() - state.started_monotonic) * 1000.0, 3)
        raw_agent_diag = getattr(exc, "diagnostics", None)
        agent_diag = raw_agent_diag if isinstance(raw_agent_diag, dict) else {}
        failure_stage = (
            agent_diag.get("stage_name")
            or getattr(exc, "stage_name", None)
            or (state.execution_order[-1] if state.execution_order else "workflow")
        )
        failure_status = agent_diag.get("status")
        if failure_status not in ("completed", "degraded", "failed", "timed_out"):
            failure_status = "timed_out" if isinstance(exc, WorkflowTimeoutError) else "failed"
        safe_error = sanitize_workflow_error(exc.message, self.settings)
        traces = list(state.stage_traces)

        if not any(
            trace.stage_name == failure_stage and trace.status in ("failed", "timed_out")
            for trace in traces
        ):
            provider = str(agent_diag.get("provider") or self.llm_provider.provider_name)
            requested_model = str(
                agent_diag.get("requested_model") or self.llm_provider.default_model
            )
            actual_model = str(agent_diag.get("actual_model") or requested_model)
            usage_obj = None
            raw_usage = agent_diag.get("usage")
            if isinstance(raw_usage, dict):
                try:
                    usage_obj = LLMUsage(
                        prompt_tokens=int(raw_usage.get("prompt_tokens") or 0),
                        completion_tokens=int(raw_usage.get("completion_tokens") or 0),
                        total_tokens=int(raw_usage.get("total_tokens") or 0),
                        reasoning_tokens=raw_usage.get("reasoning_tokens"),
                    )
                except Exception:
                    usage_obj = None
            raw_models = agent_diag.get("models_observed")
            models_observed = (
                [str(m) for m in raw_models if m]
                if isinstance(raw_models, list)
                else [actual_model]
            ) or [actual_model]
            try:
                duration_ms = float(agent_diag.get("duration_ms", elapsed_ms))
            except (TypeError, ValueError):
                duration_ms = elapsed_ms
            try:
                total_calls = max(1, int(agent_diag.get("total_calls") or 1))
                repair_attempts_used = max(0, int(agent_diag.get("repair_attempts_used") or 0))
            except (TypeError, ValueError):
                total_calls = 1
                repair_attempts_used = 0
            traces.append(
                AgentStageTrace(
                    stage_name=str(failure_stage),
                    provider=provider,
                    requested_model=requested_model,
                    actual_model=actual_model,
                    models_observed=models_observed,
                    is_mock=bool(agent_diag.get("is_mock", provider == "mock")),
                    usage=usage_obj,
                    usage_calls=1 if usage_obj is not None else 0,
                    total_calls=total_calls,
                    repair_attempts_used=repair_attempts_used,
                    duration_ms=max(0.0, duration_ms),
                    status=failure_status,
                    error_message=safe_error,
                )
            )

        diagnostics = WorkflowExecutionDiagnostics.from_stage_traces(
            workflow_version=self.settings.workflow_version,
            resource_limits=state.limits,
            stage_traces=traces,
            total_duration_ms=elapsed_ms,
            execution_order=state.execution_order,
            warnings=state.warnings,
        )
        provider_name = str(agent_diag.get("provider") or self.llm_provider.provider_name)
        provider_http_timeout = (
            self.settings.nvidia_timeout_seconds
            if provider_name == "nvidia"
            else self.settings.llm_timeout_seconds
        )
        attempts = agent_diag.get("attempts")
        if not isinstance(attempts, list):
            attempts = []
        raw_finish_reason = agent_diag.get("finish_reason")
        if not raw_finish_reason:
            for attempt in reversed(attempts):
                if isinstance(attempt, dict) and attempt.get("finish_reason"):
                    raw_finish_reason = attempt.get("finish_reason")
                    break
        finish_reason = str(raw_finish_reason) if raw_finish_reason else None
        truncation_detected = (
            bool(agent_diag.get("truncation_detected")) or finish_reason == "length"
        )
        timeout_info: dict[str, Any] = {
            "agent_call_timeout_seconds": self.settings.workflow_agent_call_timeout_seconds,
            "workflow_max_duration_seconds": self.settings.workflow_max_duration_seconds,
            "provider_http_timeout_seconds": provider_http_timeout,
            "llm_timeout_seconds": self.settings.llm_timeout_seconds,
            "nvidia_timeout_seconds": self.settings.nvidia_timeout_seconds,
            "llm_max_retries": self.settings.llm_max_retries,
            "max_repair_attempts": self.settings.workflow_max_repair_attempts,
            "failure_timeout_seconds": agent_diag.get("timeout_seconds"),
            "timeout_kind": agent_diag.get("timeout_kind"),
            "elapsed_seconds": round(elapsed_ms / 1000.0, 3),
        }
        diagnostics = diagnostics.model_copy(
            update={
                "failed_stage": str(failure_stage),
                "error_message": safe_error,
                "provider": provider_name,
                "model": str(agent_diag.get("actual_model") or self.llm_provider.default_model),
                "attempt_diagnostics": attempts,
                "timeout_info": timeout_info,
                "selected_paper_ids": list(state.selected_paper_ids),
                "finish_reason": finish_reason,
                "truncation_detected": truncation_detected,
            }
        )
        return diagnostics.model_dump(mode="json")

    async def run(
        self,
        project_id: int,
        request: MultiAgentWorkflowRequest,
    ) -> ResearchWorkflowResult:
        """Execute all 12 controlled multi-agent stages for a ResearchProject."""
        if isinstance(project_id, bool) or project_id < 1:
            raise WorkflowConfigurationError("project_id must be a positive integer.")

        started_monotonic = time.monotonic()
        state = _WorkflowRunState(
            started_monotonic=started_monotonic,
            deadline_monotonic=started_monotonic + self.settings.workflow_max_duration_seconds,
            limits=self._resource_limits_snapshot(),
        )
        try:
            return await self._run_workflow(project_id, request, state)
        except AppError as exc:
            exc.diagnostics = self._build_failure_diagnostics(state, exc)
            raise

    async def _run_workflow(
        self,
        project_id: int,
        request: MultiAgentWorkflowRequest,
        state: _WorkflowRunState,
    ) -> ResearchWorkflowResult:
        """Execute the workflow stages while updating shared failure telemetry."""
        started_monotonic = state.started_monotonic
        deadline_monotonic = state.deadline_monotonic
        limits = state.limits
        execution_order = state.execution_order
        stage_traces = state.stage_traces
        warnings = state.warnings

        # 1. Preflight (short-lived SQLite session; closes cleanly before any retrieval/LLM work).
        execution_order.append("preflight")
        preflight = await run_in_threadpool(self._load_preflight_sync, project_id, request)
        warnings.extend(preflight.warnings)

        overviews = [snap.overview for snap in preflight.snapshots]
        selected_paper_ids = [paper.paper_id for paper in overviews]
        state.selected_paper_ids = list(selected_paper_ids)

        # Handle zero selected papers cleanly without calling LLMs.
        if not overviews:
            registry = TrustedEvidenceRegistry()
            registry.freeze()
            execution_order.extend(
                [
                    "initial_evidence",
                    "registry_freeze",
                    "evidence_citation",
                    "literature_review",
                    "final_citation_validation",
                ]
            )
            reason = f"No selected papers found for ResearchProject {project_id}."
            warnings.append(reason)
            audit_out, review_out = self._build_empty_review_bundle(
                project_id=project_id,
                research_goal=request.research_goal,
                registry=registry,
                reason=reason,
            )
            total_ms = round((time.monotonic() - started_monotonic) * 1000.0, 3)
            diagnostics = WorkflowExecutionDiagnostics.from_stage_traces(
                workflow_version=self.settings.workflow_version,
                resource_limits=limits,
                stage_traces=stage_traces,
                total_duration_ms=total_ms,
                execution_order=execution_order,
                warnings=warnings,
            )
            return ResearchWorkflowResult(
                status="insufficient_evidence",
                project_id=project_id,
                research_goal=request.research_goal,
                execution_order=execution_order,
                selected_paper_ids=[],
                failed_paper_ids=[],
                insufficient_paper_ids=[],
                registered_evidence_count=0,
                registry_frozen=True,
                warnings=warnings,
                plan=None,
                paper_analyses=[],
                comparison=None,
                research_gaps=None,
                citation_audit=audit_out,
                literature_review=review_out,
                diagnostics=diagnostics,
            )

        # 2. Load initial evidence from disk / fallback abstracts and build unfrozen registry.
        self._check_deadline(deadline_monotonic, "initial_evidence")
        execution_order.append("initial_evidence")
        registry = TrustedEvidenceRegistry()
        initial_candidates, overviews, initial_warnings = await run_in_threadpool(
            self._load_initial_evidence_sync,
            snapshots=preflight.snapshots,
            include_abstract_fallback=request.include_abstract_fallback,
        )
        warnings.extend(initial_warnings)
        if initial_candidates:
            registry.register_batch(initial_candidates, batch_name="initial")

        # 3. ResearchPlannerAgent generates bounded research queries and dimensions.
        self._check_deadline(deadline_monotonic, "research_planner")
        execution_order.append("research_planner")
        planner_input = self.planner_agent.build_input(
            project_id=project_id,
            research_goal=request.research_goal,
            selected_papers=overviews,
            registry=registry,
        )
        plan_res = await self.planner_agent.run(
            planner_input,
            stage_name="research_planner",
            deadline_monotonic=deadline_monotonic,
        )
        stage_traces.append(plan_res.trace)
        plan = plan_res.output

        # 4. Retrieve additional evidence using planner-generated queries (append-only).
        self._check_deadline(deadline_monotonic, "planner_retrieval")
        execution_order.append("planner_retrieval")
        retriever = self._build_planner_retriever(
            project_id=project_id,
            selected_paper_ids=selected_paper_ids,
        )
        if plan.retrieval_queries and retriever is not None:
            retrieval_summary = await self.planner_agent.collect_additional_evidence(
                plan=plan,
                retriever=retriever,
                registry=registry,
            )
            if retrieval_summary.queries_failed > 0:
                warnings.append(
                    f"Planner retrieval failed for {retrieval_summary.queries_failed} query(ies): "
                    f"{list(retrieval_summary.failed_queries)}"
                )
        elif plan.retrieval_queries and retriever is None:
            warnings.append(
                "Planner generated retrieval queries, but no hybrid_search_service or retriever was configured."
            )

        # 5. Freeze TrustedEvidenceRegistry permanently before PaperAnalysisAgent runs.
        execution_order.append("registry_freeze")
        registry.freeze()

        # 6. PaperAnalysisAgent analyzes selected papers with bounded concurrency and isolation.
        self._check_deadline(deadline_monotonic, "paper_analysis")
        execution_order.append("paper_analysis")
        batch_result = await self.paper_analysis_agent.analyze_papers_batch(
            project_id=project_id,
            research_goal=request.research_goal,
            papers=overviews,
            plan=plan,
            registry=registry,
            deadline_monotonic=deadline_monotonic,
        )
        stage_traces.extend(batch_result.traces)

        failed_paper_ids = list(batch_result.failed_paper_ids)
        insufficient_paper_ids = list(batch_result.insufficient_paper_ids)
        for pid in failed_paper_ids:
            failed_item = next(i for i in batch_result.items if i.paper_id == pid)
            warnings.append(
                f"Paper analysis failed for paper_id={pid}: {failed_item.error_message or 'Unknown error'}"
            )
        for pid in insufficient_paper_ids:
            warnings.append(f"Paper {pid} had insufficient evidence and was excluded from synthesis.")

        succeeded_analyses = list(batch_result.succeeded)
        all_analyses_for_audit = [
            item.analysis for item in batch_result.items if item.analysis is not None
        ]

        # Fail closed if all eligible papers crashed during analysis.
        if not succeeded_analyses and failed_paper_ids:
            raise AgentExecutionError(
                f"All eligible papers failed during PaperAnalysisAgent: {failed_paper_ids}",
                status_code=502,
                stage_name="paper_analysis",
            )

        # Controlled insufficient-evidence path when zero papers yielded usable evidence.
        if not succeeded_analyses:
            self._check_deadline(deadline_monotonic, "evidence_citation")
            execution_order.append("evidence_citation")
            audit_input = EvidenceCitationAgent.build_input_from_registry(
                project_id=project_id,
                research_goal=request.research_goal,
                paper_analyses=all_analyses_for_audit,
                comparison=ComparisonOutput(),
                research_gaps=ResearchGapOutput(),
                registry=registry,
            )
            audit_res = await self.citation_agent.audit_with_registry(
                audit_input,
                registry=registry,
                stage_name="evidence_citation",
                deadline_monotonic=deadline_monotonic,
            )
            stage_traces.append(audit_res.trace)

            self._check_deadline(deadline_monotonic, "literature_review")
            execution_order.append("literature_review")
            review_input = LiteratureReviewAgent.build_input_from_registry(
                project_id=project_id,
                research_goal=request.research_goal,
                plan=plan,
                paper_analyses=all_analyses_for_audit,
                comparison=ComparisonOutput(),
                research_gaps=ResearchGapOutput(),
                audit=audit_res.output,
                registry=registry,
                papers=overviews,
            )
            review_res = await self.literature_review_agent.synthesize_with_registry(
                review_input,
                registry=registry,
                stage_name="literature_review",
                deadline_monotonic=deadline_monotonic,
            )
            stage_traces.append(review_res.trace)

            execution_order.append("final_citation_validation")
            final_validation = self._run_final_validation(
                review_out=review_res.output,
                registry=registry,
            )
            final_review = review_res.output.model_copy(
                update={"final_citation_validation": final_validation}
            )
            total_ms = round((time.monotonic() - started_monotonic) * 1000.0, 3)
            diagnostics = WorkflowExecutionDiagnostics.from_stage_traces(
                workflow_version=self.settings.workflow_version,
                resource_limits=limits,
                stage_traces=stage_traces,
                total_duration_ms=total_ms,
                execution_order=execution_order,
                warnings=warnings,
            )
            return ResearchWorkflowResult(
                status="insufficient_evidence",
                project_id=project_id,
                research_goal=request.research_goal,
                execution_order=execution_order,
                selected_paper_ids=selected_paper_ids,
                failed_paper_ids=failed_paper_ids,
                insufficient_paper_ids=insufficient_paper_ids,
                registered_evidence_count=len(registry),
                registry_frozen=registry.is_frozen,
                warnings=warnings,
                plan=plan,
                paper_analyses=all_analyses_for_audit,
                comparison=None,
                research_gaps=None,
                citation_audit=audit_res.output,
                literature_review=final_review,
                diagnostics=diagnostics,
            )

        # 7. ComparisonAgent runs strictly after PaperAnalysisAgent.
        self._check_deadline(deadline_monotonic, "comparison")
        execution_order.append("comparison")
        comp_input = ComparisonAgent.build_input_from_registry(
            project_id=project_id,
            research_goal=request.research_goal,
            plan=plan,
            paper_analyses=succeeded_analyses,
            registry=registry,
        )
        comp_res = await self.comparison_agent.run(
            comp_input,
            stage_name="comparison",
            deadline_monotonic=deadline_monotonic,
        )
        stage_traces.append(comp_res.trace)
        comparison = comp_res.output

        # 8. ResearchGapAgent runs strictly after ComparisonAgent.
        self._check_deadline(deadline_monotonic, "research_gap")
        execution_order.append("research_gap")
        gap_input = ResearchGapAgent.build_input_from_registry(
            project_id=project_id,
            research_goal=request.research_goal,
            plan=plan,
            paper_analyses=succeeded_analyses,
            comparison=comparison,
            registry=registry,
        )
        gap_res = await self.research_gap_agent.run(
            gap_input,
            stage_name="research_gap",
            deadline_monotonic=deadline_monotonic,
        )
        stage_traces.append(gap_res.trace)
        research_gaps = gap_res.output

        # 9. EvidenceCitationAgent audits all upstream claims before LiteratureReviewAgent runs.
        self._check_deadline(deadline_monotonic, "evidence_citation")
        execution_order.append("evidence_citation")
        audit_input = EvidenceCitationAgent.build_input_from_registry(
            project_id=project_id,
            research_goal=request.research_goal,
            paper_analyses=succeeded_analyses,
            comparison=comparison,
            research_gaps=research_gaps,
            registry=registry,
        )
        audit_res = await self.citation_agent.audit_with_registry(
            audit_input,
            registry=registry,
            stage_name="evidence_citation",
            deadline_monotonic=deadline_monotonic,
        )
        stage_traces.append(audit_res.trace)
        citation_audit = audit_res.output

        # 10. LiteratureReviewAgent generates structured review from audited findings & bibliography.
        self._check_deadline(deadline_monotonic, "literature_review")
        execution_order.append("literature_review")
        review_input = LiteratureReviewAgent.build_input_from_registry(
            project_id=project_id,
            research_goal=request.research_goal,
            plan=plan,
            paper_analyses=succeeded_analyses,
            comparison=comparison,
            research_gaps=research_gaps,
            audit=citation_audit,
            registry=registry,
            papers=overviews,
        )
        review_res = await self.literature_review_agent.synthesize_with_registry(
            review_input,
            registry=registry,
            stage_name="literature_review",
            deadline_monotonic=deadline_monotonic,
        )
        stage_traces.append(review_res.trace)

        # 11. Final deterministic citation and provenance validation.
        execution_order.append("final_citation_validation")
        final_validation = self._run_final_validation(
            review_out=review_res.output,
            registry=registry,
        )
        final_review = review_res.output.model_copy(
            update={"final_citation_validation": final_validation}
        )

        # 12. Aggregate diagnostics and return validated ResearchWorkflowResult.
        total_ms = round((time.monotonic() - started_monotonic) * 1000.0, 3)
        overall_status: WorkflowResultStatus
        if final_review.status == "insufficient_evidence":
            overall_status = "insufficient_evidence"
        elif failed_paper_ids:
            overall_status = "partial_failure"
        else:
            overall_status = "completed"

        diagnostics = WorkflowExecutionDiagnostics.from_stage_traces(
            workflow_version=self.settings.workflow_version,
            resource_limits=limits,
            stage_traces=stage_traces,
            total_duration_ms=total_ms,
            execution_order=execution_order,
            warnings=warnings,
        )
        return ResearchWorkflowResult(
            status=overall_status,
            project_id=project_id,
            research_goal=request.research_goal,
            execution_order=execution_order,
            selected_paper_ids=selected_paper_ids,
            failed_paper_ids=failed_paper_ids,
            insufficient_paper_ids=insufficient_paper_ids,
            registered_evidence_count=len(registry),
            registry_frozen=registry.is_frozen,
            warnings=warnings,
            plan=plan,
            paper_analyses=succeeded_analyses,
            comparison=comparison,
            research_gaps=research_gaps,
            citation_audit=citation_audit,
            literature_review=final_review,
            diagnostics=diagnostics,
        )

    @staticmethod
    def _run_final_validation(
        *,
        review_out: LiteratureReviewOutput,
        registry: TrustedEvidenceRegistry,
    ) -> FinalCitationValidationSummary:
        """Execute Stage 11 deterministic citation gate against frozen TrustedEvidenceRegistry."""
        summary = LiteratureReviewAgent.validate_final_citations(
            thematic_sections=review_out.thematic_sections,
            cited_sources=review_out.cited_sources,
            verified_count=len(review_out.verified_observations),
            non_verified_count=len(review_out.unsupported_or_uncertain_claims),
            registry=registry,
        )
        if not summary.all_citations_valid:
            raise EvidenceRegistryError(
                "Final citation validation failed: "
                f"unknown={summary.unknown_source_ids}, "
                f"mismatch={summary.provenance_mismatch_ids}.",
                status_code=500,
            )
        return summary
