"""Orchestration service for V1.0 RAG-powered direct research synthesis and persistence."""

from __future__ import annotations

from collections.abc import Callable
import time
from typing import Any

from sqlalchemy.orm import Session, sessionmaker
from starlette.concurrency import run_in_threadpool

from app.core.config import Settings, get_settings
from app.core.exceptions import (
    AppError,
    NotFoundError,
    ResearchSynthesisError,
    SynthesisConfigurationError,
)
from app.core.logging import get_logger
from app.core.sanitization import sanitize_workflow_error
from app.database.models import ResearchAnalysisRun
from app.database.repositories import ResearchResultRepository
from app.database.session import get_session_factory
from app.llm import BaseLLMProvider, create_llm_provider
from app.retrieval.hybrid_search import HybridSearchService
from app.synthesis.context_builder import PreparedSynthesisContext, ResearchContextBuilder
from app.synthesis.generator import GeneratedSynthesisPackage, ResearchLLMGenerator
from app.synthesis.retriever import ResearchEvidenceRetriever, RetrievedEvidenceBundle
from app.synthesis.schemas import (
    ResearchAnalysisExecuteResponse,
    ResearchAnalysisRequest,
    ResearchAnalysisResult,
    SynthesisCitationAudit,
    SynthesisDiagnostics,
    SynthesisRetrievalStats,
)

logger = get_logger(__name__)


def _merge_unique_warnings(*lists: list[str]) -> list[str]:
    """Combine warning lists while preserving order and removing exact duplicates."""
    merged: list[str] = []
    seen: set[str] = set()
    for items in lists:
        for item in items:
            if item and item not in seen:
                seen.add(item)
                merged.append(item)
    return merged


class ResearchSynthesisService:
    """Coordinates retrieval, context construction, LLM synthesis, validation, and persistence."""

    def __init__(
        self,
        settings: Settings | None = None,
        *,
        llm_provider: BaseLLMProvider | None = None,
        hybrid_search_service: HybridSearchService | None = None,
        retriever: ResearchEvidenceRetriever | None = None,
        context_builder: ResearchContextBuilder | None = None,
        generator: ResearchLLMGenerator | None = None,
        session_factory_provider: Callable[[], sessionmaker[Session]] = get_session_factory,
    ) -> None:
        self.settings = settings or get_settings()
        self.llm_provider = llm_provider or create_llm_provider(settings=self.settings)
        self._session_factory_provider = session_factory_provider
        self.retriever = retriever or ResearchEvidenceRetriever(
            settings=self.settings,
            hybrid_search_service=hybrid_search_service,
            session_factory_provider=session_factory_provider,
        )
        self.context_builder = context_builder or ResearchContextBuilder(settings=self.settings)
        self.generator = generator or ResearchLLMGenerator(
            llm_provider=self.llm_provider,
            settings=self.settings,
        )

    def _persist_result_sync(
        self,
        *,
        project_id: int,
        result: ResearchAnalysisResult,
    ) -> ResearchAnalysisRun:
        """Persist completed or insufficient_evidence synthesis run in a short-lived session."""
        session_factory = self._session_factory_provider()
        with session_factory() as db:
            repo = ResearchResultRepository(db)
            return repo.create_from_result(
                project_id=project_id,
                result=result,
                settings=self.settings,
            )

    def _persist_failure_sync(
        self,
        *,
        project_id: int,
        research_goal: str,
        selected_paper_count: int,
        include_abstract_fallback: bool,
        safe_error_message: str,
        diagnostics_json: dict[str, Any] | None = None,
    ) -> None:
        """Persist one sanitized failed ResearchAnalysisRun audit record in a short-lived session."""
        session_factory = self._session_factory_provider()
        resolved_model = (
            diagnostics_json.get("routed_model") or diagnostics_json.get("model")
            if isinstance(diagnostics_json, dict)
            else None
        ) or self.llm_provider.default_model
        with session_factory() as db:
            repo = ResearchResultRepository(db)
            try:
                repo.create_failed_run(
                    project_id=project_id,
                    research_goal=research_goal,
                    provider=self.llm_provider.provider_name,
                    model=str(resolved_model),
                    is_mock=(self.llm_provider.provider_name == "mock"),
                    error_message=safe_error_message,
                    selected_paper_count=selected_paper_count,
                    include_abstract_fallback=include_abstract_fallback,
                    diagnostics_json=diagnostics_json,
                    settings=self.settings,
                )
            except NotFoundError:
                pass

    @staticmethod
    def _build_retrieval_stats(
        bundle: RetrievedEvidenceBundle,
        prepared: PreparedSynthesisContext,
    ) -> SynthesisRetrievalStats:
        """Merge retriever statistics with context-budget telemetry."""
        return bundle.stats.model_copy(
            update={
                "per_paper_source_counts": dict(prepared.per_paper_included_counts),
                "truncated_source_count": prepared.truncated_source_count,
                "context_char_count": prepared.total_context_chars,
            }
        )

    def _build_failure_diagnostics(
        self,
        *,
        gen_diag: dict[str, Any] | None,
        retrieval_stats: SynthesisRetrievalStats,
        duration_ms: float,
        default_stage: str,
        safe_error: str,
    ) -> dict[str, Any]:
        """Merge generator failure telemetry with retrieval metrics without hardcoding stale zeros."""
        base: dict[str, Any] = {
            "provider": self.llm_provider.provider_name,
            "model": self.llm_provider.default_model,
            "routed_model": None,
            "is_mock": (self.llm_provider.provider_name == "mock"),
            "prompt_version": self.generator.prompt_builder.prompt_version,
            "max_tokens_budget": self.generator.max_tokens,
            "http_attempts": 0,
            "attempts": [],
            "finish_reason": None,
            "repair_attempts_used": 0,
            "usage": None,
            "duration_ms": duration_ms,
            "failed_stage": default_stage,
            "error_detail": safe_error[:600],
        }
        if isinstance(gen_diag, dict):
            for key in (
                "provider",
                "model",
                "routed_model",
                "is_mock",
                "prompt_version",
                "max_tokens_budget",
                "http_attempts",
                "attempts",
                "finish_reason",
                "repair_attempts_used",
                "usage",
                "failed_stage",
                "error_detail",
            ):
                if key in gen_diag and gen_diag[key] is not None:
                    base[key] = gen_diag[key]
        base["duration_ms"] = duration_ms
        base["retrieval"] = retrieval_stats.model_dump(mode="json")
        return SynthesisDiagnostics.model_validate(base).model_dump(mode="json")

    async def execute_analysis(
        self,
        project_id: int,
        request: ResearchAnalysisRequest,
    ) -> ResearchAnalysisExecuteResponse:
        """Execute end-to-end V1.0 RAG research synthesis with isolated DB sessions."""
        if isinstance(project_id, bool) or project_id < 1:
            raise SynthesisConfigurationError("project_id must be a positive integer.")
        if not isinstance(request, ResearchAnalysisRequest):
            raise SynthesisConfigurationError(
                f"Expected ResearchAnalysisRequest, got {type(request).__name__}."
            )

        started = time.monotonic()
        deadline = started + self.generator.max_duration_seconds

        # 1. Validate project/papers and retrieve balanced evidence (short-lived DB read inside retriever).
        bundle = await self.retriever.retrieve(
            project_id,
            research_goal=request.research_goal,
            paper_ids=request.paper_ids,
            include_abstract_fallback=request.include_abstract_fallback,
            max_papers=request.max_papers,
            max_sources=request.max_sources,
        )

        # 2. Build bounded, injection-hardened context.
        prepared = self.context_builder.build(
            bundle,
            max_context_chars=request.max_context_chars,
        )
        retrieval_stats = self._build_retrieval_stats(bundle, prepared)

        # 3. Short-circuit cleanly without invoking LLM when no usable evidence exists.
        if not bundle.has_evidence or not prepared.included_sources:
            warnings = _merge_unique_warnings(
                bundle.warnings,
                [
                    "Insufficient evidence: no indexed chunks or eligible abstracts were available to run synthesis."
                ],
            )
            diagnostics = SynthesisDiagnostics(
                provider=self.llm_provider.provider_name,
                model=self.llm_provider.default_model,
                routed_model=None,
                is_mock=(self.llm_provider.provider_name == "mock"),
                prompt_version=self.generator.prompt_builder.prompt_version,
                max_tokens_budget=self.generator.max_tokens,
                http_attempts=0,
                attempts=[],
                finish_reason=None,
                repair_attempts_used=0,
                usage=None,
                duration_ms=round((time.monotonic() - started) * 1000.0, 3),
                retrieval=retrieval_stats,
            )
            insufficient_result = ResearchAnalysisResult(
                project_id=project_id,
                research_goal=bundle.research_goal,
                status="insufficient_evidence",
                include_abstract_fallback=request.include_abstract_fallback,
                selected_paper_ids=bundle.selected_paper_ids,
                synthesis=None,
                referenced_sources=[],
                citation_audit=SynthesisCitationAudit(
                    cited_source_ids=[],
                    unknown_source_ids=[],
                    paper_mismatched_source_ids=[],
                    abstract_only_source_ids=[],
                    abstract_only_paper_ids=[],
                    all_citations_valid=True,
                    citations_grounded=False,
                    verified_claims=False,
                ),
                warnings=warnings,
                diagnostics=diagnostics,
            )
            persisted = await run_in_threadpool(
                self._persist_result_sync,
                project_id=project_id,
                result=insufficient_result,
            )
            validated_result = ResearchAnalysisResult.model_validate(persisted.result_json)
            return ResearchAnalysisExecuteResponse(
                analysis_id=persisted.id,
                project_id=persisted.project_id,
                status=validated_result.status,
                created_at=persisted.created_at,
                result=validated_result,
            )

        # 4. Generate structured 7-section synthesis + validate citations & hydrate DB metadata
        #    (no SQLite session held open during external LLM calls).
        try:
            generated: GeneratedSynthesisPackage = await self.generator.generate(
                bundle,
                prepared,
                deadline_monotonic=deadline,
            )
        except AppError as exc:
            safe_msg = sanitize_workflow_error(exc.message, self.settings)
            failure_diag = self._build_failure_diagnostics(
                gen_diag=getattr(exc, "diagnostics", None),
                retrieval_stats=retrieval_stats,
                duration_ms=round((time.monotonic() - started) * 1000.0, 3),
                default_stage="llm_generation",
                safe_error=safe_msg,
            )
            await run_in_threadpool(
                self._persist_failure_sync,
                project_id=project_id,
                research_goal=bundle.research_goal,
                selected_paper_count=len(bundle.selected_paper_ids),
                include_abstract_fallback=request.include_abstract_fallback,
                safe_error_message=safe_msg,
                diagnostics_json=failure_diag,
            )
            raise type(exc)(safe_msg, status_code=exc.status_code) from exc
        except Exception as exc:
            logger.exception(
                "Unhandled error during V1.0 synthesis for project_id=%d (%s)",
                project_id,
                type(exc).__name__,
            )
            safe_msg = "An unexpected internal error occurred during research synthesis."
            failure_diag = self._build_failure_diagnostics(
                gen_diag=None,
                retrieval_stats=retrieval_stats,
                duration_ms=round((time.monotonic() - started) * 1000.0, 3),
                default_stage="unexpected_error",
                safe_error=safe_msg,
            )
            await run_in_threadpool(
                self._persist_failure_sync,
                project_id=project_id,
                research_goal=bundle.research_goal,
                selected_paper_count=len(bundle.selected_paper_ids),
                include_abstract_fallback=request.include_abstract_fallback,
                safe_error_message=safe_msg,
                diagnostics_json=failure_diag,
            )
            raise ResearchSynthesisError(safe_msg, status_code=500) from exc

        outcome = generated.outcome
        merged_warnings = _merge_unique_warnings(bundle.warnings, outcome.warnings)

        diagnostics = SynthesisDiagnostics(
            provider=generated.provider,
            model=generated.model,
            routed_model=generated.routed_model,
            is_mock=generated.is_mock,
            prompt_version=generated.prompt_version,
            max_tokens_budget=generated.max_tokens_budget,
            temperature=generated.temperature,
            http_attempts=generated.http_attempts,
            attempts=list(generated.attempts),
            finish_reason=generated.finish_reason,
            repair_attempts_used=generated.repair_attempts_used,
            usage=generated.usage,
            duration_ms=round((time.monotonic() - started) * 1000.0, 3),
            retrieval=retrieval_stats,
        )

        completed_result = ResearchAnalysisResult(
            project_id=project_id,
            research_goal=bundle.research_goal,
            status="completed",
            include_abstract_fallback=request.include_abstract_fallback,
            selected_paper_ids=bundle.selected_paper_ids,
            synthesis=outcome.synthesis,
            referenced_sources=outcome.referenced_sources,
            citation_audit=outcome.citation_audit,
            warnings=merged_warnings,
            diagnostics=diagnostics,
        )

        # 5. Persist completed result in a short-lived SQLite transaction.
        persisted = await run_in_threadpool(
            self._persist_result_sync,
            project_id=project_id,
            result=completed_result,
        )
        sanitized_result = ResearchAnalysisResult.model_validate(persisted.result_json)
        return ResearchAnalysisExecuteResponse(
            analysis_id=persisted.id,
            project_id=persisted.project_id,
            status=sanitized_result.status,
            created_at=persisted.created_at,
            result=sanitized_result,
        )
