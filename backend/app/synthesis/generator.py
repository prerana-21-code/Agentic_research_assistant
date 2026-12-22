"""Direct single-call LLM generator with bounded structured-output repair for V1.0 synthesis."""

from __future__ import annotations

import asyncio
from dataclasses import dataclass
import inspect
import time
from typing import Any

from pydantic import ValidationError

from app.agents.base import _StructuredParseError, extract_json_object
from app.core.config import Settings, get_settings
from app.core.exceptions import (
    LLMConfigurationError,
    LLMProviderError,
    ResearchSynthesisError,
    SynthesisConfigurationError,
)
from app.core.logging import get_logger
from app.core.sanitization import sanitize_workflow_error
from app.llm.base import BaseLLMProvider
from app.schemas.llm import LLMAttemptDiagnostic, LLMRequest, LLMUsage
from app.synthesis.context_builder import PreparedSynthesisContext
from app.synthesis.prompt_builder import ResearchPromptBuilder
from app.synthesis.retriever import RetrievedEvidenceBundle
from app.synthesis.schemas import LLMSynthesisDraft
from app.synthesis.validator import ResearchOutputValidator, ValidatedSynthesisOutcome

logger = get_logger(__name__)


@dataclass(frozen=True)
class GeneratedSynthesisPackage:
    """Validated 7-section synthesis package paired with complete provider telemetry."""

    outcome: ValidatedSynthesisOutcome
    provider: str
    model: str
    routed_model: str | None
    is_mock: bool
    prompt_version: str
    max_tokens_budget: int
    temperature: float | None
    http_attempts: int
    attempts: tuple[LLMAttemptDiagnostic, ...]
    finish_reason: str | None
    repair_attempts_used: int
    usage: LLMUsage | None
    duration_ms: float


def _merge_usage_totals(
    *,
    prompt_tokens: int,
    completion_tokens: int,
    total_tokens: int,
    reasoning_tokens: int | None,
    has_usage: bool,
) -> LLMUsage | None:
    """Build LLMUsage when at least one usage snapshot or partial count was observed."""
    if not has_usage:
        return None
    return LLMUsage(
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
        total_tokens=total_tokens,
        reasoning_tokens=reasoning_tokens,
    )


class ResearchLLMGenerator:
    """Executes single-call synthesis via BaseLLMProvider under an overall bounded deadline."""

    def __init__(
        self,
        llm_provider: BaseLLMProvider,
        settings: Settings | None = None,
        *,
        prompt_builder: ResearchPromptBuilder | None = None,
        validator: ResearchOutputValidator | None = None,
        max_tokens: int | None = None,
        temperature: float | None = None,
        max_repair_attempts: int | None = None,
        max_duration_seconds: float | None = None,
    ) -> None:
        if not isinstance(llm_provider, BaseLLMProvider):
            raise SynthesisConfigurationError(
                "llm_provider must implement BaseLLMProvider.",
                status_code=400,
            )
        self.llm_provider = llm_provider
        self.settings = settings or get_settings()
        self.prompt_builder = prompt_builder or ResearchPromptBuilder(settings=self.settings)
        self.validator = validator or ResearchOutputValidator()

        resolved_max_tokens = (
            max_tokens
            if max_tokens is not None
            else self.settings.research_synthesis_max_tokens
        )
        if isinstance(resolved_max_tokens, bool) or resolved_max_tokens < 1 or resolved_max_tokens > 32768:
            raise SynthesisConfigurationError(
                f"Synthesis max_tokens must be between 1 and 32768 (got {resolved_max_tokens})."
            )
        self.max_tokens = resolved_max_tokens

        # Temperature stays None unless the caller explicitly overrides it. Each provider
        # then resolves its own configured default (NVIDIA 1.0, OpenRouter 0.2, mock
        # settings.llm_temperature) inside resolve_temperature().
        if temperature is not None and (temperature < 0.0 or temperature > 2.0):
            raise SynthesisConfigurationError(
                f"Synthesis temperature must be between 0.0 and 2.0 (got {temperature})."
            )
        self.temperature = temperature

        resolved_repairs = (
            max_repair_attempts
            if max_repair_attempts is not None
            else self.settings.research_synthesis_max_repair_attempts
        )
        if isinstance(resolved_repairs, bool) or resolved_repairs < 0:
            raise SynthesisConfigurationError(
                f"max_repair_attempts must be non-negative (got {resolved_repairs})."
            )
        self.max_repair_attempts = resolved_repairs

        resolved_duration = (
            max_duration_seconds
            if max_duration_seconds is not None
            else self.settings.research_synthesis_max_duration_seconds
        )
        if isinstance(resolved_duration, bool) or resolved_duration <= 0:
            raise SynthesisConfigurationError(
                f"max_duration_seconds must be positive (got {resolved_duration})."
            )
        self.max_duration_seconds = float(resolved_duration)

    def _parse_draft(self, raw_text: str) -> LLMSynthesisDraft:
        """Extract single JSON object and validate strictly against LLMSynthesisDraft."""
        json_text = extract_json_object(raw_text)
        try:
            return LLMSynthesisDraft.model_validate_json(json_text)
        except ValidationError as exc:
            compact_errors = "; ".join(
                f"{'.'.join(str(part) for part in err['loc']) or 'root'}: {err['msg']}"
                for err in exc.errors()[:5]
            )
            raise _StructuredParseError(
                f"Structured schema validation failed: {compact_errors}"
            ) from exc

    def _build_repair_prompt(
        self,
        *,
        previous_output: str,
        error_detail: str,
        allowed_source_ids: list[str],
        is_truncated: bool = False,
        finish_reason: str | None = None,
    ) -> str:
        """Construct a concise sanitized repair prompt, handling truncated outputs compactly."""
        safe_prev = sanitize_workflow_error(previous_output, self.settings)[:2200]
        safe_err = sanitize_workflow_error(error_detail, self.settings)[:600]
        allowed_preview = ", ".join(allowed_source_ids)

        if is_truncated:
            reason_note = (
                f" (finish_reason={finish_reason})" if finish_reason else ""
            )
            return (
                f"Your previous JSON response was TRUNCATED before completion{reason_note} "
                "and produced incomplete/unbalanced JSON.\n"
                f"Validation error: {safe_err}\n"
                f"Allowed source_ids: [{allowed_preview}]\n\n"
                "Partial previous output:\n"
                f"{safe_prev}\n\n"
                "Repair requirements:\n"
                "1. Return ONE MUCH SHORTER, COMPLETE, syntactically valid JSON object.\n"
                "2. Keep all 7 required top-level keys: executive_summary, paper_analyses, "
                "methodology_comparison, findings_comparison, limitations, "
                "potential_research_gaps, literature_review.\n"
                "3. Limit list items (max 1-2 findings/paper, 1-2 comparison rows, max 2 gaps "
                "with is_verified_finding=false, 1-2 short thematic blocks) and shorten every "
                "narrative field to 1 concise sentence.\n"
                "4. Keep valid citations ({source_id, paper_id}) from the allowed list and "
                "NEVER invent missing evidence, metrics, or citations."
            )

        return (
            "Your previous JSON response failed structured validation or citation checks.\n"
            f"Validation error: {safe_err}\n"
            f"Allowed source_ids in context: [{allowed_preview}]\n\n"
            "Previous output excerpt:\n"
            f"{safe_prev}\n\n"
            "Return ONLY a single corrected, valid JSON object covering all 7 required top-level keys. "
            "Preserve valid citations and keep is_verified_finding=false for gaps. "
            "Do NOT invent any paper details, metrics, or citations."
        )

    def _supports_deadline_args(self) -> tuple[bool, bool]:
        """Inspect injected provider.generate signature for optional deadline/history hooks."""
        try:
            params = inspect.signature(self.llm_provider.generate).parameters
            return ("deadline_monotonic" in params, "attempt_history" in params)
        except (TypeError, ValueError):
            return False, False

    @staticmethod
    def _to_attempt_models(raw_attempts: list[dict[str, Any]]) -> list[LLMAttemptDiagnostic]:
        """Convert validated attempt telemetry dicts into LLMAttemptDiagnostic models safely."""
        models: list[LLMAttemptDiagnostic] = []
        for idx, raw in enumerate(raw_attempts, start=1):
            try:
                normalized = dict(raw)
                normalized["attempt"] = idx
                models.append(LLMAttemptDiagnostic.model_validate(normalized))
            except Exception:
                continue
        return models

    async def generate(
        self,
        bundle: RetrievedEvidenceBundle,
        context: PreparedSynthesisContext,
        *,
        model_override: str | None = None,
        timeout_seconds: float | None = None,
        deadline_monotonic: float | None = None,
    ) -> GeneratedSynthesisPackage:
        """Run single-call synthesis with at most research_synthesis_max_repair_attempts repair.

        Per-HTTP attempt timeouts (llm_timeout_seconds) and bounded retries live inside
        OpenRouterProvider.generate(); this method enforces ONLY the overall synthesis deadline.
        """
        base_request, prompt_version = self.prompt_builder.build_request(
            bundle,
            context,
            model=model_override,
            temperature=self.temperature,
            max_tokens=self.max_tokens,
            metadata={"project_id": bundle.project_id},
        )
        overall_budget = (
            float(timeout_seconds)
            if timeout_seconds is not None
            else self.max_duration_seconds
        )
        if overall_budget <= 0:
            raise SynthesisConfigurationError("timeout_seconds must be positive.")

        started = time.monotonic()
        effective_deadline = (
            deadline_monotonic
            if deadline_monotonic is not None
            else (started + overall_budget)
        )

        total_budgeted_attempts = 1 + self.max_repair_attempts
        current_prompt = base_request.prompt
        repair_attempts_used = 0

        prompt_tokens = 0
        completion_tokens = 0
        total_tokens = 0
        reasoning_tokens_sum: int | None = None
        usage_calls = 0

        requested_model = model_override or self.llm_provider.default_model
        routed_model: str | None = None
        last_finish_reason: str | None = None
        # Effective temperature actually sent by the provider, when it reports one.
        effective_temperature: float | None = self.temperature
        is_mock = self.llm_provider.provider_name == "mock"
        allowed_source_ids = [src.source_id for src in context.included_sources]
        all_attempts_raw: list[dict[str, Any]] = []
        supports_deadline, supports_history = self._supports_deadline_args()

        def _build_failure_diagnostics(
            *,
            failed_stage: str,
            safe_error: str,
            provider_usage: dict[str, Any] | None = None,
        ) -> dict[str, Any]:
            # Include any partial tokens from failed OpenRouter retries if not yet aggregated.
            eff_prompt = prompt_tokens
            eff_comp = completion_tokens
            eff_total = total_tokens
            eff_reasoning = reasoning_tokens_sum
            eff_has_usage = usage_calls > 0
            if isinstance(provider_usage, dict) and provider_usage.get("total_tokens") is not None:
                eff_prompt += int(provider_usage.get("prompt_tokens") or 0)
                eff_comp += int(provider_usage.get("completion_tokens") or 0)
                eff_total += int(provider_usage.get("total_tokens") or 0)
                if provider_usage.get("reasoning_tokens") is not None:
                    eff_reasoning = (eff_reasoning or 0) + int(provider_usage["reasoning_tokens"])
                eff_has_usage = True

            usage_obj = _merge_usage_totals(
                prompt_tokens=eff_prompt,
                completion_tokens=eff_comp,
                total_tokens=eff_total,
                reasoning_tokens=eff_reasoning,
                has_usage=eff_has_usage,
            )
            attempt_models = self._to_attempt_models(all_attempts_raw)
            last_model = routed_model or (
                attempt_models[-1].returned_model if attempt_models else None
            )
            last_fr = last_finish_reason or (
                attempt_models[-1].finish_reason if attempt_models else None
            )
            return {
                "provider": self.llm_provider.provider_name,
                "model": last_model or requested_model,
                "routed_model": last_model,
                "is_mock": is_mock,
                "prompt_version": prompt_version,
                "max_tokens_budget": self.max_tokens,
                "temperature": effective_temperature,
                "http_attempts": len(attempt_models),
                "attempts": [item.model_dump(mode="json") for item in attempt_models],
                "finish_reason": last_fr,
                "repair_attempts_used": repair_attempts_used,
                "usage": usage_obj.model_dump(mode="json") if usage_obj is not None else None,
                "duration_ms": round((time.monotonic() - started) * 1000.0, 3),
                "failed_stage": failed_stage,
                "error_detail": safe_error[:600],
            }

        for attempt in range(total_budgeted_attempts):
            phase_label = "initial" if attempt == 0 else "repair"
            remaining_budget = effective_deadline - time.monotonic()
            if remaining_budget <= 0:
                last_err = (
                    all_attempts_raw[-1].get("error_detail") if all_attempts_raw else None
                )
                msg = (
                    f"Research synthesis exceeded {overall_budget:.1f}s overall duration limit "
                    f"before {phase_label} call"
                )
                if last_err:
                    msg += f" (last error: {last_err})"
                msg += "."
                safe_msg = sanitize_workflow_error(msg, self.settings)
                raise ResearchSynthesisError(
                    safe_msg,
                    status_code=504,
                    diagnostics=_build_failure_diagnostics(
                        failed_stage=f"{phase_label}_generation",
                        safe_error=safe_msg,
                    ),
                )

            request = LLMRequest(
                system_instruction=base_request.system_instruction,
                prompt=current_prompt,
                model=model_override,
                temperature=self.temperature,
                max_tokens=self.max_tokens,
                metadata={
                    **(base_request.metadata or {}),
                    "stage": phase_label,
                    "attempt": attempt,
                },
            )

            call_attempt_log: list[dict[str, Any]] = []
            gen_kwargs: dict[str, Any] = {}
            if supports_deadline:
                gen_kwargs["deadline_monotonic"] = effective_deadline
            if supports_history:
                gen_kwargs["attempt_history"] = call_attempt_log

            try:
                response = await asyncio.wait_for(
                    self.llm_provider.generate(request, **gen_kwargs),
                    timeout=remaining_budget,
                )
            except (TimeoutError, asyncio.TimeoutError) as exc:
                if call_attempt_log:
                    all_attempts_raw.extend(call_attempt_log)
                last_err = (
                    all_attempts_raw[-1].get("error_detail") if all_attempts_raw else None
                )
                logger.warning(
                    "Research synthesis exceeded overall %.1fs deadline during %s (project_id=%d, attempts=%d)",
                    overall_budget,
                    phase_label,
                    bundle.project_id,
                    len(all_attempts_raw),
                )
                msg = (
                    f"Research synthesis timed out after {overall_budget:.1f}s overall deadline "
                    f"during {phase_label}"
                )
                if last_err:
                    msg += f" (prior attempt detail: {last_err})"
                msg += "."
                safe_msg = sanitize_workflow_error(msg, self.settings)
                raise ResearchSynthesisError(
                    safe_msg,
                    status_code=504,
                    diagnostics=_build_failure_diagnostics(
                        failed_stage=f"{phase_label}_generation",
                        safe_error=safe_msg,
                    ),
                ) from exc
            except LLMConfigurationError as exc:
                safe_msg = sanitize_workflow_error(str(exc), self.settings)
                raise SynthesisConfigurationError(
                    safe_msg,
                    status_code=400,
                    diagnostics=_build_failure_diagnostics(
                        failed_stage=f"{phase_label}_generation",
                        safe_error=safe_msg,
                    ),
                ) from exc
            except LLMProviderError as exc:
                if exc.attempts:
                    all_attempts_raw.extend(exc.attempts)
                elif call_attempt_log:
                    all_attempts_raw.extend(call_attempt_log)
                else:
                    all_attempts_raw.append(
                        {
                            "attempt": len(all_attempts_raw) + 1,
                            "phase": phase_label,
                            "http_status": exc.upstream_status,
                            "returned_model": exc.returned_model,
                            "finish_reason": exc.finish_reason,
                            "error_detail": sanitize_workflow_error(exc.message, self.settings)[:400],
                        }
                    )
                if exc.returned_model:
                    routed_model = exc.returned_model
                if exc.finish_reason:
                    last_finish_reason = exc.finish_reason
                safe_msg = sanitize_workflow_error(str(exc), self.settings)
                logger.warning(
                    "Research synthesis LLM provider failed for project_id=%d during %s (HTTP %d, routed_model=%s)",
                    bundle.project_id,
                    phase_label,
                    exc.status_code,
                    routed_model or requested_model,
                )
                raise ResearchSynthesisError(
                    f"LLM provider failed during {phase_label}: {safe_msg}",
                    status_code=exc.status_code,
                    diagnostics=_build_failure_diagnostics(
                        failed_stage=f"{phase_label}_generation",
                        safe_error=safe_msg,
                        provider_usage=exc.usage,
                    ),
                ) from exc

            if call_attempt_log:
                all_attempts_raw.extend(call_attempt_log)
            else:
                all_attempts_raw.append(
                    {
                        "attempt": len(all_attempts_raw) + 1,
                        "phase": phase_label,
                        "http_status": 200,
                        "returned_model": response.model,
                        "finish_reason": response.finish_reason,
                        "prompt_tokens": response.usage.prompt_tokens if response.usage else None,
                        "completion_tokens": response.usage.completion_tokens if response.usage else None,
                        "reasoning_tokens": response.usage.reasoning_tokens if response.usage else None,
                        "output_chars": len(response.text) if response.text is not None else 0,
                        "error_detail": None,
                    }
                )

            routed_model = response.model or routed_model or requested_model
            last_finish_reason = response.finish_reason or last_finish_reason
            reported_temperature = (response.request_metadata or {}).get("temperature")
            if isinstance(reported_temperature, (int, float)) and not isinstance(
                reported_temperature, bool
            ):
                effective_temperature = float(reported_temperature)
            is_mock = response.is_mock
            if response.usage is not None:
                usage_calls += 1
                prompt_tokens += response.usage.prompt_tokens
                completion_tokens += response.usage.completion_tokens
                total_tokens += response.usage.total_tokens
                if response.usage.reasoning_tokens is not None:
                    reasoning_tokens_sum = (reasoning_tokens_sum or 0) + response.usage.reasoning_tokens

            can_repair_next = attempt < self.max_repair_attempts
            try:
                draft = self._parse_draft(response.text)
                outcome = self.validator.validate_and_hydrate(
                    draft,
                    bundle,
                    context,
                    reject_on_invalid_citations=can_repair_next,
                )
                duration_ms = round((time.monotonic() - started) * 1000.0, 3)
                attempt_models = self._to_attempt_models(all_attempts_raw)
                return GeneratedSynthesisPackage(
                    outcome=outcome,
                    provider=response.provider,
                    model=routed_model or requested_model,
                    routed_model=routed_model,
                    is_mock=is_mock,
                    prompt_version=prompt_version,
                    max_tokens_budget=self.max_tokens,
                    temperature=effective_temperature,
                    http_attempts=len(attempt_models),
                    attempts=tuple(attempt_models),
                    finish_reason=last_finish_reason,
                    repair_attempts_used=repair_attempts_used,
                    usage=_merge_usage_totals(
                        prompt_tokens=prompt_tokens,
                        completion_tokens=completion_tokens,
                        total_tokens=total_tokens,
                        reasoning_tokens=reasoning_tokens_sum,
                        has_usage=(usage_calls > 0),
                    ),
                    duration_ms=duration_ms,
                )
            except (_StructuredParseError, ResearchSynthesisError) as parse_or_cite_exc:
                safe_err = sanitize_workflow_error(str(parse_or_cite_exc), self.settings)
                if all_attempts_raw and not all_attempts_raw[-1].get("error_detail"):
                    all_attempts_raw[-1]["error_detail"] = safe_err[:400]

                if not can_repair_next:
                    fail_stage = (
                        "json_parse_and_validation"
                        if attempt == 0
                        else "json_repair"
                    )
                    logger.warning(
                        "Research synthesis structured validation failed after %d repair attempt(s) "
                        "(project_id=%d, finish_reason=%s): %s",
                        repair_attempts_used,
                        bundle.project_id,
                        last_finish_reason,
                        safe_err,
                    )
                    raise ResearchSynthesisError(
                        "Research synthesis returned invalid structured JSON after "
                        f"{repair_attempts_used} repair attempt(s): {safe_err}",
                        status_code=502,
                        diagnostics=_build_failure_diagnostics(
                            failed_stage=fail_stage,
                            safe_error=safe_err,
                        ),
                    ) from parse_or_cite_exc

                repair_attempts_used += 1
                logger.info(
                    "Research synthesis attempt %d failed structured validation (%s); "
                    "running bounded repair attempt %d/%d",
                    attempt + 1,
                    safe_err,
                    repair_attempts_used,
                    self.max_repair_attempts,
                )
                is_truncated = (
                    response.finish_reason == "length"
                    or "Incomplete/unbalanced JSON" in safe_err
                    or "empty response" in safe_err.lower()
                )
                current_prompt = self._build_repair_prompt(
                    previous_output=response.text,
                    error_detail=safe_err,
                    allowed_source_ids=allowed_source_ids,
                    is_truncated=is_truncated,
                    finish_reason=response.finish_reason,
                )

        raise ResearchSynthesisError(
            "Research synthesis failed unexpectedly while exhausting generation budget.",
            status_code=502,
            diagnostics=_build_failure_diagnostics(
                failed_stage="generation",
                safe_error="Unexpected budget exhaustion.",
            ),
        )
