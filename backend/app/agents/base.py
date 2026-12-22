"""Base structured agent abstraction over BaseLLMProvider with bounded JSON validation repair."""

from abc import ABC, abstractmethod
import asyncio
from dataclasses import dataclass
import inspect
import json
import re
import time
from typing import Any, Generic, TypeVar

from pydantic import BaseModel, ValidationError

from app.agents.schemas import (
    AgentClaim,
    AgentStageTrace,
    EvidenceRef,
    extract_paper_id_from_source_id,
)
from app.core.config import Settings, get_settings
from app.core.exceptions import (
    AgentExecutionError,
    LLMProviderError,
    WorkflowConfigurationError,
    WorkflowTimeoutError,
)
from app.core.logging import get_logger
from app.core.sanitization import sanitize_workflow_error
from app.llm.base import BaseLLMProvider
from app.schemas.llm import LLMRequest, LLMUsage

logger = get_logger(__name__)

InputT = TypeVar("InputT", bound=BaseModel)
OutputT = TypeVar("OutputT", bound=BaseModel)

_CODE_FENCE_RE = re.compile(r"^\s*```(?:json)?\s*\n?(.*?)\n?\s*```\s*$", re.DOTALL | re.IGNORECASE)


class _StructuredParseError(Exception):
    """Internal marker separating JSON/schema repairable failures from provider failures."""


def extract_json_object(raw_text: str) -> str:
    """Extract a single JSON object string from raw LLM output, tolerating code fences."""
    if not raw_text or not raw_text.strip():
        raise _StructuredParseError("LLM returned an empty response instead of JSON.")

    stripped = raw_text.strip()
    fence_match = _CODE_FENCE_RE.match(stripped)
    if fence_match is not None:
        stripped = fence_match.group(1).strip()

    if not stripped:
        raise _StructuredParseError("LLM returned an empty fenced block instead of JSON.")

    if stripped.startswith("{") and stripped.endswith("}"):
        return stripped

    # Scan for the first balanced JSON object while respecting string escapes.
    start = stripped.find("{")
    if start == -1:
        raise _StructuredParseError("No JSON object found in LLM output.")

    depth = 0
    in_string = False
    escaped = False
    for idx in range(start, len(stripped)):
        ch = stripped[idx]
        if in_string:
            if escaped:
                escaped = False
            elif ch == "\\":
                escaped = True
            elif ch == '"':
                in_string = False
            continue

        if ch == '"':
            in_string = True
        elif ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return stripped[start : idx + 1]

    raise _StructuredParseError("Incomplete/unbalanced JSON object in LLM output.")


@dataclass(frozen=True)
class AgentExecutionResult(Generic[OutputT]):
    """Typed structured output paired with exact per-stage LLM telemetry."""

    output: OutputT
    trace: AgentStageTrace


def validate_evidence_refs(
    refs: list[EvidenceRef] | tuple[EvidenceRef, ...],
    allowed_source_ids: set[str] | frozenset[str] | None = None,
    *,
    expected_paper_id: int | None = None,
    context_label: str = "citation",
) -> None:
    """Validate workflow-scoped EvidenceRef consistency across specialized agents."""
    for ref in refs:
        embedded_paper_id = extract_paper_id_from_source_id(ref.source_id)
        if ref.paper_id != embedded_paper_id:
            raise ValueError(
                f"{context_label} source_id '{ref.source_id}' conflicts with paper_id={ref.paper_id}."
            )
        if expected_paper_id is not None and ref.paper_id != expected_paper_id:
            raise ValueError(
                f"{context_label} references paper_id={ref.paper_id}, expected {expected_paper_id}."
            )
        if allowed_source_ids is not None and ref.source_id not in allowed_source_ids:
            raise ValueError(
                f"{context_label} cites unknown or out-of-scope source_id '{ref.source_id}'."
            )


def validate_claims_evidence(
    claims: list[AgentClaim],
    allowed_source_ids: set[str] | frozenset[str] | None = None,
    *,
    expected_paper_id: int | None = None,
    context_label: str = "claim",
) -> None:
    """Validate every EvidenceRef across a list of AgentClaim objects."""
    for claim in claims:
        validate_evidence_refs(
            claim.citations,
            allowed_source_ids,
            expected_paper_id=expected_paper_id,
            context_label=f"{context_label} ({claim.claim_id})",
        )


class BaseStructuredAgent(ABC, Generic[InputT, OutputT]):
    """Reusable base class for schema-validated agents built strictly on BaseLLMProvider."""

    def __init__(
        self,
        llm_provider: BaseLLMProvider,
        settings: Settings | None = None,
        *,
        max_tokens: int | None = None,
        temperature: float | None = None,
        max_repair_attempts: int | None = None,
    ) -> None:
        if not isinstance(llm_provider, BaseLLMProvider):
            raise WorkflowConfigurationError(
                "llm_provider must implement BaseLLMProvider.",
                status_code=400,
            )
        self.llm_provider = llm_provider
        self.settings = settings or get_settings()

        resolved_max_tokens = (
            max_tokens if max_tokens is not None else self.settings.workflow_agent_max_tokens
        )
        if resolved_max_tokens < 1 or resolved_max_tokens > 32768:
            raise WorkflowConfigurationError(
                f"Agent max_tokens must be between 1 and 32768 (got {resolved_max_tokens})."
            )
        self.max_tokens = resolved_max_tokens

        # Keep None unless explicitly overridden so each provider resolves its own
        # default (NVIDIA 1.0, OpenRouter 0.2, mock settings.llm_temperature).
        if temperature is not None and (temperature < 0.0 or temperature > 2.0):
            raise WorkflowConfigurationError(
                f"Agent temperature must be between 0.0 and 2.0 (got {temperature})."
            )
        self.temperature = temperature

        resolved_repairs = (
            max_repair_attempts
            if max_repair_attempts is not None
            else self.settings.workflow_max_repair_attempts
        )
        if resolved_repairs < 0:
            raise WorkflowConfigurationError(
                f"max_repair_attempts must be non-negative (got {resolved_repairs})."
            )
        self.max_repair_attempts = resolved_repairs

    @property
    @abstractmethod
    def agent_name(self) -> str:
        """Short canonical identifier of this agent (e.g., 'research_planner')."""

    @property
    @abstractmethod
    def output_schema(self) -> type[OutputT]:
        """Pydantic schema class parsed from the agent's structured JSON output."""

    @abstractmethod
    def build_system_instruction(self, agent_input: InputT) -> str:
        """Build system instruction enforcing role rules and strict JSON output."""

    @abstractmethod
    def build_user_prompt(self, agent_input: InputT) -> str:
        """Build user prompt encapsulating validated input and untrusted evidence blocks."""

    def compact_json_schema(self) -> str:
        """Return a token-frugal JSON schema description for prompts and repair turns."""
        return json.dumps(self.output_schema.model_json_schema(), separators=(",", ":"))

    def _provider_call_supports_extras(self) -> tuple[bool, bool]:
        """Check whether provider.generate accepts optional deadline and attempt-history hooks."""
        try:
            params = inspect.signature(self.llm_provider.generate).parameters
            return ("deadline_monotonic" in params, "attempt_history" in params)
        except (TypeError, ValueError):
            return False, False

    def validate_output(self, output: OutputT, agent_input: InputT) -> OutputT:
        """Optional invariant hook run after schema parsing; raise ValueError to trigger repair."""
        return output

    def _parse_and_validate(self, raw_text: str) -> OutputT:
        """Extract JSON object text and validate strictly against `output_schema`."""
        json_text = extract_json_object(raw_text)
        try:
            return self.output_schema.model_validate_json(json_text)
        except ValidationError as exc:
            compact_errors = "; ".join(
                f"{'.'.join(str(part) for part in err['loc']) or 'root'}: {err['msg']}"
                for err in exc.errors()[:5]
            )
            raise _StructuredParseError(f"Schema validation failed: {compact_errors}") from exc

    def build_repair_guidance(self) -> str:
        """Optional agent-specific constraints included in JSON repair prompts."""
        return ""

    def _build_repair_prompt(self, previous_output: str, error_detail: str) -> str:
        """Construct a concise repair prompt to recover valid schema-compliant JSON."""
        sanitized_prev = sanitize_workflow_error(previous_output, self.settings)[:1800]
        sanitized_err = sanitize_workflow_error(error_detail, self.settings)[:600]
        guidance = self.build_repair_guidance().strip()
        guidance_block = f"{guidance}\n\n" if guidance else ""
        return (
            "Your previous response did not satisfy the required JSON output schema.\n"
            f"Validation error: {sanitized_err}\n"
            f"Required JSON schema: {self.compact_json_schema()}\n\n"
            f"{guidance_block}"
            "Previous response excerpt:\n"
            f"{sanitized_prev}\n\n"
            "Return ONLY a single valid JSON object matching the schema above, with no extra prose."
        )

    @staticmethod
    def _remaining_timeout(deadline_monotonic: float | None) -> float | None:
        """Compute remaining workflow seconds, raising WorkflowTimeoutError once expired."""
        if deadline_monotonic is None:
            return None
        remaining = deadline_monotonic - time.monotonic()
        if remaining <= 0:
            raise WorkflowTimeoutError("Multi-agent workflow exceeded configured maximum duration.")
        return remaining

    async def run(
        self,
        agent_input: InputT,
        *,
        stage_name: str | None = None,
        model_override: str | None = None,
        deadline_monotonic: float | None = None,
    ) -> AgentExecutionResult[OutputT]:
        """Execute structured generation with bounded JSON repair and stage telemetry."""
        resolved_stage = (stage_name or self.agent_name).strip() or self.agent_name
        system_instruction = self.build_system_instruction(agent_input)
        initial_prompt = self.build_user_prompt(agent_input)
        requested_model = model_override or self.llm_provider.default_model

        started = time.monotonic()
        total_calls = 0
        usage_calls = 0
        prompt_tokens = 0
        completion_tokens = 0
        total_tokens = 0
        models_observed: list[str] = []
        seen_models: set[str] = set()
        actual_model = requested_model
        last_finish_reason: str | None = None
        is_mock = self.llm_provider.provider_name == "mock"

        current_prompt = initial_prompt
        repair_attempts_used = 0
        total_budgeted_attempts = 1 + self.max_repair_attempts
        supports_deadline, supports_history = self._provider_call_supports_extras()
        all_attempt_diagnostics: list[dict[str, Any]] = []

        def _usage_dict() -> dict[str, Any] | None:
            if usage_calls <= 0:
                return None
            return {
                "prompt_tokens": prompt_tokens,
                "completion_tokens": completion_tokens,
                "total_tokens": total_tokens,
            }

        def _failure_diagnostics(
            *,
            status: str,
            safe_error: str,
            timeout_seconds: float,
            timeout_kind: str | None = None,
            usage_dict: dict[str, Any] | None = None,
            observed_model: str | None = None,
        ) -> dict[str, Any]:
            resolved_model = observed_model or actual_model
            return {
                "stage_name": resolved_stage,
                "provider": self.llm_provider.provider_name,
                "requested_model": requested_model,
                "actual_model": resolved_model,
                "models_observed": list(models_observed) or [resolved_model],
                "is_mock": is_mock,
                "status": status,
                "error_detail": safe_error[:600],
                "duration_ms": round((time.monotonic() - started) * 1000.0, 3),
                "repair_attempts_used": repair_attempts_used,
                "total_calls": max(1, total_calls),
                "usage": usage_dict,
                "attempts": list(all_attempt_diagnostics),
                "finish_reason": last_finish_reason,
                "truncation_detected": last_finish_reason == "length",
                "timeout_seconds": round(timeout_seconds, 3),
                "timeout_kind": timeout_kind,
                "agent_call_timeout_seconds": self.settings.workflow_agent_call_timeout_seconds,
                "workflow_max_duration_seconds": self.settings.workflow_max_duration_seconds,
            }

        for attempt in range(total_budgeted_attempts):
            remaining_budget = self._remaining_timeout(deadline_monotonic)
            call_timeout = self.settings.workflow_agent_call_timeout_seconds
            if remaining_budget is not None:
                call_timeout = min(call_timeout, remaining_budget)
            call_deadline = time.monotonic() + call_timeout
            if deadline_monotonic is not None:
                call_deadline = min(call_deadline, deadline_monotonic)

            request = LLMRequest(
                system_instruction=system_instruction,
                prompt=current_prompt,
                model=model_override,
                temperature=self.temperature,
                max_tokens=self.max_tokens,
                metadata={
                    "agent": self.agent_name,
                    "stage": resolved_stage,
                    "attempt": attempt,
                },
            )

            call_attempt_log: list[dict[str, Any]] = []
            gen_kwargs: dict[str, Any] = {}
            if supports_deadline:
                gen_kwargs["deadline_monotonic"] = call_deadline
            if supports_history:
                gen_kwargs["attempt_history"] = call_attempt_log

            try:
                response = await asyncio.wait_for(
                    self.llm_provider.generate(request, **gen_kwargs),
                    timeout=call_timeout,
                )
            except (TimeoutError, asyncio.TimeoutError) as exc:
                if call_attempt_log:
                    all_attempt_diagnostics.extend(call_attempt_log)
                if deadline_monotonic is not None and time.monotonic() >= deadline_monotonic:
                    safe_msg = sanitize_workflow_error(
                        f"Workflow duration limit exceeded during stage '{resolved_stage}'.",
                        self.settings,
                    )
                    raise WorkflowTimeoutError(
                        safe_msg,
                        diagnostics=_failure_diagnostics(
                            status="timed_out",
                            safe_error=safe_msg,
                            timeout_seconds=call_timeout,
                            timeout_kind="workflow_deadline",
                            observed_model=actual_model,
                        ),
                    ) from exc
                safe_msg = (
                    f"Agent stage '{resolved_stage}' timed out while waiting for LLM response."
                )
                raise AgentExecutionError(
                    safe_msg,
                    status_code=504,
                    stage_name=resolved_stage,
                    repair_attempts_used=repair_attempts_used,
                    diagnostics=_failure_diagnostics(
                        status="timed_out",
                        safe_error=safe_msg,
                        timeout_seconds=call_timeout,
                        timeout_kind="agent_call_timeout",
                        observed_model=actual_model,
                    ),
                ) from exc
            except LLMProviderError as exc:
                if exc.attempts:
                    all_attempt_diagnostics.extend(exc.attempts)
                elif call_attempt_log:
                    all_attempt_diagnostics.extend(call_attempt_log)
                if exc.returned_model:
                    actual_model = exc.returned_model
                    if actual_model and actual_model not in seen_models:
                        seen_models.add(actual_model)
                        models_observed.append(actual_model)
                if exc.finish_reason:
                    last_finish_reason = exc.finish_reason
                safe_msg = sanitize_workflow_error(str(exc), self.settings)
                raise AgentExecutionError(
                    f"LLM failure in stage '{resolved_stage}': {safe_msg}",
                    status_code=exc.status_code,
                    stage_name=resolved_stage,
                    repair_attempts_used=repair_attempts_used,
                    diagnostics=_failure_diagnostics(
                        status="failed",
                        safe_error=safe_msg,
                        timeout_seconds=call_timeout,
                        timeout_kind=("provider_timeout" if exc.status_code == 504 else None),
                        usage_dict=exc.usage,
                        observed_model=actual_model,
                    ),
                ) from exc

            if call_attempt_log:
                all_attempt_diagnostics.extend(call_attempt_log)

            total_calls += 1
            actual_model = response.model or requested_model
            last_finish_reason = response.finish_reason
            is_mock = response.is_mock
            if actual_model and actual_model not in seen_models:
                seen_models.add(actual_model)
                models_observed.append(actual_model)

            if response.usage is not None:
                usage_calls += 1
                prompt_tokens += response.usage.prompt_tokens
                completion_tokens += response.usage.completion_tokens
                total_tokens += response.usage.total_tokens

            try:
                parsed_output = self._parse_and_validate(response.text)
                try:
                    parsed_output = self.validate_output(parsed_output, agent_input)
                except ValueError as invariant_exc:
                    raise _StructuredParseError(
                        f"Output invariant failed: {invariant_exc}"
                    ) from invariant_exc
                duration_ms = round((time.monotonic() - started) * 1000.0, 3)
                aggregated_usage = (
                    LLMUsage(
                        prompt_tokens=prompt_tokens,
                        completion_tokens=completion_tokens,
                        total_tokens=total_tokens,
                    )
                    if usage_calls > 0
                    else None
                )
                trace = AgentStageTrace(
                    stage_name=resolved_stage,
                    provider=response.provider,
                    requested_model=requested_model,
                    actual_model=actual_model,
                    models_observed=models_observed,
                    is_mock=is_mock,
                    usage=aggregated_usage,
                    usage_calls=usage_calls,
                    total_calls=total_calls,
                    repair_attempts_used=repair_attempts_used,
                    duration_ms=duration_ms,
                    status="completed",
                )
                return AgentExecutionResult(output=parsed_output, trace=trace)
            except _StructuredParseError as parse_exc:
                truncation_suffix = (
                    " Output truncated by token limit (finish_reason=length)."
                    if response.finish_reason == "length"
                    else ""
                )
                safe_parse_err = sanitize_workflow_error(
                    f"{parse_exc}{truncation_suffix}", self.settings
                )
                logger.warning(
                    "Structured output validation failed in stage=%s attempt=%s/%s: %s",
                    resolved_stage,
                    attempt + 1,
                    total_budgeted_attempts,
                    safe_parse_err,
                )
                if attempt < self.max_repair_attempts:
                    repair_attempts_used += 1
                    current_prompt = self._build_repair_prompt(response.text, safe_parse_err)
                    continue

                raise AgentExecutionError(
                    f"Stage '{resolved_stage}' failed structured JSON validation after "
                    f"{repair_attempts_used} repair attempt(s): {safe_parse_err}",
                    status_code=502,
                    stage_name=resolved_stage,
                    repair_attempts_used=repair_attempts_used,
                    diagnostics=_failure_diagnostics(
                        status="failed",
                        safe_error=safe_parse_err,
                        timeout_seconds=call_timeout,
                        timeout_kind=None,
                        usage_dict=_usage_dict(),
                        observed_model=actual_model,
                    ),
                ) from parse_exc

        # Unreachable defensive fallback
        raise AgentExecutionError(
            f"Stage '{resolved_stage}' exhausted execution attempts unexpectedly.",
            status_code=500,
            stage_name=resolved_stage,
            repair_attempts_used=repair_attempts_used,
        )
