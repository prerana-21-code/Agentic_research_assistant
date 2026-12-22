"""Asynchronous NVIDIA NIM LLM provider implementing BaseLLMProvider via HTTPX.

Targets the OpenAI-compatible NVIDIA NIM Chat Completions endpoint. The request
shape follows the benchmark-validated configuration: reasoning/thinking is
disabled through ``chat_template_kwargs`` so the whole ``max_tokens`` budget is
available for the visible answer.

This provider never sends a ``reasoning`` or ``reasoning_effort`` parameter, and
it never switches models or providers on failure.
"""

import asyncio
from collections.abc import Awaitable, Callable
import random
import re
import time
from typing import Any
from urllib.parse import quote, quote_plus

import httpx

from app.collectors.base import parse_retry_after
from app.core.config import Settings
from app.core.exceptions import LLMConfigurationError, LLMProviderError
from app.core.logging import get_logger
from app.llm.base import BaseLLMProvider
from app.schemas.llm import LLMRequest, LLMResponse, LLMUsage, MetadataScalar

logger = get_logger(__name__)

DEFAULT_NVIDIA_BASE_URL = "https://integrate.api.nvidia.com/v1"
DEFAULT_NVIDIA_MODEL = "nvidia/nemotron-3.5-super-vl-120b-a12b"
CHAT_COMPLETIONS_PATH = "/chat/completions"

_RETRYABLE_STATUS_CODES = {429, 500, 502, 503, 504}
_BEARER_TOKEN_RE = re.compile(r"(Bearer\s+)[A-Za-z0-9._\-]+", re.IGNORECASE)


def _safe_non_negative_int(value: Any) -> int | None:
    """Parse a non-negative, non-boolean integer from JSON usage metadata."""
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        return None
    return value


def _extract_usage(raw_usage: Any) -> LLMUsage | None:
    """Extract prompt/completion/total and reasoning token counts from NVIDIA usage JSON."""
    if not isinstance(raw_usage, dict):
        return None
    prompt_tokens = _safe_non_negative_int(raw_usage.get("prompt_tokens"))
    completion_tokens = _safe_non_negative_int(raw_usage.get("completion_tokens"))
    total_tokens = _safe_non_negative_int(raw_usage.get("total_tokens"))
    details = raw_usage.get("completion_tokens_details")
    reasoning_tokens = (
        _safe_non_negative_int(details.get("reasoning_tokens"))
        if isinstance(details, dict)
        else None
    )
    if (
        prompt_tokens is None
        and completion_tokens is None
        and total_tokens is None
        and reasoning_tokens is None
    ):
        return None
    p_tok = prompt_tokens or 0
    c_tok = completion_tokens or 0
    t_tok = total_tokens if total_tokens is not None else (p_tok + c_tok)
    return LLMUsage(
        prompt_tokens=p_tok,
        completion_tokens=c_tok,
        total_tokens=t_tok,
        reasoning_tokens=reasoning_tokens,
    )


def _accumulate_usage(acc: dict[str, int | None], usage: LLMUsage | None) -> None:
    """Accumulate token counts across retry attempts (reasoning tokens kept separate)."""
    if usage is None:
        return
    acc["prompt_tokens"] = (acc["prompt_tokens"] or 0) + usage.prompt_tokens
    acc["completion_tokens"] = (acc["completion_tokens"] or 0) + usage.completion_tokens
    acc["total_tokens"] = (acc["total_tokens"] or 0) + usage.total_tokens
    if usage.reasoning_tokens is not None:
        acc["reasoning_tokens"] = (acc["reasoning_tokens"] or 0) + usage.reasoning_tokens


def _extract_telemetry(response: httpx.Response, requested_model: str) -> dict[str, Any]:
    """Extract non-secret model, finish_reason, usage and output size from a JSON body."""
    info: dict[str, Any] = {
        "http_status": response.status_code,
        "returned_model": requested_model,
        "finish_reason": None,
        "usage": None,
        "output_chars": None,
        "error_message": None,
    }
    try:
        data = response.json()
    except Exception:
        return info
    if not isinstance(data, dict):
        return info
    if isinstance(data.get("model"), str) and data["model"].strip():
        info["returned_model"] = data["model"].strip()
    info["usage"] = _extract_usage(data.get("usage"))

    top_error = data.get("error")
    if isinstance(top_error, dict) and top_error.get("message"):
        info["error_message"] = str(top_error["message"])
    elif isinstance(top_error, str) and top_error.strip():
        info["error_message"] = top_error.strip()

    choices = data.get("choices")
    if isinstance(choices, list) and choices and isinstance(choices[0], dict):
        fr = choices[0].get("finish_reason")
        if isinstance(fr, str) and fr.strip():
            info["finish_reason"] = fr.strip()
        message = choices[0].get("message")
        if isinstance(message, dict):
            content = message.get("content")
            if isinstance(content, str):
                info["output_chars"] = len(content)
            elif content is None:
                info["output_chars"] = 0
    return info


def _format_empty_content_error(
    *,
    content_is_none: bool,
    finish_reason: str | None,
    completion_tokens: int | None,
    reasoning_tokens: int | None,
    attempts_made: int,
) -> str:
    """Build a clear, sanitized description of an NVIDIA empty generation."""
    reasons = ["content is null" if content_is_none else "whitespace-only content"]
    if finish_reason:
        reasons.append(f"finish_reason={finish_reason}")
    if reasoning_tokens is not None and completion_tokens is not None:
        reasons.append(f"reasoning_tokens={reasoning_tokens}/{completion_tokens}")
    elif completion_tokens is not None:
        reasons.append(f"completion_tokens={completion_tokens}")
    detail = "; ".join(reasons)
    if attempts_made > 1:
        return f"NVIDIA returned empty generated text ({detail} after {attempts_made} attempt(s))."
    return f"NVIDIA returned empty generated text ({detail})."


class _EmptyContentError(Exception):
    """Internal retry signal for a 200 response without visible generated text."""

    def __init__(
        self,
        *,
        returned_model: str,
        content_is_none: bool,
        finish_reason: str | None,
        completion_tokens: int | None,
        reasoning_tokens: int | None,
    ) -> None:
        super().__init__("NVIDIA returned empty generated text.")
        self.returned_model = returned_model
        self.content_is_none = content_is_none
        self.finish_reason = finish_reason
        self.completion_tokens = completion_tokens
        self.reasoning_tokens = reasoning_tokens


class NvidiaProvider(BaseLLMProvider):
    """Asynchronous NVIDIA NIM Chat Completions adapter with bounded retries and strict key safety."""

    def __init__(
        self,
        settings: Settings | None = None,
        *,
        default_model: str | None = None,
        transport: httpx.AsyncBaseTransport | None = None,
        sleep_fn: Callable[[float], Awaitable[None]] = asyncio.sleep,
    ) -> None:
        super().__init__(settings=settings)
        api_key = self.settings.nvidia_api_key
        if api_key is None or not api_key.get_secret_value().strip():
            raise LLMConfigurationError(
                "NVIDIA_API_KEY must be configured before instantiating NvidiaProvider."
            )

        self._api_key = api_key
        self._default_model = default_model
        self._transport = transport
        self._sleep_fn = sleep_fn

    @property
    def provider_name(self) -> str:
        return "nvidia"

    @property
    def default_model(self) -> str:
        if self._default_model and self._default_model.strip():
            return self._default_model.strip()
        configured = (self.settings.nvidia_model or "").strip()
        return configured or DEFAULT_NVIDIA_MODEL

    def resolve_temperature(self, request: LLMRequest) -> float:
        """Use the request override, else the NVIDIA-specific temperature default."""
        if request.temperature is not None:
            return request.temperature
        return self.settings.nvidia_temperature

    def _sanitize_error_text(self, text: str) -> str:
        """Remove the NVIDIA API key and any Bearer token from error text."""
        cleaned = _BEARER_TOKEN_RE.sub(r"\1[REDACTED]", str(text))
        secret = self._api_key.get_secret_value().strip()
        if secret:
            for variant in {secret, quote(secret, safe=""), quote_plus(secret)}:
                if variant:
                    cleaned = cleaned.replace(variant, "[REDACTED]")
        return cleaned.strip()

    def _endpoint_url(self) -> str:
        """Build the chat completions URL from the configured base URL."""
        base = (self.settings.nvidia_base_url or DEFAULT_NVIDIA_BASE_URL).strip().rstrip("/")
        if base.endswith(CHAT_COMPLETIONS_PATH):
            return base
        return f"{base}{CHAT_COMPLETIONS_PATH}"

    def _build_headers(self) -> dict[str, str]:
        """Build minimal NVIDIA headers; no OpenRouter metadata headers are sent."""
        return {
            "Authorization": f"Bearer {self._api_key.get_secret_value().strip()}",
            "Content-Type": "application/json",
            "Accept": "application/json",
        }

    def _build_payload(
        self, request: LLMRequest
    ) -> tuple[dict[str, Any], str, float, int, int]:
        """Convert a validated LLMRequest into the benchmark-validated NVIDIA JSON body."""
        resolved_model = self.resolve_model(request)
        resolved_temp = self.resolve_temperature(request)
        resolved_max_tokens = self.resolve_max_tokens(request)
        messages = request.to_messages()

        payload: dict[str, Any] = {
            "model": resolved_model,
            "messages": [{"role": m.role, "content": m.content} for m in messages],
            "stream": False,
            "temperature": resolved_temp,
            "top_p": self.settings.nvidia_top_p,
            "max_tokens": resolved_max_tokens,
            "chat_template_kwargs": {
                "enable_thinking": bool(self.settings.nvidia_enable_thinking)
            },
        }
        return payload, resolved_model, resolved_temp, resolved_max_tokens, len(messages)

    def _parse_response(
        self,
        *,
        response: httpx.Response,
        request: LLMRequest,
        requested_model: str,
        resolved_temp: float,
        resolved_max_tokens: int,
        message_count: int,
        attempts_made: int,
    ) -> LLMResponse:
        """Validate the NVIDIA JSON payload and map it into a standardized LLMResponse."""
        try:
            data = response.json()
        except Exception as exc:
            logger.warning("NVIDIA returned a non-JSON response (%s)", type(exc).__name__)
            raise LLMProviderError(
                "NVIDIA returned an invalid JSON payload.",
                status_code=502,
                provider="nvidia",
            ) from exc

        if not isinstance(data, dict):
            raise LLMProviderError(
                "NVIDIA response JSON must be an object.",
                status_code=502,
                provider="nvidia",
            )

        top_error = data.get("error")
        if isinstance(top_error, dict) and top_error.get("message"):
            safe_error = self._sanitize_error_text(str(top_error["message"]))[:240]
            raise LLMProviderError(
                f"NVIDIA returned an upstream error: {safe_error}",
                status_code=502,
                provider="nvidia",
            )

        choices = data.get("choices")
        if not isinstance(choices, list) or not choices or not isinstance(choices[0], dict):
            raise LLMProviderError(
                "NVIDIA response missing non-empty 'choices[0]' object.",
                status_code=502,
                provider="nvidia",
            )

        first_choice = choices[0]
        message = first_choice.get("message")
        if not isinstance(message, dict) or "content" not in message:
            raise LLMProviderError(
                "NVIDIA response missing 'choices[0].message.content'.",
                status_code=502,
                provider="nvidia",
            )

        raw_refusal = message.get("refusal")
        if isinstance(raw_refusal, str) and raw_refusal.strip():
            safe_refusal = self._sanitize_error_text(raw_refusal.strip())[:240]
            raise LLMProviderError(
                f"NVIDIA refused to generate content: {safe_refusal}",
                status_code=502,
                provider="nvidia",
            )

        raw_content = message.get("content")
        if raw_content is not None and not isinstance(raw_content, str):
            raise LLMProviderError(
                "NVIDIA returned non-string generated content.",
                status_code=502,
                provider="nvidia",
            )

        raw_finish_reason = first_choice.get("finish_reason")
        parsed_finish_reason = (
            str(raw_finish_reason).strip()
            if isinstance(raw_finish_reason, str) and raw_finish_reason.strip()
            else None
        )
        returned_model = str(data.get("model") or requested_model).strip() or requested_model

        if raw_content is None or not raw_content.strip():
            usage_for_error = _extract_usage(data.get("usage"))
            raise _EmptyContentError(
                returned_model=returned_model,
                content_is_none=(raw_content is None),
                finish_reason=parsed_finish_reason,
                completion_tokens=(
                    usage_for_error.completion_tokens if usage_for_error is not None else None
                ),
                reasoning_tokens=(
                    usage_for_error.reasoning_tokens if usage_for_error is not None else None
                ),
            )

        finish_reason = parsed_finish_reason or "stop"
        usage = _extract_usage(data.get("usage"))

        response_meta: dict[str, MetadataScalar] = dict(request.metadata)
        response_meta.update(
            {
                "temperature": resolved_temp,
                "max_tokens": resolved_max_tokens,
                "message_count": message_count,
                "requested_model": requested_model,
                "mock_mode": False,
                "chat_template_enable_thinking": bool(self.settings.nvidia_enable_thinking),
                "http_attempts": attempts_made,
            }
        )
        if isinstance(data.get("id"), str) and data["id"].strip():
            response_meta["response_id"] = data["id"].strip()

        return LLMResponse(
            text=raw_content,
            provider=self.provider_name,
            model=returned_model,
            is_mock=False,
            finish_reason=finish_reason,
            usage=usage,
            request_metadata=response_meta,
        )

    async def generate(
        self,
        request: LLMRequest,
        *,
        deadline_monotonic: float | None = None,
        attempt_history: list[dict[str, Any]] | None = None,
    ) -> LLMResponse:
        """Call NVIDIA NIM Chat Completions with bounded retries and return an LLMResponse."""
        validated = self._validate_request(request)
        payload, resolved_model, resolved_temp, resolved_max_tokens, msg_count = (
            self._build_payload(validated)
        )
        headers = self._build_headers()
        endpoint = self._endpoint_url()
        per_attempt_limit = self.settings.nvidia_timeout_seconds
        max_retries = self.settings.llm_max_retries
        phase_label = (
            str(validated.metadata.get("stage") or "provider")
            if validated.metadata
            else "provider"
        )

        recorded_attempts = attempt_history if attempt_history is not None else []
        usage_acc: dict[str, int | None] = {
            "prompt_tokens": None,
            "completion_tokens": None,
            "total_tokens": None,
            "reasoning_tokens": None,
        }
        last_returned_model: str | None = None
        last_finish_reason: str | None = None
        last_http_status: int | None = None

        def _non_empty_usage() -> dict[str, int | None] | None:
            return usage_acc if usage_acc.get("total_tokens") is not None else None

        def _deadline_timeout() -> float:
            if deadline_monotonic is None:
                return per_attempt_limit
            remaining = deadline_monotonic - time.monotonic()
            if remaining <= 0:
                raise LLMProviderError(
                    "NVIDIA request exceeded the overall execution deadline.",
                    status_code=504,
                    provider="nvidia",
                    returned_model=last_returned_model,
                    finish_reason=last_finish_reason,
                    upstream_status=last_http_status,
                    attempts=recorded_attempts,
                    usage=_non_empty_usage(),
                )
            return min(per_attempt_limit, max(0.05, remaining))

        def _backoff(attempt_index: int) -> float:
            return min(0.5 * (2**attempt_index) + random.uniform(0.0, 0.2), 10.0)

        async def _sleep_or_deadline(delay: float) -> bool:
            """Sleep unless the wait would cross the deadline. True when slept."""
            if deadline_monotonic is not None and (time.monotonic() + delay >= deadline_monotonic):
                return False
            await self._sleep_fn(delay)
            return True

        def _deadline_exhausted_message(context: str) -> str:
            return f"NVIDIA {context} because the overall execution deadline was reached."

        client_kwargs: dict[str, Any] = {"timeout": httpx.Timeout(per_attempt_limit)}
        if self._transport is not None:
            client_kwargs["transport"] = self._transport

        try:
            async with httpx.AsyncClient(**client_kwargs) as client:
                attempt = 0
                while True:
                    attempt_num = attempt + 1
                    effective_timeout = _deadline_timeout()
                    try:
                        response = await client.post(
                            endpoint,
                            headers=headers,
                            json=payload,
                            timeout=httpx.Timeout(effective_timeout),
                        )
                    except httpx.TimeoutException as exc:
                        detail = (
                            f"NVIDIA HTTP attempt timed out after "
                            f"{effective_timeout:.1f}s ({type(exc).__name__})."
                        )
                        recorded_attempts.append(
                            {
                                "attempt": attempt_num,
                                "phase": phase_label,
                                "http_status": None,
                                "returned_model": None,
                                "finish_reason": None,
                                "prompt_tokens": None,
                                "completion_tokens": None,
                                "reasoning_tokens": None,
                                "output_chars": None,
                                "error_detail": detail,
                            }
                        )
                        if attempt >= max_retries:
                            logger.warning(
                                "NVIDIA request timed out after %d attempt(s) for model '%s'",
                                attempt_num,
                                resolved_model,
                            )
                            raise LLMProviderError(
                                f"NVIDIA request timed out after {attempt_num} attempt(s).",
                                status_code=504,
                                provider="nvidia",
                                returned_model=last_returned_model,
                                finish_reason=last_finish_reason,
                                upstream_status=last_http_status,
                                attempts=recorded_attempts,
                                usage=_non_empty_usage(),
                            ) from exc
                        delay = _backoff(attempt)
                        if not await _sleep_or_deadline(delay):
                            raise LLMProviderError(
                                _deadline_exhausted_message("stopped retrying after a timeout"),
                                status_code=504,
                                provider="nvidia",
                                returned_model=last_returned_model,
                                finish_reason=last_finish_reason,
                                upstream_status=last_http_status,
                                attempts=recorded_attempts,
                                usage=_non_empty_usage(),
                            ) from exc
                        attempt += 1
                        continue
                    except httpx.TransportError as exc:
                        safe_type = type(exc).__name__
                        detail = f"NVIDIA network transport error ({safe_type})."
                        recorded_attempts.append(
                            {
                                "attempt": attempt_num,
                                "phase": phase_label,
                                "http_status": None,
                                "returned_model": None,
                                "finish_reason": None,
                                "prompt_tokens": None,
                                "completion_tokens": None,
                                "reasoning_tokens": None,
                                "output_chars": None,
                                "error_detail": detail,
                            }
                        )
                        if attempt >= max_retries:
                            logger.warning(
                                "NVIDIA network transport failed after %d attempt(s): %s",
                                attempt_num,
                                safe_type,
                            )
                            raise LLMProviderError(
                                f"NVIDIA network failure after {attempt_num} attempt(s): {safe_type}.",
                                status_code=502,
                                provider="nvidia",
                                returned_model=last_returned_model,
                                finish_reason=last_finish_reason,
                                upstream_status=last_http_status,
                                attempts=recorded_attempts,
                                usage=_non_empty_usage(),
                            ) from exc
                        delay = _backoff(attempt)
                        if not await _sleep_or_deadline(delay):
                            raise LLMProviderError(
                                _deadline_exhausted_message(
                                    "stopped retrying after a network error"
                                ),
                                status_code=504,
                                provider="nvidia",
                                returned_model=last_returned_model,
                                finish_reason=last_finish_reason,
                                upstream_status=last_http_status,
                                attempts=recorded_attempts,
                                usage=_non_empty_usage(),
                            ) from exc
                        attempt += 1
                        continue

                    status = response.status_code
                    telemetry = _extract_telemetry(response, resolved_model)
                    tel_usage: LLMUsage | None = telemetry["usage"]
                    _accumulate_usage(usage_acc, tel_usage)
                    if telemetry["returned_model"]:
                        last_returned_model = str(telemetry["returned_model"])
                    if telemetry["finish_reason"]:
                        last_finish_reason = str(telemetry["finish_reason"])
                    last_http_status = status

                    safe_upstream = (
                        self._sanitize_error_text(str(telemetry["error_message"]))[:240]
                        if telemetry["error_message"]
                        else None
                    )
                    attempt_record: dict[str, Any] = {
                        "attempt": attempt_num,
                        "phase": phase_label,
                        "http_status": status,
                        "returned_model": telemetry["returned_model"],
                        "finish_reason": telemetry["finish_reason"],
                        "prompt_tokens": tel_usage.prompt_tokens if tel_usage else None,
                        "completion_tokens": tel_usage.completion_tokens if tel_usage else None,
                        "reasoning_tokens": tel_usage.reasoning_tokens if tel_usage else None,
                        "output_chars": telemetry["output_chars"],
                        "error_detail": safe_upstream,
                    }
                    recorded_attempts.append(attempt_record)

                    if status in _RETRYABLE_STATUS_CODES and attempt < max_retries:
                        retry_after = parse_retry_after(
                            response.headers.get("Retry-After"),
                            max_delay=10.0,
                        )
                        delay = retry_after if retry_after is not None else _backoff(attempt)
                        note = f"HTTP {status}"
                        if safe_upstream:
                            note += f": {safe_upstream}"
                        attempt_record["error_detail"] = note[:400]
                        logger.warning(
                            "NVIDIA returned HTTP %d for model '%s', retrying in %.2fs "
                            "(attempt %d/%d)",
                            status,
                            resolved_model,
                            delay,
                            attempt_num,
                            max_retries,
                        )
                        if not await _sleep_or_deadline(delay):
                            raise LLMProviderError(
                                _deadline_exhausted_message(
                                    f"stopped retrying after HTTP {status}"
                                ),
                                status_code=504,
                                provider="nvidia",
                                returned_model=last_returned_model,
                                finish_reason=last_finish_reason,
                                upstream_status=status,
                                attempts=recorded_attempts,
                                usage=_non_empty_usage(),
                            )
                        attempt += 1
                        continue

                    if status in (401, 403):
                        attempt_record["error_detail"] = f"Authentication failed (HTTP {status})."
                        logger.warning("NVIDIA rejected credentials (HTTP %d)", status)
                        raise LLMProviderError(
                            f"NVIDIA authentication failed (HTTP {status}). "
                            "Verify NVIDIA_API_KEY.",
                            status_code=status,
                            provider="nvidia",
                            returned_model=last_returned_model,
                            finish_reason=last_finish_reason,
                            upstream_status=status,
                            attempts=recorded_attempts,
                            usage=_non_empty_usage(),
                        )

                    if status == 404:
                        attempt_record["error_detail"] = "Model or endpoint not found (HTTP 404)."
                        logger.warning(
                            "NVIDIA model or endpoint '%s' not found (HTTP 404)", resolved_model
                        )
                        raise LLMProviderError(
                            f"NVIDIA model '{resolved_model}' or endpoint not found (HTTP 404).",
                            status_code=503,
                            provider="nvidia",
                            returned_model=last_returned_model,
                            finish_reason=last_finish_reason,
                            upstream_status=status,
                            attempts=recorded_attempts,
                            usage=_non_empty_usage(),
                        )

                    if status == 429:
                        attempt_record["error_detail"] = "Rate limit exceeded (HTTP 429)."
                        logger.warning("NVIDIA rate limit exhausted (HTTP 429)")
                        raise LLMProviderError(
                            "NVIDIA rate limit exceeded (HTTP 429). Retry later.",
                            status_code=429,
                            provider="nvidia",
                            returned_model=last_returned_model,
                            finish_reason=last_finish_reason,
                            upstream_status=status,
                            attempts=recorded_attempts,
                            usage=_non_empty_usage(),
                        )

                    if 500 <= status < 600:
                        attempt_record["error_detail"] = f"Upstream server error (HTTP {status})."
                        logger.warning("NVIDIA server error (HTTP %d)", status)
                        raise LLMProviderError(
                            f"NVIDIA upstream server error (HTTP {status}).",
                            status_code=502,
                            provider="nvidia",
                            returned_model=last_returned_model,
                            finish_reason=last_finish_reason,
                            upstream_status=status,
                            attempts=recorded_attempts,
                            usage=_non_empty_usage(),
                        )

                    if status >= 400:
                        attempt_record["error_detail"] = f"Request rejected (HTTP {status})."
                        logger.warning("NVIDIA rejected request (HTTP %d)", status)
                        raise LLMProviderError(
                            f"NVIDIA request rejected (HTTP {status}).",
                            status_code=502,
                            provider="nvidia",
                            returned_model=last_returned_model,
                            finish_reason=last_finish_reason,
                            upstream_status=status,
                            attempts=recorded_attempts,
                            usage=_non_empty_usage(),
                        )

                    try:
                        return self._parse_response(
                            response=response,
                            request=validated,
                            requested_model=resolved_model,
                            resolved_temp=resolved_temp,
                            resolved_max_tokens=resolved_max_tokens,
                            message_count=msg_count,
                            attempts_made=len(recorded_attempts),
                        )
                    except _EmptyContentError as empty_exc:
                        if empty_exc.returned_model:
                            last_returned_model = empty_exc.returned_model
                        last_finish_reason = empty_exc.finish_reason or last_finish_reason
                        empty_summary = _format_empty_content_error(
                            content_is_none=empty_exc.content_is_none,
                            finish_reason=empty_exc.finish_reason,
                            completion_tokens=empty_exc.completion_tokens,
                            reasoning_tokens=empty_exc.reasoning_tokens,
                            attempts_made=attempt_num,
                        )
                        attempt_record["error_detail"] = empty_summary[:400]

                        if attempt >= max_retries:
                            logger.warning(
                                "NVIDIA returned empty text after %d attempt(s) "
                                "(requested_model='%s', returned_model='%s', finish_reason=%s, "
                                "completion_tokens=%s, reasoning_tokens=%s)",
                                attempt_num,
                                resolved_model,
                                empty_exc.returned_model,
                                empty_exc.finish_reason,
                                empty_exc.completion_tokens,
                                empty_exc.reasoning_tokens,
                            )
                            raise LLMProviderError(
                                _format_empty_content_error(
                                    content_is_none=empty_exc.content_is_none,
                                    finish_reason=empty_exc.finish_reason,
                                    completion_tokens=empty_exc.completion_tokens,
                                    reasoning_tokens=empty_exc.reasoning_tokens,
                                    attempts_made=attempt_num,
                                ),
                                status_code=502,
                                provider="nvidia",
                                returned_model=last_returned_model,
                                finish_reason=last_finish_reason,
                                upstream_status=200,
                                attempts=recorded_attempts,
                                usage=_non_empty_usage(),
                            ) from empty_exc

                        delay = _backoff(attempt)
                        logger.warning(
                            "NVIDIA returned empty content for model '%s' "
                            "(finish_reason=%s, completion_tokens=%s, reasoning_tokens=%s), "
                            "retrying in %.2fs (attempt %d/%d)",
                            resolved_model,
                            empty_exc.finish_reason,
                            empty_exc.completion_tokens,
                            empty_exc.reasoning_tokens,
                            delay,
                            attempt_num,
                            max_retries,
                        )
                        if not await _sleep_or_deadline(delay):
                            raise LLMProviderError(
                                _deadline_exhausted_message(
                                    "stopped retrying after an empty response"
                                ),
                                status_code=504,
                                provider="nvidia",
                                returned_model=last_returned_model,
                                finish_reason=last_finish_reason,
                                upstream_status=200,
                                attempts=recorded_attempts,
                                usage=_non_empty_usage(),
                            ) from empty_exc
                        attempt += 1
                        continue
                    except LLMProviderError as parse_err:
                        if recorded_attempts and not recorded_attempts[-1].get("error_detail"):
                            recorded_attempts[-1]["error_detail"] = self._sanitize_error_text(
                                parse_err.message
                            )[:400]
                        raise LLMProviderError(
                            self._sanitize_error_text(parse_err.message),
                            status_code=parse_err.status_code,
                            provider="nvidia",
                            returned_model=last_returned_model,
                            finish_reason=last_finish_reason,
                            upstream_status=status,
                            attempts=recorded_attempts,
                            usage=_non_empty_usage(),
                        ) from parse_err
        except LLMProviderError:
            raise
        except Exception as exc:
            safe_msg = self._sanitize_error_text(str(exc))
            raise LLMProviderError(
                f"Unexpected NVIDIA provider error ({type(exc).__name__}): {safe_msg}",
                status_code=502,
                provider="nvidia",
                returned_model=last_returned_model,
                finish_reason=last_finish_reason,
                upstream_status=last_http_status,
                attempts=recorded_attempts,
                usage=_non_empty_usage(),
            ) from exc
