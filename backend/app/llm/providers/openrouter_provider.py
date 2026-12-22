"""Asynchronous OpenRouter LLM provider implementing BaseLLMProvider via HTTPX."""

import asyncio
from collections.abc import Awaitable, Callable
import random
import re
import time
from typing import Any

import httpx

from app.collectors.base import parse_retry_after
from app.core.config import Settings
from app.core.exceptions import LLMConfigurationError, LLMProviderError
from app.core.logging import get_logger
from app.llm.base import BaseLLMProvider
from app.schemas.llm import LLMRequest, LLMResponse, LLMUsage, MetadataScalar

logger = get_logger(__name__)

OPENROUTER_CHAT_COMPLETIONS_URL = "https://openrouter.ai/api/v1/chat/completions"
DEFAULT_OPENROUTER_MODEL = "openrouter/free"

_RETRYABLE_STATUS_CODES = {429, 500, 502, 503, 504}
_BEARER_TOKEN_RE = re.compile(r"(Bearer\s+)[A-Za-z0-9._\-]+", re.IGNORECASE)


def _safe_non_negative_int(value: Any) -> int | None:
    """Parse a non-negative non-boolean integer from JSON usage metadata."""
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        return None
    return value


def _extract_usage(raw_usage: Any) -> LLMUsage | None:
    """Safely extract token usage statistics (including reasoning tokens) from OpenRouter JSON."""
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


def _detect_model_unavailable(response: httpx.Response) -> bool:
    """Inspect structured JSON error fields safely without logging raw payloads."""
    if response.status_code == 404:
        return True
    try:
        payload = response.json()
    except Exception:
        return False
    if not isinstance(payload, dict):
        return False
    error_obj = payload.get("error")
    if not isinstance(error_obj, dict):
        return False

    code_text = str(error_obj.get("code") or "").lower()
    msg_text = str(error_obj.get("message") or "").lower()
    if "model_not_found" in code_text or "no_endpoints" in code_text:
        return True
    if "no endpoints found" in msg_text or "not a valid model" in msg_text:
        return True
    if "model" in msg_text and ("unavailable" in msg_text or "not found" in msg_text):
        return True
    return False


def _detect_unsupported_reasoning_param(response: httpx.Response) -> bool:
    """Return True when OpenRouter rejects the request due to an unsupported reasoning param."""
    if response.status_code not in (400, 422):
        return False
    try:
        payload = response.json()
    except Exception:
        return False
    if not isinstance(payload, dict):
        return False
    error_obj = payload.get("error")
    if not isinstance(error_obj, dict):
        return False

    code_text = str(error_obj.get("code") or "").lower()
    msg_text = str(error_obj.get("message") or "").lower()
    meta_text = str(error_obj.get("metadata") or "").lower()
    combined = f"{code_text} {msg_text} {meta_text}"
    if "reasoning" not in combined:
        return False

    rejection_signals = (
        "unsupported",
        "not supported",
        "unknown",
        "unrecognized",
        "invalid parameter",
        "extra inputs",
        "unexpected",
        "disallowed",
        "does not support",
        "reasoning.effort",
    )
    return any(signal in combined for signal in rejection_signals)


def _extract_reasoning_tokens(raw_usage: Any) -> tuple[int | None, int | None]:
    """Extract (completion_tokens, reasoning_tokens) safely from OpenRouter usage JSON."""
    if not isinstance(raw_usage, dict):
        return None, None
    comp = _safe_non_negative_int(raw_usage.get("completion_tokens"))
    details = raw_usage.get("completion_tokens_details")
    reasoning = (
        _safe_non_negative_int(details.get("reasoning_tokens"))
        if isinstance(details, dict)
        else None
    )
    return comp, reasoning


def _format_empty_response_error(
    *,
    content_is_none: bool,
    finish_reason: str | None,
    has_tool_calls: bool,
    attempts_made: int,
    completion_tokens: int | None = None,
    reasoning_tokens: int | None = None,
) -> str:
    """Build a clear, sanitized error string describing an empty OpenRouter generation."""
    reasons: list[str] = ["content is null" if content_is_none else "whitespace-only content"]
    if finish_reason:
        reasons.append(f"finish_reason={finish_reason}")
    if reasoning_tokens is not None and completion_tokens is not None:
        reasons.append(f"reasoning_tokens={reasoning_tokens}/{completion_tokens}")
    elif completion_tokens is not None:
        reasons.append(f"completion_tokens={completion_tokens}")
    if has_tool_calls:
        reasons.append("tool_calls returned without text")
    detail = "; ".join(reasons)
    if attempts_made > 1:
        return f"OpenRouter returned empty generated text ({detail} after {attempts_made} attempt(s))."
    return f"OpenRouter returned empty generated text ({detail})."


def _accumulate_usage_dict(
    acc: dict[str, int | None],
    usage: LLMUsage | None,
) -> None:
    """Accumulate prompt, completion, total, and reasoning token counts across retries."""
    if usage is None:
        return
    acc["prompt_tokens"] = (acc["prompt_tokens"] or 0) + usage.prompt_tokens
    acc["completion_tokens"] = (acc["completion_tokens"] or 0) + usage.completion_tokens
    acc["total_tokens"] = (acc["total_tokens"] or 0) + usage.total_tokens
    if usage.reasoning_tokens is not None:
        acc["reasoning_tokens"] = (acc["reasoning_tokens"] or 0) + usage.reasoning_tokens


def _extract_response_telemetry(response: httpx.Response, requested_model: str) -> dict[str, Any]:
    """Safely extract non-secret model, finish_reason, and usage counters from JSON body."""
    info: dict[str, Any] = {
        "http_status": response.status_code,
        "returned_model": None,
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
    else:
        info["returned_model"] = requested_model
    info["usage"] = _extract_usage(data.get("usage"))
    top_error = data.get("error")
    if isinstance(top_error, dict) and top_error.get("message"):
        info["error_message"] = str(top_error.get("message"))
    choices = data.get("choices")
    if isinstance(choices, list) and choices and isinstance(choices[0], dict):
        fr = choices[0].get("finish_reason")
        if isinstance(fr, str) and fr.strip():
            info["finish_reason"] = fr.strip()
        msg = choices[0].get("message")
        if isinstance(msg, dict):
            content = msg.get("content")
            if isinstance(content, str):
                info["output_chars"] = len(content)
            elif content is None:
                info["output_chars"] = 0
        ch_err = choices[0].get("error")
        if isinstance(ch_err, dict) and ch_err.get("message") and not info["error_message"]:
            info["error_message"] = str(ch_err.get("message"))
    return info


class _RetryableUnsupportedReasoningError(Exception):
    """Internal signal when OpenRouter rejects the optional reasoning parameter."""


class _RetryableEmptyResponseError(Exception):
    """Internal signal for transient HTTP 200 empty-content responses eligible for retry."""

    def __init__(
        self,
        *,
        returned_model: str,
        finish_reason: str | None,
        content_is_none: bool,
        has_tool_calls: bool,
        completion_tokens: int | None = None,
        reasoning_tokens: int | None = None,
    ) -> None:
        super().__init__("OpenRouter returned empty generated text.")
        self.returned_model = returned_model
        self.finish_reason = finish_reason
        self.content_is_none = content_is_none
        self.has_tool_calls = has_tool_calls
        self.completion_tokens = completion_tokens
        self.reasoning_tokens = reasoning_tokens


class OpenRouterProvider(BaseLLMProvider):
    """Asynchronous OpenRouter Chat Completions adapter with bounded retries and strict key safety."""

    def __init__(
        self,
        settings: Settings | None = None,
        *,
        default_model: str | None = None,
        transport: httpx.AsyncBaseTransport | None = None,
        sleep_fn: Callable[[float], Awaitable[None]] = asyncio.sleep,
    ) -> None:
        super().__init__(settings=settings)
        api_key = self.settings.openrouter_api_key
        if api_key is None or not api_key.get_secret_value().strip():
            raise LLMConfigurationError(
                "OPENROUTER_API_KEY must be configured before instantiating OpenRouterProvider."
            )

        self._api_key = api_key
        self._default_model = default_model
        self._transport = transport
        self._sleep_fn = sleep_fn

    @property
    def provider_name(self) -> str:
        return "openrouter"

    @property
    def default_model(self) -> str:
        if self._default_model and self._default_model.strip():
            return self._default_model.strip()
        configured = (self.settings.llm_model or "").strip()
        if configured and configured != "mock-research-llm":
            return configured
        return DEFAULT_OPENROUTER_MODEL

    def _sanitize_error_text(self, text: str) -> str:
        """Remove API keys or Bearer tokens if an exception string contains them."""
        cleaned = _BEARER_TOKEN_RE.sub(r"\1[REDACTED]", text)
        secret_val = self._api_key.get_secret_value().strip()
        if secret_val:
            cleaned = cleaned.replace(secret_val, "[REDACTED]")
        return cleaned

    def _build_headers(self) -> dict[str, str]:
        """Build OpenRouter request headers using SecretStr and optional configured metadata."""
        headers: dict[str, str] = {
            "Authorization": f"Bearer {self._api_key.get_secret_value().strip()}",
            "Content-Type": "application/json",
            "Accept": "application/json",
        }
        if self.settings.openrouter_site_url:
            headers["HTTP-Referer"] = self.settings.openrouter_site_url
        if self.settings.openrouter_app_title:
            headers["X-OpenRouter-Title"] = self.settings.openrouter_app_title
        return headers

    def _build_payload(self, request: LLMRequest) -> tuple[dict[str, Any], str, float, int, int]:
        """Convert validated LLMRequest into OpenRouter Chat Completions JSON body."""
        resolved_model = self.resolve_model(request)
        resolved_temp = self.resolve_temperature(request)
        resolved_max_tokens = self.resolve_max_tokens(request)
        messages = request.to_messages()

        payload: dict[str, Any] = {
            "model": resolved_model,
            "messages": [{"role": m.role, "content": m.content} for m in messages],
            "temperature": resolved_temp,
            "max_tokens": resolved_max_tokens,
        }
        if self.settings.openrouter_reasoning_effort is not None:
            payload["reasoning"] = {"effort": self.settings.openrouter_reasoning_effort}
        return payload, resolved_model, resolved_temp, resolved_max_tokens, len(messages)

    async def _post_single_attempt(
        self,
        client: httpx.AsyncClient,
        *,
        endpoint: str,
        payload: dict[str, Any],
        headers: dict[str, str],
        resolved_model: str,
        attempt: int,
        max_retries: int,
        per_attempt_timeout: float,
        attempt_history: list[dict[str, Any]],
        usage_acc: dict[str, int | None],
        phase_label: str | None = None,
    ) -> tuple[httpx.Response | None, float | None, str | None, dict[str, Any] | None]:
        """Execute one OpenRouter HTTP POST attempt, recording telemetry and retry signals."""
        attempt_num = attempt + 1
        try:
            response = await client.post(
                endpoint,
                headers=headers,
                json=payload,
                timeout=httpx.Timeout(per_attempt_timeout),
            )
        except httpx.TimeoutException as exc:
            err_detail = f"OpenRouter HTTP attempt timed out after {per_attempt_timeout:.1f}s ({type(exc).__name__})."
            attempt_history.append(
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
                    "error_detail": err_detail,
                }
            )
            if attempt >= max_retries:
                logger.warning(
                    "OpenRouter request timed out after %d attempt(s) for model '%s'",
                    attempt_num,
                    resolved_model,
                )
                raise LLMProviderError(
                    f"OpenRouter request timed out after {attempt_num} attempt(s).",
                    status_code=504,
                    provider="openrouter",
                    attempts=attempt_history,
                    usage=usage_acc if usage_acc.get("total_tokens") is not None else None,
                ) from exc
            delay = min(0.5 * (2**attempt) + random.uniform(0.0, 0.2), 10.0)
            logger.warning(
                "OpenRouter timeout (%s), retrying in %.2fs (attempt %d/%d)",
                type(exc).__name__,
                delay,
                attempt_num,
                max_retries,
            )
            return None, delay, err_detail, None
        except httpx.TransportError as exc:
            safe_type = type(exc).__name__
            err_detail = f"OpenRouter network transport error ({safe_type})."
            attempt_history.append(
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
                    "error_detail": err_detail,
                }
            )
            if attempt >= max_retries:
                logger.warning(
                    "OpenRouter network transport failed after %d attempt(s): %s",
                    attempt_num,
                    safe_type,
                )
                raise LLMProviderError(
                    f"OpenRouter network failure after {attempt_num} attempt(s): {safe_type}.",
                    status_code=502,
                    provider="openrouter",
                    attempts=attempt_history,
                    usage=usage_acc if usage_acc.get("total_tokens") is not None else None,
                ) from exc
            delay = min(0.5 * (2**attempt) + random.uniform(0.0, 0.2), 10.0)
            logger.warning(
                "OpenRouter transport error (%s), retrying in %.2fs (attempt %d/%d)",
                safe_type,
                delay,
                attempt_num,
                max_retries,
            )
            return None, delay, err_detail, None

        status = response.status_code
        telemetry = _extract_response_telemetry(response, resolved_model)
        tel_usage: LLMUsage | None = telemetry["usage"]
        _accumulate_usage_dict(usage_acc, tel_usage)
        sanitized_upstream_msg = (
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
            "error_detail": sanitized_upstream_msg,
        }
        attempt_history.append(attempt_record)

        if status in _RETRYABLE_STATUS_CODES and attempt < max_retries:
            retry_after = parse_retry_after(
                response.headers.get("Retry-After"),
                max_delay=10.0,
            )
            delay = (
                retry_after
                if retry_after is not None
                else min(0.5 * (2**attempt) + random.uniform(0.0, 0.2), 10.0)
            )
            err_note = f"HTTP {status}" + (f": {sanitized_upstream_msg}" if sanitized_upstream_msg else "")
            attempt_record["error_detail"] = err_note[:400]
            logger.warning(
                "OpenRouter returned HTTP %d for model '%s', retrying in %.2fs (attempt %d/%d)",
                status,
                resolved_model,
                delay,
                attempt_num,
                max_retries,
            )
            return None, delay, err_note, telemetry

        if status in (401, 403):
            attempt_record["error_detail"] = f"Authentication failed (HTTP {status})."
            logger.warning("OpenRouter rejected credentials (HTTP %d)", status)
            raise LLMProviderError(
                f"OpenRouter authentication failed (HTTP {status}). Verify OPENROUTER_API_KEY.",
                status_code=status,
                provider="openrouter",
                returned_model=telemetry["returned_model"],
                finish_reason=telemetry["finish_reason"],
                upstream_status=status,
                attempts=attempt_history,
                usage=usage_acc if usage_acc.get("total_tokens") is not None else None,
            )

        if status == 429:
            attempt_record["error_detail"] = "Rate limit exceeded (HTTP 429)."
            logger.warning("OpenRouter rate limit exhausted (HTTP 429)")
            raise LLMProviderError(
                "OpenRouter rate limit exceeded (HTTP 429). Retry later or switch model.",
                status_code=429,
                provider="openrouter",
                returned_model=telemetry["returned_model"],
                finish_reason=telemetry["finish_reason"],
                upstream_status=429,
                attempts=attempt_history,
                usage=usage_acc if usage_acc.get("total_tokens") is not None else None,
            )

        if status >= 400:
            if (
                status in (400, 422)
                and "reasoning" in payload
                and _detect_unsupported_reasoning_param(response)
            ):
                if attempt < max_retries:
                    attempt_record["error_detail"] = (
                        f"HTTP {status}: unsupported reasoning parameter; retrying without reasoning."
                    )
                    raise _RetryableUnsupportedReasoningError()
                attempt_record["error_detail"] = f"HTTP {status}: unsupported reasoning parameter."
                logger.warning(
                    "OpenRouter rejected reasoning parameter for model '%s' with no retries left (HTTP %d)",
                    resolved_model,
                    status,
                )
                raise LLMProviderError(
                    f"OpenRouter request rejected (HTTP {status}): unsupported reasoning parameter.",
                    status_code=502,
                    provider="openrouter",
                    returned_model=telemetry["returned_model"],
                    finish_reason=telemetry["finish_reason"],
                    upstream_status=status,
                    attempts=attempt_history,
                    usage=usage_acc if usage_acc.get("total_tokens") is not None else None,
                )
            if _detect_model_unavailable(response):
                attempt_record["error_detail"] = f"Model unavailable (HTTP {status})."
                logger.warning(
                    "OpenRouter reported model '%s' unavailable (HTTP %d)",
                    resolved_model,
                    status,
                )
                raise LLMProviderError(
                    f"OpenRouter model '{resolved_model}' is currently unavailable (HTTP {status}).",
                    status_code=503,
                    provider="openrouter",
                    returned_model=telemetry["returned_model"],
                    finish_reason=telemetry["finish_reason"],
                    upstream_status=status,
                    attempts=attempt_history,
                    usage=usage_acc if usage_acc.get("total_tokens") is not None else None,
                )
            if 500 <= status < 600:
                attempt_record["error_detail"] = f"Upstream server error (HTTP {status})."
                logger.warning("OpenRouter server error (HTTP %d)", status)
                raise LLMProviderError(
                    f"OpenRouter upstream server error (HTTP {status}).",
                    status_code=502,
                    provider="openrouter",
                    returned_model=telemetry["returned_model"],
                    finish_reason=telemetry["finish_reason"],
                    upstream_status=status,
                    attempts=attempt_history,
                    usage=usage_acc if usage_acc.get("total_tokens") is not None else None,
                )
            attempt_record["error_detail"] = f"Request rejected (HTTP {status})."
            logger.warning("OpenRouter rejected request (HTTP %d)", status)
            raise LLMProviderError(
                f"OpenRouter request rejected (HTTP {status}).",
                status_code=502,
                provider="openrouter",
                returned_model=telemetry["returned_model"],
                finish_reason=telemetry["finish_reason"],
                upstream_status=status,
                attempts=attempt_history,
                usage=usage_acc if usage_acc.get("total_tokens") is not None else None,
            )

        return response, None, None, telemetry

    def _parse_response(
        self,
        *,
        response: httpx.Response,
        request: LLMRequest,
        requested_model: str,
        resolved_temp: float,
        resolved_max_tokens: int,
        message_count: int,
    ) -> LLMResponse:
        """Validate OpenRouter JSON response payload and map it into LLMResponse."""
        try:
            data = response.json()
        except Exception as exc:
            logger.warning("OpenRouter returned non-JSON response (%s)", type(exc).__name__)
            raise LLMProviderError(
                "OpenRouter returned an invalid JSON payload.",
                status_code=502,
            ) from exc

        if not isinstance(data, dict):
            raise LLMProviderError(
                "OpenRouter response JSON must be an object.",
                status_code=502,
            )

        top_error = data.get("error")
        if isinstance(top_error, dict):
            err_msg = self._sanitize_error_text(str(top_error.get("message") or "Upstream error"))[:240]
            if _detect_model_unavailable(response):
                raise LLMProviderError(
                    f"OpenRouter model '{requested_model}' is currently unavailable: {err_msg}",
                    status_code=503,
                )
            raise LLMProviderError(
                f"OpenRouter returned an upstream error: {err_msg}",
                status_code=502,
            )

        choices = data.get("choices")
        if not isinstance(choices, list) or not choices or not isinstance(choices[0], dict):
            raise LLMProviderError(
                "OpenRouter response missing non-empty 'choices[0]' object.",
                status_code=502,
            )

        first_choice = choices[0]
        choice_error = first_choice.get("error")
        if isinstance(choice_error, dict):
            err_msg = self._sanitize_error_text(str(choice_error.get("message") or "Choice error"))[:240]
            raise LLMProviderError(
                f"OpenRouter choice returned an error: {err_msg}",
                status_code=502,
            )

        message = first_choice.get("message")
        if not isinstance(message, dict) or "content" not in message:
            raise LLMProviderError(
                "OpenRouter response missing 'choices[0].message.content'.",
                status_code=502,
            )

        raw_finish_reason = first_choice.get("finish_reason")
        parsed_finish_reason = (
            str(raw_finish_reason).strip()
            if isinstance(raw_finish_reason, str) and raw_finish_reason.strip()
            else None
        )
        returned_model = str(data.get("model") or requested_model).strip() or requested_model

        raw_refusal = message.get("refusal")
        if isinstance(raw_refusal, str) and raw_refusal.strip():
            safe_refusal = self._sanitize_error_text(raw_refusal.strip())[:240]
            raise LLMProviderError(
                f"OpenRouter refused to generate content: {safe_refusal}",
                status_code=502,
            )

        raw_content = message.get("content")
        if raw_content is not None and not isinstance(raw_content, str):
            raise LLMProviderError(
                "OpenRouter returned non-string generated content.",
                status_code=502,
            )

        if raw_content is None or not raw_content.strip():
            comp_tokens, reasoning_tokens = _extract_reasoning_tokens(data.get("usage"))
            if parsed_finish_reason == "content_filter":
                raise LLMProviderError(
                    _format_empty_response_error(
                        content_is_none=(raw_content is None),
                        finish_reason=parsed_finish_reason,
                        has_tool_calls=bool(message.get("tool_calls")),
                        attempts_made=1,
                        completion_tokens=comp_tokens,
                        reasoning_tokens=reasoning_tokens,
                    ),
                    status_code=502,
                )
            raise _RetryableEmptyResponseError(
                returned_model=returned_model,
                finish_reason=parsed_finish_reason,
                content_is_none=(raw_content is None),
                has_tool_calls=bool(message.get("tool_calls")),
                completion_tokens=comp_tokens,
                reasoning_tokens=reasoning_tokens,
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
        """Asynchronously call OpenRouter Chat Completions and return standardized LLMResponse."""
        validated = self._validate_request(request)
        payload, resolved_model, resolved_temp, resolved_max_tokens, msg_count = (
            self._build_payload(validated)
        )
        headers = self._build_headers()
        endpoint = self.settings.openrouter_base_url or OPENROUTER_CHAT_COMPLETIONS_URL
        per_attempt_limit = self.settings.llm_timeout_seconds
        max_retries = self.settings.llm_max_retries
        phase_label = str(validated.metadata.get("stage") or "provider") if validated.metadata else "provider"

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
        last_provider_error: str | None = None

        def _non_empty_usage() -> dict[str, int | None] | None:
            return usage_acc if usage_acc.get("total_tokens") is not None else None

        def _check_deadline_and_compute_timeout() -> float:
            if deadline_monotonic is None:
                return per_attempt_limit
            remaining = deadline_monotonic - time.monotonic()
            if remaining <= 0:
                detail = "OpenRouter exceeded overall execution deadline"
                if last_provider_error:
                    detail += f" after prior failure ({last_provider_error})"
                detail += "."
                raise LLMProviderError(
                    detail,
                    status_code=504,
                    provider="openrouter",
                    returned_model=last_returned_model,
                    finish_reason=last_finish_reason,
                    upstream_status=last_http_status,
                    attempts=recorded_attempts,
                    usage=_non_empty_usage(),
                )
            return min(per_attempt_limit, max(0.05, remaining))

        client_kwargs: dict[str, Any] = {"timeout": httpx.Timeout(per_attempt_limit)}
        if self._transport is not None:
            client_kwargs["transport"] = self._transport

        try:
            async with httpx.AsyncClient(**client_kwargs) as client:
                attempt = 0
                while True:
                    effective_timeout = _check_deadline_and_compute_timeout()
                    try:
                        response, post_delay, err_note, telemetry = await self._post_single_attempt(
                            client,
                            endpoint=endpoint,
                            payload=payload,
                            headers=headers,
                            resolved_model=resolved_model,
                            attempt=attempt,
                            max_retries=max_retries,
                            per_attempt_timeout=effective_timeout,
                            attempt_history=recorded_attempts,
                            usage_acc=usage_acc,
                            phase_label=phase_label,
                        )
                    except _RetryableUnsupportedReasoningError:
                        last_returned_model = (
                            recorded_attempts[-1].get("returned_model") if recorded_attempts else last_returned_model
                        )
                        last_http_status = (
                            recorded_attempts[-1].get("http_status") if recorded_attempts else last_http_status
                        )
                        last_provider_error = f"HTTP {last_http_status}: unsupported reasoning parameter"
                        logger.warning(
                            "OpenRouter rejected reasoning parameter for model '%s', "
                            "retrying without reasoning on same model (attempt %d/%d)",
                            resolved_model,
                            attempt + 1,
                            max_retries,
                        )
                        payload.pop("reasoning", None)
                        attempt += 1
                        continue
                    except LLMProviderError as exc:
                        # Enrich if a prior attempt had another meaningful upstream error
                        if exc.status_code == 504 and last_provider_error and last_provider_error not in exc.message:
                            raise LLMProviderError(
                                f"{exc.message} Prior attempt failed with: {last_provider_error}.",
                                status_code=504,
                                provider="openrouter",
                                returned_model=exc.returned_model or last_returned_model,
                                finish_reason=exc.finish_reason or last_finish_reason,
                                upstream_status=exc.upstream_status or last_http_status,
                                attempts=recorded_attempts,
                                usage=_non_empty_usage(),
                            ) from exc
                        raise

                    if recorded_attempts:
                        latest = recorded_attempts[-1]
                        if latest.get("returned_model"):
                            last_returned_model = str(latest["returned_model"])
                        if latest.get("finish_reason"):
                            last_finish_reason = str(latest["finish_reason"])
                        if latest.get("http_status") is not None:
                            last_http_status = int(latest["http_status"])

                    if response is None:
                        assert post_delay is not None
                        if err_note:
                            last_provider_error = err_note
                        if deadline_monotonic is not None and (time.monotonic() + post_delay >= deadline_monotonic):
                            detail = "OpenRouter exceeded overall execution deadline before retry"
                            if last_provider_error:
                                detail += f" (last error: {last_provider_error})"
                            detail += "."
                            raise LLMProviderError(
                                detail,
                                status_code=504,
                                provider="openrouter",
                                returned_model=last_returned_model,
                                finish_reason=last_finish_reason,
                                upstream_status=last_http_status,
                                attempts=recorded_attempts,
                                usage=_non_empty_usage(),
                            )
                        await self._sleep_fn(post_delay)
                        attempt += 1
                        continue

                    try:
                        parsed = self._parse_response(
                            response=response,
                            request=validated,
                            requested_model=resolved_model,
                            resolved_temp=resolved_temp,
                            resolved_max_tokens=resolved_max_tokens,
                            message_count=msg_count,
                        )
                        if parsed.request_metadata is not None:
                            parsed.request_metadata["http_attempts"] = len(recorded_attempts)
                        return parsed
                    except _RetryableEmptyResponseError as empty_exc:
                        last_returned_model = empty_exc.returned_model or last_returned_model
                        last_finish_reason = empty_exc.finish_reason or last_finish_reason
                        last_http_status = 200
                        empty_summary = _format_empty_response_error(
                            content_is_none=empty_exc.content_is_none,
                            finish_reason=empty_exc.finish_reason,
                            has_tool_calls=empty_exc.has_tool_calls,
                            attempts_made=1,
                            completion_tokens=empty_exc.completion_tokens,
                            reasoning_tokens=empty_exc.reasoning_tokens,
                        )
                        last_provider_error = empty_summary
                        if recorded_attempts:
                            recorded_attempts[-1]["error_detail"] = empty_summary[:400]

                        if attempt >= max_retries:
                            logger.warning(
                                "OpenRouter returned empty text after %d attempt(s) "
                                "(requested_model='%s', returned_model='%s', finish_reason=%s, "
                                "completion_tokens=%s, reasoning_tokens=%s)",
                                attempt + 1,
                                resolved_model,
                                empty_exc.returned_model,
                                empty_exc.finish_reason,
                                empty_exc.completion_tokens,
                                empty_exc.reasoning_tokens,
                            )
                            raise LLMProviderError(
                                _format_empty_response_error(
                                    content_is_none=empty_exc.content_is_none,
                                    finish_reason=empty_exc.finish_reason,
                                    has_tool_calls=empty_exc.has_tool_calls,
                                    attempts_made=attempt + 1,
                                    completion_tokens=empty_exc.completion_tokens,
                                    reasoning_tokens=empty_exc.reasoning_tokens,
                                ),
                                status_code=502,
                                provider="openrouter",
                                returned_model=last_returned_model,
                                finish_reason=last_finish_reason,
                                upstream_status=200,
                                attempts=recorded_attempts,
                                usage=_non_empty_usage(),
                            ) from empty_exc

                        delay = min(0.5 * (2**attempt) + random.uniform(0.0, 0.2), 10.0)
                        if deadline_monotonic is not None and (time.monotonic() + delay >= deadline_monotonic):
                            raise LLMProviderError(
                                f"OpenRouter exceeded overall execution deadline after empty response ({empty_summary})",
                                status_code=504,
                                provider="openrouter",
                                returned_model=last_returned_model,
                                finish_reason=last_finish_reason,
                                upstream_status=200,
                                attempts=recorded_attempts,
                                usage=_non_empty_usage(),
                            ) from empty_exc
                        logger.warning(
                            "OpenRouter returned empty content for model '%s' "
                            "(returned_model='%s', finish_reason=%s, completion_tokens=%s, reasoning_tokens=%s), "
                            "retrying in %.2fs (attempt %d/%d)",
                            resolved_model,
                            empty_exc.returned_model,
                            empty_exc.finish_reason,
                            empty_exc.completion_tokens,
                            empty_exc.reasoning_tokens,
                            delay,
                            attempt + 1,
                            max_retries,
                        )
                        await self._sleep_fn(delay)
                        attempt += 1
                        continue
                    except LLMProviderError as parse_err:
                        if recorded_attempts and not recorded_attempts[-1].get("error_detail"):
                            recorded_attempts[-1]["error_detail"] = self._sanitize_error_text(parse_err.message)[:400]
                        raise LLMProviderError(
                            parse_err.message,
                            status_code=parse_err.status_code,
                            provider="openrouter",
                            returned_model=last_returned_model,
                            finish_reason=last_finish_reason,
                            upstream_status=last_http_status or 200,
                            attempts=recorded_attempts,
                            usage=_non_empty_usage(),
                        ) from parse_err
        except LLMProviderError:
            raise
        except Exception as exc:
            safe_msg = self._sanitize_error_text(str(exc))
            raise LLMProviderError(
                f"Unexpected OpenRouter provider error ({type(exc).__name__}): {safe_msg}",
                status_code=502,
                provider="openrouter",
                returned_model=last_returned_model,
                finish_reason=last_finish_reason,
                upstream_status=last_http_status,
                attempts=recorded_attempts,
                usage=_non_empty_usage(),
            ) from exc
