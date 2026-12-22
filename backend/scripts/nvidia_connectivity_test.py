"""Isolated NVIDIA NIM API connectivity and JSON-response diagnostic helper.

This module intentionally does NOT modify or register into the main application
LLM factory, OpenRouter provider, research synthesis pipeline, RAG service, or
SQLite persistence.
"""

import json
from pathlib import Path
import re
import sys
import time
from typing import Any
from urllib.parse import quote, quote_plus

import httpx
from pydantic import BaseModel, ConfigDict, Field, SecretStr, ValidationError
from pydantic_settings import BaseSettings, SettingsConfigDict

BACKEND_DIR = Path(__file__).resolve().parents[1]
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.agents.base import _StructuredParseError, extract_json_object  # noqa: E402

DEFAULT_NVIDIA_BASE_URL = "https://integrate.api.nvidia.com/v1"
CHAT_COMPLETIONS_PATH = "/chat/completions"
DEFAULT_NVIDIA_MODEL = "nvidia/nemotron-3.5-super-vl-120b-a12b"
DEFAULT_TIMEOUT_SECONDS = 30.0
DEFAULT_MAX_TOKENS = 512

_BEARER_TOKEN_RE = re.compile(r"(Bearer\s+)[A-Za-z0-9._\-]+", re.IGNORECASE)

_SYSTEM_PROMPT = (
    "You are a concise research assistant. Return ONLY one valid JSON object "
    "matching this exact schema and nothing else: "
    '{"concept":"string","summary":"string","key_limitation":"string"}.'
)

_USER_PROMPT = (
    "Briefly explain Reciprocal Rank Fusion (RRF) for combining BM25 keyword search "
    "and dense vector retrieval in one concise JSON object."
)


class NvidiaConnectivitySettings(BaseSettings):
    """Isolated settings loader reading NVIDIA_API_KEY strictly as SecretStr."""

    model_config = SettingsConfigDict(
        env_file=str(BACKEND_DIR / ".env"),
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    nvidia_api_key: SecretStr | None = Field(
        default=None,
        description="NVIDIA NIM API key loaded securely as SecretStr.",
    )
    nvidia_base_url: str = Field(
        default=DEFAULT_NVIDIA_BASE_URL,
        description="NVIDIA OpenAI-compatible NIM base URL.",
    )
    nvidia_model: str = Field(
        default=DEFAULT_NVIDIA_MODEL,
        min_length=1,
        max_length=200,
        description="Target NVIDIA NIM model identifier.",
    )
    nvidia_timeout_seconds: float = Field(
        default=DEFAULT_TIMEOUT_SECONDS,
        ge=1.0,
        le=120.0,
        description="HTTP timeout in seconds for the isolated NVIDIA connectivity check.",
    )
    nvidia_max_tokens: int = Field(
        default=DEFAULT_MAX_TOKENS,
        ge=16,
        le=2048,
        description="Maximum completion tokens for the connectivity check.",
    )


class NvidiaSampleExplanation(BaseModel):
    """Validated JSON response contract expected from the connectivity test prompt."""

    model_config = ConfigDict(extra="forbid")

    concept: str = Field(..., min_length=1, max_length=200)
    summary: str = Field(..., min_length=1, max_length=1000)
    key_limitation: str = Field(..., min_length=1, max_length=600)


class NvidiaTokenUsage(BaseModel):
    """Sanitized token usage metadata extracted from NVIDIA NIM response."""

    model_config = ConfigDict(extra="forbid")

    prompt_tokens: int | None = Field(default=None, ge=0)
    completion_tokens: int | None = Field(default=None, ge=0)
    total_tokens: int | None = Field(default=None, ge=0)
    reasoning_tokens: int | None = Field(default=None, ge=0)


class NvidiaConnectivityDiagnostics(BaseModel):
    """Safe, secret-free diagnostic report for a single NVIDIA NIM connectivity check."""

    model_config = ConfigDict(extra="forbid")

    ok: bool
    http_status: int | None = Field(default=None, ge=100, le=599)
    requested_model: str
    returned_model: str | None = None
    response_time_seconds: float = Field(..., ge=0.0)
    finish_reason: str | None = None
    usage: NvidiaTokenUsage | None = None
    output_chars: int | None = Field(default=None, ge=0)
    valid_json: bool = False
    parsed_payload: NvidiaSampleExplanation | None = None
    error_category: str | None = None
    error_detail: str | None = None


def _safe_non_negative_int(value: Any) -> int | None:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        return None
    return value


def _sanitize_text(message: str | None, api_key: str | None) -> str:
    """Scrub Bearer tokens and exact API key variants before surfacing any text."""
    if not message:
        return "Unknown error"
    cleaned = _BEARER_TOKEN_RE.sub(r"\1[REDACTED]", str(message))
    if api_key:
        for variant in {api_key, quote(api_key, safe=""), quote_plus(api_key)}:
            if variant:
                cleaned = cleaned.replace(variant, "[REDACTED]")
    return cleaned.strip()[:350]


def _extract_usage(raw_usage: Any) -> NvidiaTokenUsage | None:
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
    return NvidiaTokenUsage(
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
        total_tokens=total_tokens,
        reasoning_tokens=reasoning_tokens,
    )


def _extract_upstream_error_message(response: httpx.Response) -> str | None:
    try:
        data = response.json()
    except Exception:
        return None
    if not isinstance(data, dict):
        return None
    for key in ("error", "detail", "message"):
        val = data.get(key)
        if isinstance(val, dict) and val.get("message"):
            return str(val["message"])
        if isinstance(val, str) and val.strip():
            return val.strip()
    return None


def _build_endpoint_url(base_url: str) -> str:
    cleaned = base_url.strip().rstrip("/")
    if cleaned.endswith(CHAT_COMPLETIONS_PATH):
        return cleaned
    return f"{cleaned}{CHAT_COMPLETIONS_PATH}"


def run_nvidia_connectivity_test(
    settings: NvidiaConnectivitySettings | None = None,
    *,
    transport: httpx.BaseTransport | None = None,
) -> NvidiaConnectivityDiagnostics:
    """Execute one small non-streaming NVIDIA NIM request and return safe diagnostics."""
    resolved = settings or NvidiaConnectivitySettings()
    requested_model = resolved.nvidia_model.strip() or DEFAULT_NVIDIA_MODEL
    secret_obj = resolved.nvidia_api_key
    raw_api_key = secret_obj.get_secret_value().strip() if secret_obj is not None else ""

    if not raw_api_key:
        return NvidiaConnectivityDiagnostics(
            ok=False,
            requested_model=requested_model,
            response_time_seconds=0.0,
            error_category="config_error",
            error_detail="NVIDIA_API_KEY is not configured or is empty.",
        )

    endpoint_url = _build_endpoint_url(resolved.nvidia_base_url or DEFAULT_NVIDIA_BASE_URL)
    headers = {
        "Authorization": f"Bearer {raw_api_key}",
        "Content-Type": "application/json",
        "Accept": "application/json",
    }
    payload = {
        "model": requested_model,
        "messages": [
            {"role": "system", "content": _SYSTEM_PROMPT},
            {"role": "user", "content": _USER_PROMPT},
        ],
        "stream": False,
        "max_tokens": resolved.nvidia_max_tokens,
        "temperature": 0.2,
    }

    client_kwargs: dict[str, Any] = {
        "timeout": httpx.Timeout(resolved.nvidia_timeout_seconds),
    }
    if transport is not None:
        client_kwargs["transport"] = transport

    started = time.perf_counter()
    try:
        with httpx.Client(**client_kwargs) as client:
            response = client.post(endpoint_url, headers=headers, json=payload)
    except httpx.TimeoutException as exc:
        elapsed = round(time.perf_counter() - started, 3)
        return NvidiaConnectivityDiagnostics(
            ok=False,
            requested_model=requested_model,
            response_time_seconds=elapsed,
            error_category="timeout",
            error_detail=_sanitize_text(
                f"NVIDIA API request timed out after {resolved.nvidia_timeout_seconds:.1f}s ({type(exc).__name__}).",
                raw_api_key,
            ),
        )
    except httpx.TransportError as exc:
        elapsed = round(time.perf_counter() - started, 3)
        return NvidiaConnectivityDiagnostics(
            ok=False,
            requested_model=requested_model,
            response_time_seconds=elapsed,
            error_category="network_error",
            error_detail=_sanitize_text(
                f"NVIDIA API network transport failure ({type(exc).__name__}).",
                raw_api_key,
            ),
        )

    elapsed = round(time.perf_counter() - started, 3)
    status = response.status_code
    upstream_err = _extract_upstream_error_message(response)
    safe_upstream = _sanitize_text(upstream_err, raw_api_key) if upstream_err else None

    if status != 200:
        if status == 401:
            category = "authentication_error"
            detail = "NVIDIA API rejected authentication credentials (HTTP 401)."
        elif status == 403:
            category = "access_restricted"
            detail = f"Access restricted for model or account (HTTP 403){': ' + safe_upstream if safe_upstream else '.'}"
        elif status == 404:
            category = "not_found"
            detail = f"NVIDIA model or endpoint not found (HTTP 404){': ' + safe_upstream if safe_upstream else '.'}"
        elif status == 429:
            category = "rate_limited"
            retry_after = response.headers.get("Retry-After")
            retry_note = f" Retry-After={retry_after.strip()}s." if retry_after and retry_after.strip() else ""
            detail = f"NVIDIA API rate limit exceeded (HTTP 429).{retry_note}"
        elif status >= 500:
            category = "upstream_error"
            detail = f"NVIDIA upstream service error (HTTP {status}){': ' + safe_upstream if safe_upstream else '.'}"
        else:
            category = "http_client_error"
            detail = f"NVIDIA API returned HTTP {status}{': ' + safe_upstream if safe_upstream else '.'}"
        return NvidiaConnectivityDiagnostics(
            ok=False,
            http_status=status,
            requested_model=requested_model,
            response_time_seconds=elapsed,
            error_category=category,
            error_detail=_sanitize_text(detail, raw_api_key),
        )

    try:
        data = response.json()
    except Exception:
        return NvidiaConnectivityDiagnostics(
            ok=False,
            http_status=status,
            requested_model=requested_model,
            response_time_seconds=elapsed,
            error_category="unexpected_response",
            error_detail="NVIDIA API returned HTTP 200 with non-JSON response body.",
        )

    if not isinstance(data, dict):
        return NvidiaConnectivityDiagnostics(
            ok=False,
            http_status=status,
            requested_model=requested_model,
            response_time_seconds=elapsed,
            error_category="unexpected_response",
            error_detail="NVIDIA API response root JSON was not an object.",
        )

    returned_model = (
        data["model"].strip()
        if isinstance(data.get("model"), str) and data["model"].strip()
        else requested_model
    )
    usage = _extract_usage(data.get("usage"))
    choices = data.get("choices")
    if not isinstance(choices, list) or not choices or not isinstance(choices[0], dict):
        return NvidiaConnectivityDiagnostics(
            ok=False,
            http_status=status,
            requested_model=requested_model,
            returned_model=returned_model,
            response_time_seconds=elapsed,
            usage=usage,
            error_category="unexpected_response",
            error_detail="NVIDIA API response did not contain a valid choices[0] entry.",
        )

    choice0 = choices[0]
    raw_fr = choice0.get("finish_reason")
    finish_reason = raw_fr.strip() if isinstance(raw_fr, str) and raw_fr.strip() else None
    message = choice0.get("message")
    if not isinstance(message, dict):
        return NvidiaConnectivityDiagnostics(
            ok=False,
            http_status=status,
            requested_model=requested_model,
            returned_model=returned_model,
            response_time_seconds=elapsed,
            finish_reason=finish_reason,
            usage=usage,
            error_category="unexpected_response",
            error_detail="NVIDIA API choice did not contain a valid message object.",
        )

    raw_content = message.get("content")
    output_chars = len(raw_content) if isinstance(raw_content, str) else (0 if raw_content is None else None)
    if not isinstance(raw_content, str) or not raw_content.strip():
        has_reasoning = bool(message.get("reasoning_content") or message.get("reasoning"))
        reason_note = "; reasoning field present without text content" if has_reasoning else ""
        return NvidiaConnectivityDiagnostics(
            ok=False,
            http_status=status,
            requested_model=requested_model,
            returned_model=returned_model,
            response_time_seconds=elapsed,
            finish_reason=finish_reason,
            usage=usage,
            output_chars=output_chars,
            valid_json=False,
            error_category="empty_response",
            error_detail=(
                f"NVIDIA API returned empty generated text (finish_reason={finish_reason or 'unknown'}"
                f"{reason_note})."
            ),
        )

    try:
        json_text = extract_json_object(raw_content)
        parsed_raw = json.loads(json_text)
        validated = NvidiaSampleExplanation.model_validate(parsed_raw)
    except (_StructuredParseError, json.JSONDecodeError, ValidationError) as exc:
        return NvidiaConnectivityDiagnostics(
            ok=False,
            http_status=status,
            requested_model=requested_model,
            returned_model=returned_model,
            response_time_seconds=elapsed,
            finish_reason=finish_reason,
            usage=usage,
            output_chars=output_chars,
            valid_json=False,
            error_category="invalid_json",
            error_detail=_sanitize_text(
                f"Model output failed JSON validation: {exc}",
                raw_api_key,
            ),
        )

    return NvidiaConnectivityDiagnostics(
        ok=True,
        http_status=status,
        requested_model=requested_model,
        returned_model=returned_model,
        response_time_seconds=elapsed,
        finish_reason=finish_reason,
        usage=usage,
        output_chars=output_chars,
        valid_json=True,
        parsed_payload=validated,
    )


def main() -> int:
    """CLI entrypoint running one connectivity check and printing secret-free JSON diagnostics."""
    result = run_nvidia_connectivity_test()
    print(json.dumps(result.model_dump(mode="json"), indent=2))
    return 0 if result.ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
