"""Offline unit tests for the isolated NVIDIA NIM connectivity diagnostic script."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import sys
from typing import Any

import httpx
import pytest

from app.core.config import Settings

_SCRIPT_PATH = Path(__file__).resolve().parents[1] / "scripts" / "nvidia_connectivity_test.py"
_SPEC = importlib.util.spec_from_file_location("nvidia_connectivity_test", _SCRIPT_PATH)
assert _SPEC is not None and _SPEC.loader is not None
_MOD = importlib.util.module_from_spec(_SPEC)
sys.modules[_SPEC.name] = _MOD
_SPEC.loader.exec_module(_MOD)

NvidiaConnectivitySettings = _MOD.NvidiaConnectivitySettings
run_nvidia_connectivity_test = _MOD.run_nvidia_connectivity_test


def _make_settings(
    *,
    api_key: str | None = "nvapi-unit-test-secret-0001",
    model: str = "nvidia/nemotron-3.5-super-vl-120b-a12b",
    max_tokens: int = 512,
    timeout_seconds: float = 15.0,
) -> Any:
    return NvidiaConnectivitySettings(
        _env_file=None,
        nvidia_api_key=api_key,
        nvidia_model=model,
        nvidia_max_tokens=max_tokens,
        nvidia_timeout_seconds=timeout_seconds,
    )


def test_nvidia_connectivity_valid_json_and_request_contract() -> None:
    """Verify request URL, headers, payload contract, JSON parsing, and diagnostic counters."""
    captured: list[dict[str, Any]] = []
    captured_headers: dict[str, str] = {}
    captured_url = ""

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal captured_url
        captured_url = str(request.url)
        captured_headers.update(dict(request.headers))
        captured.append(json.loads(request.content.decode("utf-8")))
        return httpx.Response(
            200,
            json={
                "model": "nvidia/nemotron-3.5-super-vl-120b-a12b",
                "choices": [
                    {
                        "finish_reason": "stop",
                        "message": {
                            "role": "assistant",
                            "content": json.dumps(
                                {
                                    "concept": "Reciprocal Rank Fusion",
                                    "summary": "Combines ranked lists using 1 / (k + rank) without normalizing raw scores.",
                                    "key_limitation": "Ignores score magnitude differences across heterogeneous retrievers.",
                                }
                            ),
                        },
                    }
                ],
                "usage": {
                    "prompt_tokens": 68,
                    "completion_tokens": 44,
                    "total_tokens": 112,
                    "completion_tokens_details": {"reasoning_tokens": 5},
                },
            },
        )

    result = run_nvidia_connectivity_test(
        settings=_make_settings(),
        transport=httpx.MockTransport(handler),
    )

    assert captured_url == "https://integrate.api.nvidia.com/v1/chat/completions"
    assert captured_headers.get("authorization") == "Bearer nvapi-unit-test-secret-0001"
    assert len(captured) == 1
    assert captured[0]["model"] == "nvidia/nemotron-3.5-super-vl-120b-a12b"
    assert captured[0]["stream"] is False
    assert captured[0]["max_tokens"] == 512
    assert captured[0]["messages"][0]["role"] == "system"
    assert captured[0]["messages"][1]["role"] == "user"

    assert result.ok is True
    assert result.http_status == 200
    assert result.returned_model == "nvidia/nemotron-3.5-super-vl-120b-a12b"
    assert result.finish_reason == "stop"
    assert result.valid_json is True
    assert result.output_chars is not None and result.output_chars > 0
    assert result.usage is not None
    assert result.usage.prompt_tokens == 68
    assert result.usage.completion_tokens == 44
    assert result.usage.total_tokens == 112
    assert result.usage.reasoning_tokens == 5
    assert result.parsed_payload is not None
    assert result.parsed_payload.concept == "Reciprocal Rank Fusion"
    assert "nvapi-unit-test-secret-0001" not in json.dumps(result.model_dump())


def test_nvidia_connectivity_handles_missing_key_without_network() -> None:
    """Missing or blank NVIDIA_API_KEY fails locally with config_error and zero HTTP calls."""
    called = False

    def handler(_request: httpx.Request) -> httpx.Response:
        nonlocal called
        called = True
        return httpx.Response(200)

    result = run_nvidia_connectivity_test(
        settings=_make_settings(api_key="   "),
        transport=httpx.MockTransport(handler),
    )

    assert called is False
    assert result.ok is False
    assert result.error_category == "config_error"
    assert result.valid_json is False


@pytest.mark.parametrize(
    ("status_code", "expected_category"),
    [
        (401, "authentication_error"),
        (403, "access_restricted"),
        (404, "not_found"),
        (429, "rate_limited"),
        (503, "upstream_error"),
    ],
)
def test_nvidia_connectivity_http_errors_and_secret_redaction(
    status_code: int,
    expected_category: str,
) -> None:
    """HTTP error categories are surfaced cleanly while any echoed secret or Bearer token is redacted."""
    secret = "nvapi-sensitive-key-xyz987"

    def handler(_request: httpx.Request) -> httpx.Response:
        headers = {"Retry-After": "12"} if status_code == 429 else {}
        return httpx.Response(
            status_code,
            headers=headers,
            json={"error": {"message": f"Failure with Bearer {secret} and key {secret}"}},
        )

    result = run_nvidia_connectivity_test(
        settings=_make_settings(api_key=secret),
        transport=httpx.MockTransport(handler),
    )

    assert result.ok is False
    assert result.http_status == status_code
    assert result.error_category == expected_category
    assert result.valid_json is False
    serialized = json.dumps(result.model_dump())
    assert secret not in serialized
    if status_code == 429:
        assert "Retry-After=12s" in (result.error_detail or "")


def test_nvidia_connectivity_timeout_empty_content_and_malformed_json() -> None:
    """Timeouts, empty content (with hidden reasoning), and malformed JSON return clear diagnostics."""
    secret = "nvapi-timeout-secret-111"

    def timeout_handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout(f"Timeout calling with Bearer {secret}", request=request)

    timeout_res = run_nvidia_connectivity_test(
        settings=_make_settings(api_key=secret),
        transport=httpx.MockTransport(timeout_handler),
    )
    assert timeout_res.ok is False
    assert timeout_res.error_category == "timeout"
    assert secret not in (timeout_res.error_detail or "")

    def empty_reasoning_handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "model": "nvidia/nemotron-3.5-super-vl-120b-a12b",
                "choices": [
                    {
                        "finish_reason": "length",
                        "message": {
                            "role": "assistant",
                            "content": None,
                            "reasoning_content": "PRIVATE HIDDEN CHAIN OF THOUGHT",
                        },
                    }
                ],
                "usage": {"prompt_tokens": 50, "completion_tokens": 512, "total_tokens": 562},
            },
        )

    empty_res = run_nvidia_connectivity_test(
        settings=_make_settings(api_key=secret),
        transport=httpx.MockTransport(empty_reasoning_handler),
    )
    assert empty_res.ok is False
    assert empty_res.error_category == "empty_response"
    assert empty_res.output_chars == 0
    assert empty_res.finish_reason == "length"
    assert "PRIVATE HIDDEN CHAIN OF THOUGHT" not in json.dumps(empty_res.model_dump())

    def bad_json_handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "model": "nvidia/nemotron-3.5-super-vl-120b-a12b",
                "choices": [
                    {
                        "finish_reason": "stop",
                        "message": {"role": "assistant", "content": '{"concept": "RRF"'},
                    }
                ],
            },
        )

    bad_json_res = run_nvidia_connectivity_test(
        settings=_make_settings(api_key=secret),
        transport=httpx.MockTransport(bad_json_handler),
    )
    assert bad_json_res.ok is False
    assert bad_json_res.http_status == 200
    assert bad_json_res.valid_json is False
    assert bad_json_res.error_category == "invalid_json"


def test_existing_openrouter_settings_remain_intact(tmp_path: Path) -> None:
    """Main application Settings continues loading OpenRouter/Mock cleanly alongside NVIDIA fields."""
    app_settings = Settings(
        _env_file=None,
        data_dir=tmp_path,
        llm_provider="openrouter",
        llm_model="openrouter/free",
        openrouter_reasoning_effort="minimal",
        research_synthesis_max_tokens=2400,
    )
    assert app_settings.llm_provider == "openrouter"
    assert app_settings.llm_model == "openrouter/free"
    assert app_settings.openrouter_reasoning_effort == "minimal"
    assert app_settings.research_synthesis_max_tokens == 2400
    # NVIDIA settings exist in Settings since the approved integration Step 1, but stay unset here.
    assert app_settings.nvidia_api_key is None
    assert app_settings.llm_provider == "openrouter"
