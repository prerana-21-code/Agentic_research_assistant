"""Unit tests for Module 8 Phase 2: OpenRouterProvider and factory integration."""

import json
import logging
from pathlib import Path
from typing import Any

import httpx
import pytest

from app.core.config import Settings
from app.core.exceptions import LLMConfigurationError, LLMProviderError
from app.llm import MockProvider, OpenRouterProvider, create_llm_provider
from app.schemas.llm import LLMMessage, LLMRequest, LLMUsage


def _make_settings(
    tmp_path: Path,
    *,
    api_key: str | None = "sk-or-v1-unit-test-secret-0001",
    llm_provider: str = "openrouter",
    llm_model: str = "openrouter/free",
    llm_temperature: float = 0.25,
    llm_max_tokens: int = 512,
    llm_max_retries: int = 2,
    site_url: str | None = None,
    app_title: str | None = None,
    openrouter_reasoning_effort: str | None = None,
) -> Settings:
    """Create isolated offline Settings without reading local backend/.env."""
    return Settings(
        _env_file=None,
        data_dir=tmp_path / "data",
        llm_provider=llm_provider,
        llm_model=llm_model,
        llm_temperature=llm_temperature,
        llm_max_tokens=llm_max_tokens,
        llm_max_retries=llm_max_retries,
        openrouter_api_key=api_key,  # type: ignore[arg-type]
        openrouter_site_url=site_url,
        openrouter_app_title=app_title,
        openrouter_reasoning_effort=openrouter_reasoning_effort,  # type: ignore[arg-type]
    )


async def _no_sleep(_seconds: float) -> None:
    return None


@pytest.mark.anyio
async def test_openrouter_success_payload_headers_and_usage(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    """Verifies OpenRouter request payload, optional headers, usage extraction, and secret hygiene."""
    captured: dict[str, Any] = {}
    dummy_key = "sk-or-v1-unit-test-secret-0001"

    def handler(request: httpx.Request) -> httpx.Response:
        captured["url"] = str(request.url)
        captured["method"] = request.method
        captured["headers"] = {k.lower(): v for k, v in request.headers.items()}
        captured["body"] = json.loads(request.content.decode("utf-8"))
        return httpx.Response(
            200,
            json={
                "id": "gen-12345",
                "model": "meta-llama/llama-3.3-70b-instruct:free",
                "choices": [
                    {
                        "index": 0,
                        "message": {
                            "role": "assistant",
                            "content": "Hybrid retrieval combines BM25 lexical matching with dense vectors [chunk_1].",
                        },
                        "finish_reason": "stop",
                    }
                ],
                "usage": {
                    "prompt_tokens": 42,
                    "completion_tokens": 18,
                    "total_tokens": 60,
                },
            },
        )

    settings = _make_settings(
        tmp_path,
        api_key=dummy_key,
        site_url="https://research.example.edu",
        app_title="Agentic Research Assistant",
    )
    provider = OpenRouterProvider(
        settings=settings,
        transport=httpx.MockTransport(handler),
        sleep_fn=_no_sleep,
    )

    req = LLMRequest(
        system_instruction="Be concise and ground every claim.",
        messages=[LLMMessage(role="user", content="Explain hybrid retrieval.")],
        temperature=0.4,
        max_tokens=300,
        metadata={"project_id": 9},
    )

    with caplog.at_level(logging.DEBUG):
        resp = await provider.generate(req)

    # Endpoint & headers
    assert captured["method"] == "POST"
    assert captured["url"] == "https://openrouter.ai/api/v1/chat/completions"
    assert captured["headers"]["authorization"] == f"Bearer {dummy_key}"
    assert captured["headers"]["content-type"] == "application/json"
    assert captured["headers"]["http-referer"] == "https://research.example.edu"
    assert captured["headers"]["x-openrouter-title"] == "Agentic Research Assistant"

    # Request JSON payload
    assert captured["body"] == {
        "model": "openrouter/free",
        "messages": [
            {"role": "system", "content": "Be concise and ground every claim."},
            {"role": "user", "content": "Explain hybrid retrieval."},
        ],
        "temperature": 0.4,
        "max_tokens": 300,
    }

    # Normalized LLMResponse
    assert resp.provider == "openrouter"
    assert resp.model == "meta-llama/llama-3.3-70b-instruct:free"
    assert resp.is_mock is False
    assert resp.finish_reason == "stop"
    assert "Hybrid retrieval combines BM25" in resp.text
    assert resp.usage == LLMUsage(prompt_tokens=42, completion_tokens=18, total_tokens=60)
    assert resp.request_metadata["requested_model"] == "openrouter/free"
    assert resp.request_metadata["response_id"] == "gen-12345"
    assert resp.request_metadata["project_id"] == 9
    assert resp.request_metadata["mock_mode"] is False

    # API key never leaked into response serialization or logs
    assert dummy_key not in resp.model_dump_json()
    assert dummy_key not in caplog.text


@pytest.mark.anyio
async def test_openrouter_model_defaults_overrides_and_omits_optional_headers(tmp_path: Path) -> None:
    """Uses openrouter/free fallback when default mock model unchanged, allows request overrides, omits unset URL/title."""
    captured_bodies: list[dict[str, Any]] = []
    captured_headers: list[dict[str, str]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        captured_headers.append({k.lower(): v for k, v in request.headers.items()})
        captured_bodies.append(json.loads(request.content.decode("utf-8")))
        return httpx.Response(
            200,
            json={
                "choices": [{"message": {"content": "Ok"}, "finish_reason": "stop"}],
            },
        )

    # Notice llm_model left at Phase 1 default 'mock-research-llm' -> OpenRouterProvider selects 'openrouter/free'
    settings = _make_settings(
        tmp_path,
        llm_model="mock-research-llm",
        llm_temperature=0.15,
        llm_max_tokens=200,
        site_url=None,
        app_title=None,
    )
    provider = OpenRouterProvider(
        settings=settings,
        transport=httpx.MockTransport(handler),
        sleep_fn=_no_sleep,
    )

    resp_default = await provider.generate(LLMRequest(prompt="Default model test"))
    assert captured_bodies[0]["model"] == "openrouter/free"
    assert captured_bodies[0]["temperature"] == 0.15
    assert captured_bodies[0]["max_tokens"] == 200
    assert "http-referer" not in captured_headers[0]
    assert "x-openrouter-title" not in captured_headers[0]
    assert resp_default.usage is None

    # Request-level model override
    resp_custom = await provider.generate(
        LLMRequest(prompt="Custom model test", model="google/gemma-3-27b-it:free")
    )
    assert captured_bodies[1]["model"] == "google/gemma-3-27b-it:free"
    assert resp_custom.model == "google/gemma-3-27b-it:free"


def test_openrouter_missing_api_key_and_factory_behavior(tmp_path: Path) -> None:
    """Missing/blank OPENROUTER_API_KEY fails configuration; factory preserves mock default."""
    for bad_key in (None, "", "   "):
        settings = _make_settings(tmp_path, api_key=bad_key)
        with pytest.raises(LLMConfigurationError, match="OPENROUTER_API_KEY"):
            OpenRouterProvider(settings=settings)
        with pytest.raises(LLMConfigurationError, match="OPENROUTER_API_KEY"):
            create_llm_provider(settings=settings)

    valid_or_settings = _make_settings(tmp_path, llm_provider="openrouter")
    or_provider = create_llm_provider(settings=valid_or_settings)
    assert isinstance(or_provider, OpenRouterProvider)

    default_mock_settings = Settings(_env_file=None, data_dir=tmp_path / "data")
    assert default_mock_settings.llm_provider == "mock"
    assert isinstance(create_llm_provider(settings=default_mock_settings), MockProvider)

    with pytest.raises(LLMConfigurationError, match="Unsupported LLM provider"):
        create_llm_provider(settings=valid_or_settings, provider_name="unknown")


@pytest.mark.anyio
async def test_openrouter_auth_and_model_unavailable_errors_no_secret_leak(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """401/403 authentication errors and model unavailable errors raise sanitized LLMProviderError without retries."""
    secret = "sk-or-v1-secret-must-not-appear"

    for status in (401, 403):
        calls = {"count": 0}

        def auth_handler(_request: httpx.Request, code: int = status) -> httpx.Response:
            calls["count"] += 1
            return httpx.Response(code, json={"error": {"message": f"Invalid secret {secret}"}})

        provider = OpenRouterProvider(
            settings=_make_settings(tmp_path, api_key=secret, llm_max_retries=2),
            transport=httpx.MockTransport(auth_handler),
            sleep_fn=_no_sleep,
        )
        with pytest.raises(LLMProviderError) as exc_info:
            await provider.generate(LLMRequest(prompt="Auth check"))
        assert calls["count"] == 1  # No retry on 401/403
        assert exc_info.value.status_code == status
        assert secret not in str(exc_info.value)

    # Model unavailable (404 and structured 503 with zero retries on 404)
    def unavail_handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            404,
            json={"error": {"code": "no_endpoints", "message": "No endpoints found for missing-model"}},
        )

    provider_404 = OpenRouterProvider(
        settings=_make_settings(tmp_path, api_key=secret, llm_max_retries=1),
        transport=httpx.MockTransport(unavail_handler),
        sleep_fn=_no_sleep,
    )
    with pytest.raises(LLMProviderError, match="unavailable") as exc_404:
        await provider_404.generate(LLMRequest(prompt="Check unavailable model"))
    assert exc_404.value.status_code == 503
    assert secret not in caplog.text


@pytest.mark.anyio
async def test_openrouter_rate_limit_retry_after_and_server_error_retries(tmp_path: Path) -> None:
    """429 respects Retry-After and recovers on bounded retry, or fails cleanly when exhausted."""
    sleeps: list[float] = []

    async def record_sleep(seconds: float) -> None:
        sleeps.append(seconds)

    # Scenario 1: Transient 429 with Retry-After recovers on 2nd attempt
    attempts = {"count": 0}

    def recovering_handler(_request: httpx.Request) -> httpx.Response:
        attempts["count"] += 1
        if attempts["count"] == 1:
            return httpx.Response(429, headers={"Retry-After": "1.5"}, json={"error": {"message": "Rate limit"}})
        return httpx.Response(
            200,
            json={"choices": [{"message": {"content": "Recovered response."}, "finish_reason": "stop"}]},
        )

    provider = OpenRouterProvider(
        settings=_make_settings(tmp_path, llm_max_retries=2),
        transport=httpx.MockTransport(recovering_handler),
        sleep_fn=record_sleep,
    )
    ok_resp = await provider.generate(LLMRequest(prompt="Retry test"))
    assert ok_resp.text == "Recovered response."
    assert attempts["count"] == 2
    assert sleeps == [1.5]

    # Scenario 2: Exhausted 429 raises 429 LLMProviderError
    exhausted_attempts = {"count": 0}

    def always_429(_request: httpx.Request) -> httpx.Response:
        exhausted_attempts["count"] += 1
        return httpx.Response(429, headers={"Retry-After": "100"})

    provider_429 = OpenRouterProvider(
        settings=_make_settings(tmp_path, llm_max_retries=1),
        transport=httpx.MockTransport(always_429),
        sleep_fn=record_sleep,
    )
    with pytest.raises(LLMProviderError, match="rate limit") as exc_429:
        await provider_429.generate(LLMRequest(prompt="Exhaust 429"))
    assert exhausted_attempts["count"] == 2
    assert exc_429.value.status_code == 429
    # Retry-After capped at 10.0s
    assert sleeps[-1] == 10.0

    # Scenario 3: 5xx upstream server errors exhaust retries
    server_attempts = {"count": 0}

    def always_502(_request: httpx.Request) -> httpx.Response:
        server_attempts["count"] += 1
        return httpx.Response(502, text="Bad gateway raw sensitive trace")

    provider_502 = OpenRouterProvider(
        settings=_make_settings(tmp_path, llm_max_retries=1),
        transport=httpx.MockTransport(always_502),
        sleep_fn=_no_sleep,
    )
    with pytest.raises(LLMProviderError, match="HTTP 502") as exc_502:
        await provider_502.generate(LLMRequest(prompt="Server error"))
    assert server_attempts["count"] == 2
    assert "raw sensitive trace" not in str(exc_502.value)


@pytest.mark.anyio
async def test_openrouter_network_timeout_malformed_and_empty_responses(tmp_path: Path) -> None:
    """Handles network failure, timeouts, invalid JSON, missing choices, and empty text cleanly."""
    # Network timeout
    def timeout_handler(_request: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("timed out")

    p_timeout = OpenRouterProvider(
        settings=_make_settings(tmp_path, llm_max_retries=1),
        transport=httpx.MockTransport(timeout_handler),
        sleep_fn=_no_sleep,
    )
    with pytest.raises(LLMProviderError, match="timed out") as exc_to:
        await p_timeout.generate(LLMRequest(prompt="Timeout test"))
    assert exc_to.value.status_code == 504

    # Network transport failure
    def net_handler(_request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("DNS/connection failure")

    p_net = OpenRouterProvider(
        settings=_make_settings(tmp_path, llm_max_retries=1),
        transport=httpx.MockTransport(net_handler),
        sleep_fn=_no_sleep,
    )
    with pytest.raises(LLMProviderError, match="network failure") as exc_net:
        await p_net.generate(LLMRequest(prompt="Network test"))
    assert exc_net.value.status_code == 502

    # Malformed payloads & empty responses
    malformed_responses = [
        (httpx.Response(200, text="<html>not json</html>"), "invalid JSON"),
        (httpx.Response(200, json=["unexpected_list"]), "must be an object"),
        (httpx.Response(200, json={"choices": []}), "choices\\[0\\]"),
        (httpx.Response(200, json={"choices": [{"message": {}}]}), "choices\\[0\\]\\.message\\.content"),
        (httpx.Response(200, json={"choices": [{"message": {"content": None}}]}), "empty generated text"),
        (httpx.Response(200, json={"choices": [{"message": {"content": "   "}}]}), "empty generated text"),
    ]
    for fake_resp, expected_pattern in malformed_responses:
        p_bad = OpenRouterProvider(
            settings=_make_settings(tmp_path, llm_max_retries=0),
            transport=httpx.MockTransport(lambda _req, r=fake_resp: r),
            sleep_fn=_no_sleep,
        )
        with pytest.raises(LLMProviderError, match=expected_pattern):
            await p_bad.generate(LLMRequest(prompt="Malformed payload test"))


@pytest.mark.anyio
async def test_openrouter_empty_response_retries_bounded_and_recovers(tmp_path: Path) -> None:
    """Transient HTTP 200 empty/null reasoning-truncated outputs retry up to llm_max_retries using the same free model."""
    attempts = {"count": 0}
    requested_models: list[str] = []
    sleeps: list[float] = []

    async def record_sleep(seconds: float) -> None:
        sleeps.append(seconds)

    def handler(request: httpx.Request) -> httpx.Response:
        attempts["count"] += 1
        body = json.loads(request.content.decode("utf-8"))
        requested_models.append(body["model"])
        if attempts["count"] == 1:
            return httpx.Response(
                200,
                json={
                    "id": "gen-empty-1",
                    "model": "nvidia/nemotron-3.5-lightning:free",
                    "choices": [
                        {
                            "index": 0,
                            "finish_reason": "length",
                            "message": {
                                "role": "assistant",
                                "content": None,
                                "refusal": None,
                                "reasoning": "Internal scratchpad should never be returned as content.",
                            },
                        }
                    ],
                    "usage": {
                        "prompt_tokens": 118,
                        "completion_tokens": 900,
                        "total_tokens": 1018,
                        "completion_tokens_details": {"reasoning_tokens": 900},
                    },
                },
            )
        return httpx.Response(
            200,
            json={
                "id": "gen-ok-2",
                "model": "nvidia/nemotron-3-nano-omni-30b-a3b-reasoning:free",
                "choices": [
                    {
                        "index": 0,
                        "finish_reason": "stop",
                        "message": {"role": "assistant", "content": "Valid structured answer."},
                    }
                ],
            },
        )

    provider = OpenRouterProvider(
        settings=_make_settings(tmp_path, llm_model="openrouter/free", llm_max_retries=2),
        transport=httpx.MockTransport(handler),
        sleep_fn=record_sleep,
    )
    resp = await provider.generate(LLMRequest(prompt="Plan research goal"))
    assert attempts["count"] == 2
    assert len(sleeps) == 1
    assert requested_models == ["openrouter/free", "openrouter/free"]
    assert resp.text == "Valid structured answer."
    assert resp.model == "nvidia/nemotron-3-nano-omni-30b-a3b-reasoning:free"
    assert "Internal scratchpad" not in resp.text


@pytest.mark.anyio
async def test_openrouter_empty_response_exhaustion_shared_budget_and_non_retryable_errors(
    tmp_path: Path,
) -> None:
    """Enforces shared retry ceiling across empty & 429 errors, sanitizes diagnostics, and skips retries on refusal/filter."""
    secret = "sk-or-v1-secret-must-stay-hidden"

    # 1. Mixed 429 + null content respects total budget (1 + llm_max_retries = 3 attempts max)
    exhaust_calls = {"count": 0}

    def mixed_empty_handler(_request: httpx.Request) -> httpx.Response:
        exhaust_calls["count"] += 1
        if exhaust_calls["count"] == 1:
            return httpx.Response(429, headers={"Retry-After": "0.1"})
        return httpx.Response(
            200,
            json={
                "model": "nvidia/nemotron-3.5-lightning:free",
                "choices": [
                    {
                        "finish_reason": "length",
                        "message": {
                            "role": "assistant",
                            "content": None,
                            "reasoning": f"Leaked scratchpad {secret}",
                        },
                    }
                ],
                "usage": {
                    "prompt_tokens": 118,
                    "completion_tokens": 900,
                    "total_tokens": 1018,
                    "completion_tokens_details": {"reasoning_tokens": 900},
                },
            },
        )

    provider_exhaust = OpenRouterProvider(
        settings=_make_settings(tmp_path, api_key=secret, llm_max_retries=2),
        transport=httpx.MockTransport(mixed_empty_handler),
        sleep_fn=_no_sleep,
    )
    with pytest.raises(LLMProviderError) as exc_exhaust:
        await provider_exhaust.generate(LLMRequest(prompt="Exhaust shared budget"))
    assert exhaust_calls["count"] == 3
    err_str = str(exc_exhaust.value)
    assert "OpenRouter returned empty generated text" in err_str
    assert "content is null" in err_str
    assert "finish_reason=length" in err_str
    assert "reasoning_tokens=900/900" in err_str
    assert "3 attempt(s)" in err_str
    assert secret not in err_str
    assert "Leaked scratchpad" not in err_str

    # 2. Explicit refusal -> 1 attempt only (not retried), sanitized error
    refusal_calls = {"count": 0}

    def refusal_handler(_request: httpx.Request) -> httpx.Response:
        refusal_calls["count"] += 1
        return httpx.Response(
            200,
            json={
                "choices": [
                    {
                        "finish_reason": "stop",
                        "message": {
                            "role": "assistant",
                            "content": None,
                            "refusal": f"Policy refusal with {secret}",
                        },
                    }
                ]
            },
        )

    provider_refusal = OpenRouterProvider(
        settings=_make_settings(tmp_path, api_key=secret, llm_max_retries=2),
        transport=httpx.MockTransport(refusal_handler),
        sleep_fn=_no_sleep,
    )
    with pytest.raises(LLMProviderError, match="OpenRouter refused") as exc_refusal:
        await provider_refusal.generate(LLMRequest(prompt="Refusal check"))
    assert refusal_calls["count"] == 1
    assert secret not in str(exc_refusal.value)

    # 3. content_filter finish_reason -> 1 attempt only
    filter_calls = {"count": 0}

    def filter_handler(_request: httpx.Request) -> httpx.Response:
        filter_calls["count"] += 1
        return httpx.Response(
            200,
            json={
                "choices": [
                    {
                        "finish_reason": "content_filter",
                        "message": {"role": "assistant", "content": None},
                    }
                ]
            },
        )

    provider_filter = OpenRouterProvider(
        settings=_make_settings(tmp_path, api_key=secret, llm_max_retries=2),
        transport=httpx.MockTransport(filter_handler),
        sleep_fn=_no_sleep,
    )
    with pytest.raises(LLMProviderError, match="finish_reason=content_filter"):
        await provider_filter.generate(LLMRequest(prompt="Content filter check"))
    assert filter_calls["count"] == 1

    # 4. Upstream error object inside HTTP 200 payload
    provider_embedded_err = OpenRouterProvider(
        settings=_make_settings(tmp_path, api_key=secret, llm_max_retries=2),
        transport=httpx.MockTransport(
            lambda _req: httpx.Response(
                200,
                json={"error": {"code": 502, "message": f"Upstream failed near {secret}"}},
            )
        ),
        sleep_fn=_no_sleep,
    )
    with pytest.raises(LLMProviderError, match="upstream error") as exc_200_err:
        await provider_embedded_err.generate(LLMRequest(prompt="Embedded error check"))
    assert secret not in str(exc_200_err.value)


@pytest.mark.anyio
async def test_openrouter_reasoning_effort_included_when_configured_and_omitted_when_unset(
    tmp_path: Path,
) -> None:
    """Reasoning effort is sent only when configured and normalized cleanly by Settings."""
    from pydantic import ValidationError

    sent_payloads: list[dict[str, Any]] = []

    def capture_handler(request: httpx.Request) -> httpx.Response:
        sent_payloads.append(json.loads(request.content.decode("utf-8")))
        return httpx.Response(
            200,
            json={
                "model": "openrouter/free",
                "choices": [{"finish_reason": "stop", "message": {"role": "assistant", "content": "OK"}}],
            },
        )

    # 1. Configured low reasoning effort -> included as {"effort": "low"}
    configured = OpenRouterProvider(
        settings=_make_settings(tmp_path, openrouter_reasoning_effort=" LOW "),
        transport=httpx.MockTransport(capture_handler),
        sleep_fn=_no_sleep,
    )
    await configured.generate(LLMRequest(prompt="Test with reasoning", max_tokens=1800))
    assert sent_payloads[0]["model"] == "openrouter/free"
    assert sent_payloads[0]["max_tokens"] == 1800
    assert sent_payloads[0]["reasoning"] == {"effort": "low"}

    # 2. Unset / blank reasoning effort -> omitted from request payload
    for raw_unset in (None, "", "   "):
        unset_provider = OpenRouterProvider(
            settings=_make_settings(tmp_path, openrouter_reasoning_effort=raw_unset),
            transport=httpx.MockTransport(capture_handler),
            sleep_fn=_no_sleep,
        )
        await unset_provider.generate(LLMRequest(prompt="Test without reasoning"))
        assert "reasoning" not in sent_payloads[-1]

    # 3. Invalid reasoning effort fails Settings validation cleanly
    with pytest.raises(ValidationError):
        _make_settings(tmp_path, openrouter_reasoning_effort="unsupported-level")


@pytest.mark.anyio
async def test_openrouter_unsupported_reasoning_param_retries_without_model_switch(
    tmp_path: Path,
) -> None:
    """HTTP 400 rejecting reasoning drops reasoning on retry while preserving free model & retry cap."""
    sent_payloads: list[dict[str, Any]] = []
    sleep_calls: list[float] = []

    async def record_sleep(seconds: float) -> None:
        sleep_calls.append(seconds)

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        sent_payloads.append(body)
        if len(sent_payloads) == 1:
            return httpx.Response(
                400,
                json={"error": {"code": 400, "message": "Unknown parameter: 'reasoning'"}},
            )
        return httpx.Response(
            200,
            json={
                "model": "openrouter/free",
                "choices": [
                    {"finish_reason": "stop", "message": {"role": "assistant", "content": "Recovered"}}
                ],
            },
        )

    provider = OpenRouterProvider(
        settings=_make_settings(
            tmp_path,
            llm_model="openrouter/free",
            llm_max_retries=2,
            openrouter_reasoning_effort="low",
        ),
        transport=httpx.MockTransport(handler),
        sleep_fn=record_sleep,
    )

    resp = await provider.generate(LLMRequest(prompt="Verify fallback", max_tokens=1800))
    assert resp.text == "Recovered"
    assert len(sent_payloads) == 2
    assert sent_payloads[0]["reasoning"] == {"effort": "low"}
    assert "reasoning" not in sent_payloads[1]
    assert sent_payloads[0]["model"] == "openrouter/free"
    assert sent_payloads[1]["model"] == "openrouter/free"
    assert sleep_calls == []

    # Subsequent fresh request still includes reasoning effort
    sent_payloads.clear()
    resp_next = await provider.generate(LLMRequest(prompt="Fresh call"))
    assert resp_next.text == "Recovered"
    assert sent_payloads[0]["reasoning"] == {"effort": "low"}

    # With llm_max_retries=0, bounded retry limit is respected and raises sanitized error
    limited_provider = OpenRouterProvider(
        settings=_make_settings(
            tmp_path,
            llm_model="openrouter/free",
            llm_max_retries=0,
            openrouter_reasoning_effort="low",
        ),
        transport=httpx.MockTransport(handler),
        sleep_fn=record_sleep,
    )
    sent_payloads.clear()
    with pytest.raises(LLMProviderError, match="unsupported reasoning parameter"):
        await limited_provider.generate(LLMRequest(prompt="No retries"))
    assert len(sent_payloads) == 1


@pytest.mark.anyio
async def test_openrouter_minimal_reasoning_fallback_and_output_chars_telemetry(
    tmp_path: Path,
) -> None:
    """Verify minimal reasoning effort payload, 422 fallback, and accurate output_chars telemetry."""
    sent_payloads: list[dict[str, Any]] = []
    attempt_log: list[dict[str, Any]] = []
    call_idx = {"n": 0}

    async def no_sleep(_seconds: float) -> None:
        return None

    def handler(request: httpx.Request) -> httpx.Response:
        call_idx["n"] += 1
        sent_payloads.append(json.loads(request.content.decode("utf-8")))
        if call_idx["n"] == 1:
            return httpx.Response(
                422,
                json={"error": {"code": 422, "message": "Invalid parameter: reasoning.effort minimal unsupported"}},
            )
        if call_idx["n"] == 2:
            return httpx.Response(
                200,
                json={
                    "model": "nvidia/empty-free:free",
                    "choices": [{"finish_reason": "length", "message": {"role": "assistant", "content": None}}],
                    "usage": {"prompt_tokens": 100, "completion_tokens": 2400, "total_tokens": 2500},
                },
            )
        return httpx.Response(
            200,
            json={
                "model": "qwen/recovered-free:free",
                "choices": [
                    {"finish_reason": "stop", "message": {"role": "assistant", "content": '{"ok": true}'}}
                ],
                "usage": {
                    "prompt_tokens": 100,
                    "completion_tokens": 12,
                    "total_tokens": 112,
                    "completion_tokens_details": {"reasoning_tokens": 4},
                },
            },
        )

    provider = OpenRouterProvider(
        settings=_make_settings(
            tmp_path,
            llm_model="openrouter/free",
            llm_max_retries=2,
            openrouter_reasoning_effort="minimal",
        ),
        transport=httpx.MockTransport(handler),
        sleep_fn=no_sleep,
    )

    resp = await provider.generate(
        LLMRequest(prompt="Minimal reasoning telemetry test", max_tokens=2400, metadata={"stage": "initial"}),
        attempt_history=attempt_log,
    )
    assert resp.text == '{"ok": true}'
    assert len(sent_payloads) == 3
    assert sent_payloads[0]["reasoning"] == {"effort": "minimal"}
    assert sent_payloads[0]["max_tokens"] == 2400
    assert sent_payloads[0]["model"] == "openrouter/free"
    assert "reasoning" not in sent_payloads[1]
    assert sent_payloads[1]["model"] == "openrouter/free"
    assert len(attempt_log) == 3
    assert attempt_log[0]["http_status"] == 422
    assert attempt_log[0]["output_chars"] is None
    assert attempt_log[1]["http_status"] == 200
    assert attempt_log[1]["output_chars"] == 0
    assert attempt_log[2]["http_status"] == 200
    assert attempt_log[2]["output_chars"] == len('{"ok": true}')
    assert attempt_log[2]["reasoning_tokens"] == 4



