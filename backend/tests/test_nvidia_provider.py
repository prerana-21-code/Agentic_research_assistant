"""Offline unit tests for the NVIDIA NIM provider (no live API calls)."""

import json
import logging
from pathlib import Path
from typing import Any

import httpx
import pytest

from app.core.config import Settings
from app.core.exceptions import LLMConfigurationError, LLMProviderError
from app.llm.providers.nvidia_provider import NvidiaProvider
from app.schemas.llm import LLMRequest

_DUMMY_KEY = "nvapi-unit-test-secret-0001"
_MODEL = "nvidia/nemotron-3.5-super-vl-120b-a12b"
_ENDPOINT = "https://integrate.api.nvidia.com/v1/chat/completions"


def _make_settings(
    tmp_path: Path,
    *,
    api_key: str | None = _DUMMY_KEY,
    llm_max_retries: int = 2,
    nvidia_model: str = _MODEL,
    nvidia_temperature: float = 1.0,
    nvidia_top_p: float = 0.95,
    nvidia_timeout_seconds: float = 30.0,
    nvidia_enable_thinking: bool = False,
    llm_model: str = "mock-research-llm",
) -> Settings:
    """Create isolated offline Settings without reading backend/.env."""
    return Settings(
        _env_file=None,
        data_dir=tmp_path / "data",
        llm_provider="mock",
        llm_model=llm_model,
        llm_max_tokens=1024,
        llm_max_retries=llm_max_retries,
        nvidia_api_key=api_key,  # type: ignore[arg-type]
        nvidia_model=nvidia_model,
        nvidia_temperature=nvidia_temperature,
        nvidia_top_p=nvidia_top_p,
        nvidia_timeout_seconds=nvidia_timeout_seconds,
        nvidia_enable_thinking=nvidia_enable_thinking,
    )


class _SleepRecorder:
    def __init__(self) -> None:
        self.delays: list[float] = []

    async def __call__(self, seconds: float) -> None:
        self.delays.append(seconds)


def _success_body(
    *,
    content: str = '{"summary": "ok"}',
    finish_reason: str = "stop",
    reasoning_tokens: int | None = 0,
    completion_tokens: int = 120,
) -> dict[str, Any]:
    usage: dict[str, Any] = {
        "prompt_tokens": 500,
        "completion_tokens": completion_tokens,
        "total_tokens": 500 + completion_tokens,
    }
    if reasoning_tokens is not None:
        usage["completion_tokens_details"] = {"reasoning_tokens": reasoning_tokens}
    return {
        "id": "chatcmpl-unit-1",
        "model": "private/nvidia/nemotron-3.5-super-120b-a12b",
        "choices": [
            {
                "finish_reason": finish_reason,
                "message": {"role": "assistant", "content": content},
            }
        ],
        "usage": usage,
    }


@pytest.mark.anyio
async def test_success_payload_headers_model_and_usage(tmp_path: Path) -> None:
    """Request body, headers, model selection, response parsing and usage are exactly as validated."""
    captured: dict[str, Any] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["url"] = str(request.url)
        captured["method"] = request.method
        captured["headers"] = {k.lower(): v for k, v in request.headers.items()}
        captured["body"] = json.loads(request.content.decode("utf-8"))
        return httpx.Response(200, json=_success_body(reasoning_tokens=12))

    provider = NvidiaProvider(
        settings=_make_settings(tmp_path),
        transport=httpx.MockTransport(handler),
        sleep_fn=_SleepRecorder(),
    )

    assert provider.provider_name == "nvidia"
    assert provider.default_model == _MODEL

    response = await provider.generate(
        LLMRequest(
            system_instruction="You are concise.",
            prompt="Summarize RRF.",
            max_tokens=777,
            metadata={"stage": "initial"},
        )
    )

    # Endpoint and headers
    assert captured["url"] == _ENDPOINT
    assert captured["method"] == "POST"
    assert captured["headers"]["authorization"] == f"Bearer {_DUMMY_KEY}"
    assert captured["headers"]["content-type"] == "application/json"
    assert "http-referer" not in captured["headers"]
    assert "x-openrouter-title" not in captured["headers"]

    # Exact body contract
    body = captured["body"]
    assert set(body) == {
        "model",
        "messages",
        "stream",
        "temperature",
        "top_p",
        "max_tokens",
        "chat_template_kwargs",
    }
    assert body["model"] == _MODEL
    assert body["stream"] is False
    assert body["temperature"] == 1.0
    assert body["top_p"] == 0.95
    assert body["max_tokens"] == 777
    assert body["chat_template_kwargs"] == {"enable_thinking": False}
    assert "reasoning" not in body
    assert "reasoning_effort" not in body
    assert [m["role"] for m in body["messages"]] == ["system", "user"]

    # Response mapping
    assert response.text == '{"summary": "ok"}'
    assert response.provider == "nvidia"
    assert response.model == "private/nvidia/nemotron-3.5-super-120b-a12b"
    assert response.is_mock is False
    assert response.finish_reason == "stop"
    assert response.usage is not None
    assert response.usage.prompt_tokens == 500
    assert response.usage.completion_tokens == 120
    assert response.usage.total_tokens == 620
    assert response.usage.reasoning_tokens == 12
    assert response.request_metadata["requested_model"] == _MODEL
    assert response.request_metadata["temperature"] == 1.0
    assert response.request_metadata["max_tokens"] == 777
    assert response.request_metadata["http_attempts"] == 1
    assert response.request_metadata["chat_template_enable_thinking"] is False
    assert _DUMMY_KEY not in response.model_dump_json()


@pytest.mark.anyio
async def test_model_selection_temperature_and_thinking_configuration(tmp_path: Path) -> None:
    """Configured model/temperature/top_p/thinking are used; llm_model is ignored."""
    captured: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        captured.append(json.loads(request.content.decode("utf-8")))
        return httpx.Response(200, json=_success_body())

    settings = _make_settings(
        tmp_path,
        nvidia_model="nvidia/custom-model",
        nvidia_temperature=0.7,
        nvidia_top_p=0.8,
        nvidia_enable_thinking=True,
        llm_model="openrouter/free",
    )
    provider = NvidiaProvider(
        settings=settings,
        transport=httpx.MockTransport(handler),
        sleep_fn=_SleepRecorder(),
    )

    assert provider.default_model == "nvidia/custom-model"

    await provider.generate(LLMRequest(prompt="one"))
    await provider.generate(LLMRequest(prompt="two", temperature=0.1))
    override_provider = NvidiaProvider(
        settings=settings,
        default_model="nvidia/ctor-override",
        transport=httpx.MockTransport(handler),
        sleep_fn=_SleepRecorder(),
    )
    await override_provider.generate(LLMRequest(prompt="three"))

    assert captured[0]["model"] == "nvidia/custom-model"
    assert captured[0]["temperature"] == 0.7
    assert captured[0]["top_p"] == 0.8
    assert captured[0]["chat_template_kwargs"] == {"enable_thinking": True}
    assert captured[1]["temperature"] == 0.1
    assert captured[2]["model"] == "nvidia/ctor-override"


def test_missing_or_blank_key_raises_without_http(tmp_path: Path) -> None:
    """A missing or whitespace key fails locally with a clear configuration error."""
    calls = {"n": 0}

    def handler(_request: httpx.Request) -> httpx.Response:
        calls["n"] += 1
        return httpx.Response(200, json=_success_body())

    for bad_key in (None, "", "   "):
        with pytest.raises(LLMConfigurationError, match="NVIDIA_API_KEY"):
            NvidiaProvider(
                settings=_make_settings(tmp_path, api_key=bad_key),
                transport=httpx.MockTransport(handler),
            )
    assert calls["n"] == 0


@pytest.mark.anyio
@pytest.mark.parametrize(
    ("status", "expected_status"),
    [(400, 502), (401, 401), (403, 403), (404, 503), (422, 502)],
)
async def test_non_retryable_http_errors(
    tmp_path: Path,
    status: int,
    expected_status: int,
) -> None:
    """Authentication, invalid-request and model-not-found errors are not retried."""
    calls = {"n": 0}
    sleep = _SleepRecorder()

    def handler(_request: httpx.Request) -> httpx.Response:
        calls["n"] += 1
        return httpx.Response(status, json={"error": {"message": "upstream failure"}})

    provider = NvidiaProvider(
        settings=_make_settings(tmp_path, llm_max_retries=2),
        transport=httpx.MockTransport(handler),
        sleep_fn=sleep,
    )

    with pytest.raises(LLMProviderError) as exc_info:
        await provider.generate(LLMRequest(prompt="fail"))

    assert calls["n"] == 1
    assert sleep.delays == []
    assert exc_info.value.status_code == expected_status
    assert exc_info.value.provider == "nvidia"
    assert exc_info.value.upstream_status == status
    assert len(exc_info.value.attempts) == 1


@pytest.mark.anyio
async def test_retry_after_on_429_then_success(tmp_path: Path) -> None:
    """A 429 response honours Retry-After and then succeeds within the retry budget."""
    calls = {"n": 0}
    sleep = _SleepRecorder()

    def handler(_request: httpx.Request) -> httpx.Response:
        calls["n"] += 1
        if calls["n"] == 1:
            return httpx.Response(
                429, headers={"Retry-After": "1"}, json={"error": {"message": "slow down"}}
            )
        return httpx.Response(200, json=_success_body())

    provider = NvidiaProvider(
        settings=_make_settings(tmp_path, llm_max_retries=2),
        transport=httpx.MockTransport(handler),
        sleep_fn=sleep,
    )

    response = await provider.generate(LLMRequest(prompt="retry me"))

    assert calls["n"] == 2
    assert sleep.delays == [1.0]
    assert response.finish_reason == "stop"


@pytest.mark.anyio
async def test_retry_limit_on_5xx(tmp_path: Path) -> None:
    """Repeated 503 responses stop after llm_max_retries and raise a 502."""
    calls = {"n": 0}
    sleep = _SleepRecorder()

    def handler(_request: httpx.Request) -> httpx.Response:
        calls["n"] += 1
        return httpx.Response(503, json={"error": {"message": "busy"}})

    provider = NvidiaProvider(
        settings=_make_settings(tmp_path, llm_max_retries=2),
        transport=httpx.MockTransport(handler),
        sleep_fn=sleep,
    )

    with pytest.raises(LLMProviderError) as exc_info:
        await provider.generate(LLMRequest(prompt="busy"))

    assert calls["n"] == 3
    assert len(sleep.delays) == 2
    assert exc_info.value.status_code == 502
    assert exc_info.value.upstream_status == 503
    assert len(exc_info.value.attempts) == 3
    assert {a["http_status"] for a in exc_info.value.attempts} == {503}


@pytest.mark.anyio
async def test_max_retries_zero_makes_one_call(tmp_path: Path) -> None:
    """With llm_max_retries=0 a transient failure is attempted exactly once."""
    calls = {"n": 0}
    sleep = _SleepRecorder()

    def handler(_request: httpx.Request) -> httpx.Response:
        calls["n"] += 1
        return httpx.Response(500, json={"error": {"message": "boom"}})

    provider = NvidiaProvider(
        settings=_make_settings(tmp_path, llm_max_retries=0),
        transport=httpx.MockTransport(handler),
        sleep_fn=sleep,
    )

    with pytest.raises(LLMProviderError):
        await provider.generate(LLMRequest(prompt="boom"))

    assert calls["n"] == 1
    assert sleep.delays == []


@pytest.mark.anyio
async def test_timeout_and_transport_errors(tmp_path: Path) -> None:
    """Timeouts map to 504 and transport failures to 502 after bounded retries."""
    timeout_calls = {"n": 0}

    def timeout_handler(request: httpx.Request) -> httpx.Response:
        timeout_calls["n"] += 1
        raise httpx.ConnectTimeout("timed out", request=request)

    timeout_provider = NvidiaProvider(
        settings=_make_settings(tmp_path, llm_max_retries=1),
        transport=httpx.MockTransport(timeout_handler),
        sleep_fn=_SleepRecorder(),
    )
    with pytest.raises(LLMProviderError) as timeout_exc:
        await timeout_provider.generate(LLMRequest(prompt="timeout"))
    assert timeout_calls["n"] == 2
    assert timeout_exc.value.status_code == 504
    assert timeout_exc.value.attempts[0]["http_status"] is None
    assert "timed out" in (timeout_exc.value.attempts[0]["error_detail"] or "")

    transport_calls = {"n": 0}

    def transport_handler(request: httpx.Request) -> httpx.Response:
        transport_calls["n"] += 1
        raise httpx.ConnectError("connection refused", request=request)

    transport_provider = NvidiaProvider(
        settings=_make_settings(tmp_path, llm_max_retries=1),
        transport=httpx.MockTransport(transport_handler),
        sleep_fn=_SleepRecorder(),
    )
    with pytest.raises(LLMProviderError) as transport_exc:
        await transport_provider.generate(LLMRequest(prompt="refused"))
    assert transport_calls["n"] == 2
    assert transport_exc.value.status_code == 502
    assert "network" in transport_exc.value.message.lower()


@pytest.mark.anyio
async def test_empty_content_is_retried_then_fails_clearly(tmp_path: Path) -> None:
    """Empty visible content is retried and finally fails with a reasoning-aware detail."""
    calls = {"n": 0}
    sleep = _SleepRecorder()

    def handler(_request: httpx.Request) -> httpx.Response:
        calls["n"] += 1
        return httpx.Response(
            200,
            json=_success_body(
                content="   ",
                finish_reason="length",
                reasoning_tokens=4096,
                completion_tokens=4096,
            ),
        )

    provider = NvidiaProvider(
        settings=_make_settings(tmp_path, llm_max_retries=1),
        transport=httpx.MockTransport(handler),
        sleep_fn=sleep,
    )

    with pytest.raises(LLMProviderError) as exc_info:
        await provider.generate(LLMRequest(prompt="empty"))

    assert calls["n"] == 2
    assert len(sleep.delays) == 1
    message = exc_info.value.message
    assert "empty generated text" in message
    assert "finish_reason=length" in message
    assert "reasoning_tokens=4096/4096" in message
    assert exc_info.value.status_code == 502
    assert exc_info.value.upstream_status == 200
    assert exc_info.value.usage is not None
    assert exc_info.value.usage["reasoning_tokens"] == 8192


@pytest.mark.anyio
async def test_empty_content_then_success(tmp_path: Path) -> None:
    """One empty response followed by a valid answer returns the valid answer."""
    calls = {"n": 0}

    def handler(_request: httpx.Request) -> httpx.Response:
        calls["n"] += 1
        if calls["n"] == 1:
            return httpx.Response(200, json=_success_body(content=None))
        return httpx.Response(200, json=_success_body())

    provider = NvidiaProvider(
        settings=_make_settings(tmp_path, llm_max_retries=2),
        transport=httpx.MockTransport(handler),
        sleep_fn=_SleepRecorder(),
    )

    response = await provider.generate(LLMRequest(prompt="second time"))

    assert calls["n"] == 2
    assert response.text == '{"summary": "ok"}'
    assert response.request_metadata["http_attempts"] == 2


@pytest.mark.anyio
@pytest.mark.parametrize(
    "body",
    [
        {"model": _MODEL, "choices": []},
        {"model": _MODEL, "choices": [{"message": {"role": "assistant"}}]},
        {"model": _MODEL, "choices": [{"message": {"role": "assistant", "content": ["x"]}}]},
        {"model": _MODEL, "error": {"message": "bad request shape"}},
        ["not", "an", "object"],
    ],
)
async def test_malformed_response_payloads(tmp_path: Path, body: Any) -> None:
    """Malformed JSON payloads are rejected with a sanitized 502."""
    def handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json=body)

    provider = NvidiaProvider(
        settings=_make_settings(tmp_path),
        transport=httpx.MockTransport(handler),
        sleep_fn=_SleepRecorder(),
    )

    with pytest.raises(LLMProviderError) as exc_info:
        await provider.generate(LLMRequest(prompt="malformed"))

    assert exc_info.value.status_code == 502
    assert exc_info.value.provider == "nvidia"


@pytest.mark.anyio
async def test_non_json_response_and_refusal_are_rejected(tmp_path: Path) -> None:
    """Non-JSON bodies and explicit refusals fail safely."""
    def text_handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, text="<html>gateway</html>")

    provider = NvidiaProvider(
        settings=_make_settings(tmp_path),
        transport=httpx.MockTransport(text_handler),
        sleep_fn=_SleepRecorder(),
    )
    with pytest.raises(LLMProviderError, match="invalid JSON payload"):
        await provider.generate(LLMRequest(prompt="html"))

    def refusal_handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "model": _MODEL,
                "choices": [
                    {
                        "finish_reason": "stop",
                        "message": {"role": "assistant", "content": "", "refusal": "I cannot."},
                    }
                ],
            },
        )

    refusal_provider = NvidiaProvider(
        settings=_make_settings(tmp_path),
        transport=httpx.MockTransport(refusal_handler),
        sleep_fn=_SleepRecorder(),
    )
    with pytest.raises(LLMProviderError, match="refused to generate content"):
        await refusal_provider.generate(LLMRequest(prompt="refuse"))


@pytest.mark.anyio
async def test_deadline_expired_before_request(tmp_path: Path) -> None:
    """An already-expired deadline raises 504 before any HTTP call."""
    import time

    calls = {"n": 0}

    def handler(_request: httpx.Request) -> httpx.Response:
        calls["n"] += 1
        return httpx.Response(200, json=_success_body())

    provider = NvidiaProvider(
        settings=_make_settings(tmp_path),
        transport=httpx.MockTransport(handler),
        sleep_fn=_SleepRecorder(),
    )

    with pytest.raises(LLMProviderError) as exc_info:
        await provider.generate(
            LLMRequest(prompt="late"),
            deadline_monotonic=time.monotonic() - 1.0,
        )

    assert calls["n"] == 0
    assert exc_info.value.status_code == 504
    assert "deadline" in exc_info.value.message.lower()


@pytest.mark.anyio
async def test_deadline_blocks_retry_sleep(tmp_path: Path) -> None:
    """A backoff that would cross the deadline stops retrying instead of sleeping."""
    import time

    calls = {"n": 0}
    sleep = _SleepRecorder()

    def handler(_request: httpx.Request) -> httpx.Response:
        calls["n"] += 1
        return httpx.Response(503, json={"error": {"message": "busy"}})

    provider = NvidiaProvider(
        settings=_make_settings(tmp_path, llm_max_retries=2),
        transport=httpx.MockTransport(handler),
        sleep_fn=sleep,
    )

    with pytest.raises(LLMProviderError) as exc_info:
        await provider.generate(
            LLMRequest(prompt="deadline"),
            deadline_monotonic=time.monotonic() + 0.05,
        )

    assert calls["n"] == 1
    assert sleep.delays == []
    assert exc_info.value.status_code == 504


@pytest.mark.anyio
async def test_secret_is_redacted_from_errors_and_logs(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """An upstream error that echoes the key never exposes it in exceptions or logs."""
    caplog.set_level(logging.DEBUG)

    def handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "error": {
                    "message": f"Invalid credentials Bearer {_DUMMY_KEY} for key {_DUMMY_KEY}"
                }
            },
        )

    provider = NvidiaProvider(
        settings=_make_settings(tmp_path),
        transport=httpx.MockTransport(handler),
        sleep_fn=_SleepRecorder(),
    )

    with pytest.raises(LLMProviderError) as exc_info:
        await provider.generate(LLMRequest(prompt="leak check"))

    assert _DUMMY_KEY not in exc_info.value.message
    assert "[REDACTED]" in exc_info.value.message
    assert exc_info.value.status_code == 502
    assert _DUMMY_KEY not in str(exc_info.value.attempts)
    assert _DUMMY_KEY not in caplog.text

    # Authentication failures never echo upstream text at all.
    def auth_handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            401,
            json={"error": {"message": f"Invalid Bearer {_DUMMY_KEY}"}},
        )

    auth_provider = NvidiaProvider(
        settings=_make_settings(tmp_path),
        transport=httpx.MockTransport(auth_handler),
        sleep_fn=_SleepRecorder(),
    )
    with pytest.raises(LLMProviderError) as auth_exc:
        await auth_provider.generate(LLMRequest(prompt="auth leak check"))
    assert auth_exc.value.status_code == 401
    assert _DUMMY_KEY not in auth_exc.value.message
    assert _DUMMY_KEY not in str(auth_exc.value.attempts)
    assert _DUMMY_KEY not in caplog.text


@pytest.mark.anyio
async def test_attempt_history_matches_generator_contract(tmp_path: Path) -> None:
    """attempt_history is filled with sanitized per-attempt telemetry and phase labels."""
    calls = {"n": 0}

    def handler(_request: httpx.Request) -> httpx.Response:
        calls["n"] += 1
        if calls["n"] == 1:
            return httpx.Response(503, json={"error": {"message": "busy"}})
        return httpx.Response(200, json=_success_body())

    provider = NvidiaProvider(
        settings=_make_settings(tmp_path, llm_max_retries=2),
        transport=httpx.MockTransport(handler),
        sleep_fn=_SleepRecorder(),
    )

    history: list[dict[str, Any]] = []
    response = await provider.generate(
        LLMRequest(prompt="history", metadata={"stage": "repair"}),
        attempt_history=history,
    )

    assert response.finish_reason == "stop"
    assert len(history) == 2
    assert [entry["attempt"] for entry in history] == [1, 2]
    assert {entry["phase"] for entry in history} == {"repair"}
    assert history[0]["http_status"] == 503
    assert history[0]["error_detail"]
    assert history[1]["http_status"] == 200
    assert history[1]["output_chars"] == len('{"summary": "ok"}')
    assert history[1]["reasoning_tokens"] == 0
    assert _DUMMY_KEY not in json.dumps(history)
