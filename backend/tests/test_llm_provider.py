"""Unit tests for Module 8 Phase 1: LLM abstraction, schemas, MockProvider, factory, and config."""

from pathlib import Path

from fastapi import Request
import pytest
from pydantic import SecretStr, ValidationError

from app.api.deps import get_llm_provider
from app.core.config import Settings
from app.core.exceptions import LLMConfigurationError, LLMProviderError
from app.llm import (
    ACTIVE_LLM_PROVIDERS,
    BaseLLMProvider,
    MockProvider,
    NvidiaProvider,
    OpenRouterProvider,
    create_llm_provider,
)
from app.main import create_app
from app.schemas.llm import LLMMessage, LLMRequest, LLMResponse, LLMUsage


def test_base_llm_provider_interface_contract() -> None:
    """BaseLLMProvider is abstract and cannot be instantiated directly."""
    assert ACTIVE_LLM_PROVIDERS == ("mock", "nvidia", "openrouter")

    with pytest.raises(TypeError):
        BaseLLMProvider()  # type: ignore[abstract]

    assert issubclass(MockProvider, BaseLLMProvider)
    assert issubclass(OpenRouterProvider, BaseLLMProvider)


def test_llm_request_valid_variants_and_normalization() -> None:
    """LLMRequest supports prompt or messages with optional system instruction and overrides."""
    req_prompt = LLMRequest(
        system_instruction="  Cite retrieved chunks precisely.  ",
        prompt="  Summarize attention mechanisms. ",
        model="  mock-custom-model  ",
        temperature=0.5,
        max_tokens=512,
        metadata={"project_id": 1, "stage": "phase1"},
    )
    assert req_prompt.system_instruction == "Cite retrieved chunks precisely."
    assert req_prompt.prompt == "Summarize attention mechanisms."
    assert req_prompt.model == "mock-custom-model"
    assert [m.role for m in req_prompt.to_messages()] == ["system", "user"]

    req_messages = LLMRequest(
        system_instruction="   ",
        messages=[
            LLMMessage(role="user", content="What is RRF?"),
            LLMMessage(role="assistant", content="Reciprocal Rank Fusion."),
            LLMMessage(role="user", content="Give its formula."),
        ],
    )
    assert req_messages.system_instruction is None
    assert [m.role for m in req_messages.to_messages()] == ["user", "assistant", "user"]


def test_llm_request_rejects_invalid_and_secret_inputs() -> None:
    """Rejects missing prompts, ambiguous inputs, out-of-range args, bools, and secret fields."""
    # Neither prompt nor messages
    with pytest.raises(ValidationError):
        LLMRequest()
    # Both prompt and messages
    with pytest.raises(ValidationError):
        LLMRequest(prompt="hello", messages=[LLMMessage(role="user", content="hi")])
    # Empty messages list or whitespace prompt/message
    with pytest.raises(ValidationError):
        LLMRequest(messages=[])
    with pytest.raises(ValidationError):
        LLMRequest(prompt="   ")
    with pytest.raises(ValidationError):
        LLMMessage(role="user", content="   ")
    with pytest.raises(ValidationError):
        LLMRequest(prompt="ok", model="   ")

    # Temperature and max_tokens bounds + bool / NaN rejection
    for bad_temp in (-0.1, 2.5, float("nan"), True):
        with pytest.raises(ValidationError):
            LLMRequest(prompt="ok", temperature=bad_temp)  # type: ignore[arg-type]

    for bad_tokens in (0, -5, 40000, True):
        with pytest.raises(ValidationError):
            LLMRequest(prompt="ok", max_tokens=bad_tokens)  # type: ignore[arg-type]

    # Secret keys forbidden in extra fields and metadata dicts
    with pytest.raises(ValidationError):
        LLMRequest(prompt="ok", api_key="secret")  # type: ignore[call-arg]
    with pytest.raises(ValidationError):
        LLMRequest(prompt="ok", metadata={"openrouter_api_key": "sk-123"})
    with pytest.raises(ValidationError):
        LLMResponse(
            text="hi",
            provider="mock",
            model="m",
            is_mock=True,
            request_metadata={"authorization": "Bearer abc"},
        )


@pytest.mark.anyio
async def test_mock_provider_deterministic_success_empty_and_failure(tmp_path: Path) -> None:
    """MockProvider generates clearly tagged mock responses, empty outputs, and failures offline."""
    settings = Settings(_env_file=None, data_dir=tmp_path / "data")
    provider = MockProvider(settings=settings)

    req = LLMRequest(
        system_instruction="Be concise.",
        prompt="Explain BM25 + dense fusion.",
        metadata={"project_id": 7},
    )
    resp1 = await provider.generate(req)
    resp2 = await provider.generate(req)

    assert resp1.provider == "mock"
    assert resp1.model == settings.llm_model
    assert resp1.is_mock is True
    assert resp1.finish_reason == "mock_stop"
    assert resp1.text == resp2.text
    assert resp1.text.startswith("[MOCK |")
    assert isinstance(resp1.usage, LLMUsage)
    assert resp1.usage.total_tokens == resp1.usage.prompt_tokens + resp1.usage.completion_tokens
    assert resp1.request_metadata["project_id"] == 7
    assert resp1.request_metadata["mock_mode"] is True
    assert len(provider.calls) == 2

    # Empty response via simulate_empty and explicit response_text=""
    empty_sim = await MockProvider(settings=settings, simulate_empty=True).generate(req)
    assert empty_sim.text == ""
    assert empty_sim.finish_reason == "empty"
    assert empty_sim.is_mock is True
    assert empty_sim.usage is not None and empty_sim.usage.completion_tokens == 0

    empty_custom = await MockProvider(settings=settings, response_text="").generate(req)
    assert empty_custom.text == ""
    assert empty_custom.finish_reason == "empty"

    # Simulated failure
    failing = MockProvider(settings=settings, fail_with=RuntimeError("simulated 504 timeout"))
    with pytest.raises(LLMProviderError, match="simulated 504 timeout"):
        await failing.generate(req)

    # Non-LLMRequest passed directly
    with pytest.raises(LLMProviderError, match="Expected an LLMRequest"):
        await provider.generate({"prompt": "raw dict"})  # type: ignore[arg-type]


def test_provider_factory_selection_and_rejection(tmp_path: Path) -> None:
    """Factory returns MockProvider for 'mock' and rejects 'openrouter' and unknown providers."""
    settings = Settings(_env_file=None, data_dir=tmp_path / "data", llm_provider="mock")
    provider = create_llm_provider(settings=settings)
    assert isinstance(provider, MockProvider)
    assert provider.provider_name == "mock"

    case_insensitive = create_llm_provider(settings=settings, provider_name="  MOCK  ")
    assert isinstance(case_insensitive, MockProvider)

    # OpenRouter requires OPENROUTER_API_KEY when selected via factory
    or_settings = Settings(_env_file=None, data_dir=tmp_path / "data", llm_provider="openrouter")
    with pytest.raises(LLMConfigurationError, match="OPENROUTER_API_KEY"):
        create_llm_provider(settings=or_settings)

    keyed_settings = Settings(
        _env_file=None,
        data_dir=tmp_path / "data",
        llm_provider="openrouter",
        openrouter_api_key="sk-or-test-key",  # type: ignore[arg-type]
    )
    assert isinstance(create_llm_provider(settings=keyed_settings), OpenRouterProvider)

    for bad_provider in ("openai", "gemini", "unknown", ""):
        with pytest.raises(LLMConfigurationError, match="Unsupported LLM provider"):
            create_llm_provider(settings=settings, provider_name=bad_provider)


def test_provider_factory_registers_nvidia_without_fallback(tmp_path: Path) -> None:
    """NVIDIA is selectable with a key only, and mock/openrouter behaviour is unchanged."""
    assert ACTIVE_LLM_PROVIDERS == ("mock", "nvidia", "openrouter")

    # 1. NVIDIA without a key fails fast and never falls back to another provider.
    no_key = Settings(_env_file=None, data_dir=tmp_path / "data", llm_provider="nvidia")
    assert no_key.nvidia_api_key is None
    with pytest.raises(LLMConfigurationError, match="NVIDIA_API_KEY"):
        create_llm_provider(settings=no_key)

    blank_key = Settings(
        _env_file=None,
        data_dir=tmp_path / "data",
        llm_provider="nvidia",
        nvidia_api_key="   ",  # type: ignore[arg-type]
    )
    with pytest.raises(LLMConfigurationError, match="NVIDIA_API_KEY"):
        create_llm_provider(settings=blank_key)

    # 2. NVIDIA with a valid key returns NvidiaProvider, selected via settings or override.
    keyed = Settings(
        _env_file=None,
        data_dir=tmp_path / "data",
        llm_provider="nvidia",
        nvidia_api_key="nvapi-factory-test-key-0001",  # type: ignore[arg-type]
    )
    provider = create_llm_provider(settings=keyed)
    assert isinstance(provider, NvidiaProvider)
    assert provider.provider_name == "nvidia"
    assert provider.default_model == "nvidia/nemotron-3.5-super-vl-120b-a12b"
    assert isinstance(create_llm_provider(settings=keyed, provider_name="nvidia"), NvidiaProvider)

    # 3. Case and whitespace normalization follows existing conventions.
    for variant in ("  NVIDIA  ", "Nvidia", "nVidia"):
        normalized = create_llm_provider(settings=keyed, provider_name=variant)
        assert isinstance(normalized, NvidiaProvider)

    # 4. Mock selection is unchanged and needs no key.
    mock_settings = Settings(_env_file=None, data_dir=tmp_path / "data", llm_provider="mock")
    assert isinstance(create_llm_provider(settings=mock_settings), MockProvider)
    assert isinstance(
        create_llm_provider(settings=mock_settings, provider_name="  MOCK  "), MockProvider
    )

    # 5. OpenRouter selection is unchanged: key required, then OpenRouterProvider.
    or_settings = Settings(
        _env_file=None, data_dir=tmp_path / "data", llm_provider="openrouter"
    )
    with pytest.raises(LLMConfigurationError, match="OPENROUTER_API_KEY"):
        create_llm_provider(settings=or_settings)

    or_keyed = Settings(
        _env_file=None,
        data_dir=tmp_path / "data",
        llm_provider="openrouter",
        openrouter_api_key="sk-or-v1-factory-test-key",  # type: ignore[arg-type]
    )
    or_provider = create_llm_provider(settings=or_keyed)
    assert isinstance(or_provider, OpenRouterProvider)
    assert or_provider.provider_name == "openrouter"

    # 6. Unknown providers are still rejected with the three supported names listed.
    with pytest.raises(LLMConfigurationError, match="Supported providers") as exc_info:
        create_llm_provider(settings=keyed, provider_name="anthropic")
    assert "nvidia" in str(exc_info.value)
    assert "openrouter" in str(exc_info.value)
    assert "mock" in str(exc_info.value)


@pytest.mark.anyio
async def test_configuration_defaults_di_and_secret_protection(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Defaults keep mock active, FastAPI DI resolves MockProvider, and API keys never serialize."""
    # Verify code defaults cleanly without reading developer backend/.env overrides.
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    monkeypatch.delenv("LLM_PROVIDER", raising=False)
    monkeypatch.delenv("LLM_MODEL", raising=False)

    clean_defaults = Settings(_env_file=None, data_dir=tmp_path / "data")
    assert clean_defaults.llm_provider == "mock"
    assert clean_defaults.llm_model == "mock-research-llm"
    assert clean_defaults.llm_temperature == 0.2
    assert clean_defaults.llm_max_tokens == 1024
    assert clean_defaults.llm_timeout_seconds == 60.0
    assert clean_defaults.openrouter_api_key is None

    # Active workspace settings resolve a valid configured provider without crashing.
    active_settings = Settings(data_dir=tmp_path / "data")
    assert active_settings.llm_provider in ACTIVE_LLM_PROVIDERS

    # Dummy secret must never leak via repr(), str(), or generated LLMResponse JSON.
    dummy_secret = "sk-or-v1-test-dummy-secret-98765"
    secret_settings = Settings(
        _env_file=None,
        data_dir=tmp_path / "data",
        llm_provider="mock",
        openrouter_api_key=dummy_secret,  # type: ignore[arg-type]
    )
    assert secret_settings.openrouter_api_key is not None
    assert dummy_secret not in repr(secret_settings)
    assert dummy_secret not in str(secret_settings)

    provider = create_llm_provider(settings=secret_settings)
    response = await provider.generate(LLMRequest(prompt="Test response secret hygiene."))
    serialized = response.model_dump_json()
    assert dummy_secret not in serialized
    assert response.is_mock is True

    # Blank OPENROUTER_API_KEY normalizes to None cleanly.
    blank_secret = Settings(
        _env_file=None,
        data_dir=tmp_path / "data",
        openrouter_api_key="   ",  # type: ignore[arg-type]
    )
    assert blank_secret.openrouter_api_key is None

    # Verify FastAPI dependency helper returns configured MockProvider without touching DB/network.
    app = create_app(settings_override=clean_defaults)
    assert app.state.settings.llm_provider == "mock"
    di_provider = get_llm_provider(settings=clean_defaults)
    assert isinstance(di_provider, MockProvider)
    assert isinstance(Request, type)


def test_nvidia_configuration_defaults_and_secret_handling(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """NVIDIA settings have safe defaults, blank keys become None, and the key never leaks."""
    for env_name in (
        "NVIDIA_API_KEY",
        "NVIDIA_BASE_URL",
        "NVIDIA_MODEL",
        "NVIDIA_TEMPERATURE",
        "NVIDIA_TOP_P",
        "NVIDIA_TIMEOUT_SECONDS",
        "NVIDIA_ENABLE_THINKING",
    ):
        monkeypatch.delenv(env_name, raising=False)

    defaults = Settings(_env_file=None, data_dir=tmp_path / "data")

    # 1. NVIDIA defaults match the validated benchmark configuration.
    assert defaults.nvidia_api_key is None
    assert defaults.nvidia_base_url == "https://integrate.api.nvidia.com/v1"
    assert defaults.nvidia_model == "nvidia/nemotron-3.5-super-vl-120b-a12b"
    assert defaults.nvidia_temperature == 1.0
    assert defaults.nvidia_top_p == 0.95
    assert defaults.nvidia_timeout_seconds == 120.0
    assert defaults.nvidia_enable_thinking is False

    # 2. Existing provider defaults stay unchanged (NVIDIA is not the code default).
    assert defaults.llm_provider == "mock"
    assert defaults.llm_model == "mock-research-llm"
    assert defaults.llm_temperature == 0.2
    assert defaults.llm_max_tokens == 1024
    assert defaults.llm_timeout_seconds == 60.0
    assert defaults.llm_max_retries == 2
    assert defaults.openrouter_api_key is None
    assert defaults.openrouter_base_url == "https://openrouter.ai/api/v1/chat/completions"
    assert defaults.openrouter_reasoning_effort is None

    # 3. Blank NVIDIA_API_KEY normalizes to None (empty_str_to_none pattern).
    for blank in ("", "   ", "\n\t"):
        blank_settings = Settings(
            _env_file=None,
            data_dir=tmp_path / "data",
            nvidia_api_key=blank,  # type: ignore[arg-type]
        )
        assert blank_settings.nvidia_api_key is None

    # 4. A real value is stored as SecretStr and never exposed in repr/str/JSON.
    dummy_key = "nvapi-test-dummy-secret-12345"
    keyed = Settings(
        _env_file=None,
        data_dir=tmp_path / "data",
        nvidia_api_key=dummy_key,  # type: ignore[arg-type]
    )
    assert isinstance(keyed.nvidia_api_key, SecretStr)
    assert keyed.nvidia_api_key is not None
    assert keyed.nvidia_api_key.get_secret_value() == dummy_key
    assert dummy_key not in repr(keyed)
    assert dummy_key not in str(keyed)
    assert dummy_key not in keyed.model_dump_json()
    assert "**********" in keyed.model_dump_json()

    # 5. Explicit NVIDIA overrides are accepted and validated.
    custom = Settings(
        _env_file=None,
        data_dir=tmp_path / "data",
        nvidia_temperature=0.3,
        nvidia_top_p=0.8,
        nvidia_timeout_seconds=45.0,
        nvidia_enable_thinking=True,
    )
    assert custom.nvidia_temperature == 0.3
    assert custom.nvidia_top_p == 0.8
    assert custom.nvidia_timeout_seconds == 45.0
    assert custom.nvidia_enable_thinking is True

    # 6. Boundary values are rejected by field validation.
    with pytest.raises(ValidationError):
        Settings(_env_file=None, data_dir=tmp_path / "data", nvidia_top_p=1.5)
    with pytest.raises(ValidationError):
        Settings(_env_file=None, data_dir=tmp_path / "data", nvidia_temperature=3.0)
    with pytest.raises(ValidationError):
        Settings(_env_file=None, data_dir=tmp_path / "data", nvidia_timeout_seconds=0.5)
