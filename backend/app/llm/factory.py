"""Factory selecting the configured LLM provider safely."""

from typing import Any

from app.core.config import Settings, get_settings
from app.core.exceptions import LLMConfigurationError
from app.llm.base import BaseLLMProvider
from app.llm.mock_provider import MockProvider
from app.llm.providers.nvidia_provider import NvidiaProvider
from app.llm.providers.openrouter_provider import OpenRouterProvider

ACTIVE_LLM_PROVIDERS = ("mock", "nvidia", "openrouter")


def create_llm_provider(
    settings: Settings | None = None,
    *,
    provider_name: str | None = None,
    **provider_kwargs: Any,
) -> BaseLLMProvider:
    """Instantiate the configured LLM provider (`mock`, `nvidia` or `openrouter`).

    Preserves `mock` as the configured default unless overridden cleanly. No
    provider is ever substituted for another: a missing key or unknown name
    raises `LLMConfigurationError`.
    """
    resolved_settings = settings or get_settings()
    raw_provider = (
        provider_name if provider_name is not None else resolved_settings.llm_provider
    )
    normalized = str(raw_provider).strip().lower()

    if normalized == "mock":
        return MockProvider(settings=resolved_settings, **provider_kwargs)

    if normalized == "nvidia":
        return NvidiaProvider(settings=resolved_settings, **provider_kwargs)

    if normalized == "openrouter":
        return OpenRouterProvider(settings=resolved_settings, **provider_kwargs)

    raise LLMConfigurationError(
        f"Unsupported LLM provider '{normalized or '<empty>'}'. "
        f"Supported providers: {list(ACTIVE_LLM_PROVIDERS)}."
    )
