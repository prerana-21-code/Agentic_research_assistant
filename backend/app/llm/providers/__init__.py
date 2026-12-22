"""External LLM provider implementations conforming to BaseLLMProvider."""

from app.llm.providers.nvidia_provider import (
    DEFAULT_NVIDIA_BASE_URL,
    DEFAULT_NVIDIA_MODEL,
    NvidiaProvider,
)
from app.llm.providers.openrouter_provider import (
    DEFAULT_OPENROUTER_MODEL,
    OPENROUTER_CHAT_COMPLETIONS_URL,
    OpenRouterProvider,
)

__all__ = [
    "DEFAULT_NVIDIA_BASE_URL",
    "DEFAULT_NVIDIA_MODEL",
    "DEFAULT_OPENROUTER_MODEL",
    "OPENROUTER_CHAT_COMPLETIONS_URL",
    "NvidiaProvider",
    "OpenRouterProvider",
]
