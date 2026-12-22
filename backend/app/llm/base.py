"""Abstract base interface for asynchronous, provider-independent LLM text generation."""

from abc import ABC, abstractmethod
from typing import Any

from app.core.config import Settings, get_settings
from app.core.exceptions import LLMProviderError
from app.schemas.llm import LLMRequest, LLMResponse


class BaseLLMProvider(ABC):
    """Contract implemented by all LLM providers (MockProvider now; OpenRouter in Phase 2)."""

    def __init__(self, settings: Settings | None = None) -> None:
        self.settings = settings or get_settings()

    @property
    @abstractmethod
    def provider_name(self) -> str:
        """Return canonical lowercase identifier of this LLM provider."""

    @property
    @abstractmethod
    def default_model(self) -> str:
        """Return default model name used when a request omits `model`."""

    @abstractmethod
    async def generate(self, request: LLMRequest) -> LLMResponse:
        """Asynchronously generate text from a validated standardized LLMRequest."""

    def resolve_model(self, request: LLMRequest) -> str:
        """Resolve effective model identifier from request override or provider default."""
        return request.model if request.model is not None else self.default_model

    def resolve_temperature(self, request: LLMRequest) -> float:
        """Resolve sampling temperature from request override or configured settings."""
        return (
            request.temperature
            if request.temperature is not None
            else self.settings.llm_temperature
        )

    def resolve_max_tokens(self, request: LLMRequest) -> int:
        """Resolve maximum output tokens from request override or configured settings."""
        return (
            request.max_tokens
            if request.max_tokens is not None
            else self.settings.llm_max_tokens
        )

    @staticmethod
    def _validate_request(request: Any) -> LLMRequest:
        """Validate that the incoming payload is an LLMRequest instance."""
        if not isinstance(request, LLMRequest):
            raise LLMProviderError(
                f"Expected an LLMRequest instance, got {type(request).__name__}.",
                status_code=400,
            )
        return request
