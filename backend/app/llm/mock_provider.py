"""Offline deterministic MockProvider implementing BaseLLMProvider for development and testing."""

from collections.abc import Callable

from app.core.config import Settings
from app.core.exceptions import LLMProviderError
from app.core.logging import get_logger
from app.llm.base import BaseLLMProvider
from app.schemas.llm import LLMRequest, LLMResponse, LLMUsage, MetadataScalar

logger = get_logger(__name__)


class MockProvider(BaseLLMProvider):
    """Deterministic offline LLM provider that never performs network I/O.

    Explicitly marks all generated responses with `provider="mock"` and `is_mock=True`.
    Supports custom text overrides, empty-response simulation, and failure simulation.
    """

    def __init__(
        self,
        settings: Settings | None = None,
        *,
        default_model: str | None = None,
        response_text: str | None = None,
        response_factory: Callable[[LLMRequest, str], str] | None = None,
        simulate_empty: bool = False,
        fail_with: Exception | str | None = None,
    ) -> None:
        super().__init__(settings=settings)
        self._default_model = default_model
        self._response_text = response_text
        self._response_factory = response_factory
        self._simulate_empty = simulate_empty
        self._fail_with = fail_with
        self.calls: list[LLMRequest] = []

    @property
    def provider_name(self) -> str:
        return "mock"

    @property
    def default_model(self) -> str:
        return self._default_model or self.settings.llm_model or "mock-research-llm"

    @staticmethod
    def _estimate_tokens(text: str) -> int:
        """Estimate token count offline cleanly without external tokenizer dependencies."""
        if not text:
            return 0
        return max(1, len(text.split()))

    async def generate(self, request: LLMRequest) -> LLMResponse:
        """Return a deterministic mock LLMResponse or raise a simulated LLMProviderError."""
        validated = self._validate_request(request)
        self.calls.append(validated)

        resolved_model = self.resolve_model(validated)
        resolved_temp = self.resolve_temperature(validated)
        resolved_max_tokens = self.resolve_max_tokens(validated)
        messages = validated.to_messages()

        if self._fail_with is not None:
            detail = (
                str(self._fail_with)
                if isinstance(self._fail_with, Exception)
                else self._fail_with
            )
            logger.warning("MockProvider simulated generation failure (%s)", detail)
            raise LLMProviderError(f"MockProvider simulated failure: {detail}")

        prompt_token_estimate = sum(
            self._estimate_tokens(msg.content) for msg in messages
        )

        if self._simulate_empty:
            text = ""
            finish_reason = "empty"
        elif self._response_factory is not None:
            text = self._response_factory(validated, resolved_model)
            finish_reason = "empty" if not text else "mock_stop"
        elif self._response_text is not None:
            text = self._response_text
            finish_reason = "empty" if not text else "mock_stop"
        else:
            last_user_msg = next(
                (msg.content for msg in reversed(messages) if msg.role == "user"),
                messages[-1].content,
            )
            preview = " ".join(last_user_msg.split())[:140]
            text = f"[MOCK | model={resolved_model}] Deterministic mock response to: {preview}"
            finish_reason = "mock_stop"

        completion_token_estimate = self._estimate_tokens(text)
        response_meta: dict[str, MetadataScalar] = dict(validated.metadata)
        response_meta.update(
            {
                "temperature": resolved_temp,
                "max_tokens": resolved_max_tokens,
                "message_count": len(messages),
                "has_system_instruction": validated.system_instruction is not None,
                "mock_mode": True,
            }
        )

        return LLMResponse(
            text=text,
            provider=self.provider_name,
            model=resolved_model,
            is_mock=True,
            finish_reason=finish_reason,
            usage=LLMUsage(
                prompt_tokens=prompt_token_estimate,
                completion_tokens=completion_token_estimate,
                total_tokens=prompt_token_estimate + completion_token_estimate,
            ),
            request_metadata=response_meta,
        )
