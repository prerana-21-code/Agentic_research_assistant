"""Standardized provider-independent LLM request, response, and usage schemas."""

import math
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

LLMRole = Literal["system", "user", "assistant"]
MetadataScalar = str | int | float | bool

_FORBIDDEN_METADATA_TERMS = (
    "api_key",
    "apikey",
    "secret",
    "password",
    "authorization",
    "bearer",
    "access_token",
    "refresh_token",
)


def _reject_sensitive_metadata_keys(metadata: dict[str, MetadataScalar]) -> dict[str, MetadataScalar]:
    """Reject secret-bearing metadata keys so credentials cannot enter LLM schemas."""
    for key in metadata:
        lowered = key.strip().lower()
        if any(term in lowered for term in _FORBIDDEN_METADATA_TERMS):
            raise ValueError(
                f"Metadata key '{key}' is not permitted in LLM request/response schemas."
            )
    return metadata


class LLMMessage(BaseModel):
    """Single role-tagged message inside a structured LLM conversation."""

    model_config = ConfigDict(extra="forbid")

    role: LLMRole
    content: str = Field(..., min_length=1, max_length=100_000)

    @field_validator("content")
    @classmethod
    def validate_non_blank_content(cls, value: str) -> str:
        """Strip outer whitespace and reject empty message bodies."""
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("Message content must not be empty.")
        return cleaned


class LLMRequest(BaseModel):
    """Provider-agnostic request for asynchronous LLM text generation."""

    model_config = ConfigDict(extra="forbid")

    system_instruction: str | None = Field(
        default=None,
        max_length=50_000,
        description="Optional system instruction guiding model behavior.",
    )
    prompt: str | None = Field(
        default=None,
        max_length=100_000,
        description="Single user prompt (mutually exclusive with `messages`).",
    )
    messages: list[LLMMessage] | None = Field(
        default=None,
        description="Ordered conversation messages (mutually exclusive with `prompt`).",
    )
    model: str | None = Field(
        default=None,
        min_length=1,
        max_length=200,
        description="Optional model override; uses provider/settings default when None.",
    )
    temperature: float | None = Field(
        default=None,
        ge=0.0,
        le=2.0,
        description="Optional sampling temperature override.",
    )
    max_tokens: int | None = Field(
        default=None,
        ge=1,
        le=32768,
        description="Optional maximum output tokens override.",
    )
    metadata: dict[str, MetadataScalar] = Field(
        default_factory=dict,
        description="Optional non-secret request tracing metadata.",
    )

    @field_validator("system_instruction", mode="before")
    @classmethod
    def normalize_system_instruction(cls, value: str | None) -> str | None:
        """Normalize blank system instructions to None."""
        if value is None:
            return None
        if not isinstance(value, str):
            raise ValueError("system_instruction must be a string.")
        cleaned = value.strip()
        return cleaned or None

    @field_validator("prompt")
    @classmethod
    def validate_prompt(cls, value: str | None) -> str | None:
        """Reject empty or whitespace-only prompts when explicitly supplied."""
        if value is None:
            return None
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("prompt must not be empty or whitespace-only.")
        return cleaned

    @field_validator("model")
    @classmethod
    def validate_model(cls, value: str | None) -> str | None:
        """Strip whitespace and reject blank model names when supplied."""
        if value is None:
            return None
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("model must not be empty.")
        return cleaned

    @field_validator("temperature", mode="before")
    @classmethod
    def reject_bool_or_non_finite_temperature(cls, value: object) -> object:
        """Prevent booleans or NaN/Inf from being accepted as temperature."""
        if value is None:
            return None
        if isinstance(value, bool):
            raise ValueError("temperature must be a finite float, not bool.")
        if isinstance(value, (int, float)) and not math.isfinite(float(value)):
            raise ValueError("temperature must be finite.")
        return value

    @field_validator("max_tokens", mode="before")
    @classmethod
    def reject_bool_max_tokens(cls, value: object) -> object:
        """Prevent booleans from coercing to 1 token."""
        if value is None:
            return None
        if isinstance(value, bool):
            raise ValueError("max_tokens must be a positive integer, not bool.")
        return value

    @field_validator("metadata")
    @classmethod
    def validate_safe_metadata(
        cls, value: dict[str, MetadataScalar]
    ) -> dict[str, MetadataScalar]:
        """Ensure request metadata contains no secret-bearing keys."""
        return _reject_sensitive_metadata_keys(value)

    @model_validator(mode="after")
    def validate_prompt_or_messages(self) -> "LLMRequest":
        """Require exactly one input form: either `prompt` or non-empty `messages`."""
        if self.prompt is not None and self.messages is not None:
            raise ValueError("Provide either 'prompt' or 'messages', not both.")
        if self.prompt is None and (self.messages is None or len(self.messages) == 0):
            raise ValueError("Provide either a non-empty 'prompt' or non-empty 'messages'.")
        return self

    def to_messages(self) -> list[LLMMessage]:
        """Return ordered normalized messages including optional system instruction."""
        assembled: list[LLMMessage] = []
        if self.system_instruction is not None:
            assembled.append(LLMMessage(role="system", content=self.system_instruction))
        if self.messages is not None:
            assembled.extend(self.messages)
        elif self.prompt is not None:
            assembled.append(LLMMessage(role="user", content=self.prompt))
        return assembled


class LLMUsage(BaseModel):
    """Token accounting metadata reported or estimated by an LLM provider."""

    model_config = ConfigDict(extra="forbid")

    prompt_tokens: int = Field(default=0, ge=0)
    completion_tokens: int = Field(default=0, ge=0)
    total_tokens: int = Field(default=0, ge=0)
    reasoning_tokens: int | None = Field(default=None, ge=0)


class LLMAttemptDiagnostic(BaseModel):
    """Sanitized per-attempt execution telemetry captured without secrets or reasoning text."""

    model_config = ConfigDict(extra="forbid")

    attempt: int = Field(..., ge=1)
    phase: str | None = Field(default=None, max_length=40)
    http_status: int | None = Field(default=None, ge=100, le=599)
    returned_model: str | None = Field(default=None, max_length=200)
    finish_reason: str | None = Field(default=None, max_length=80)
    prompt_tokens: int | None = Field(default=None, ge=0)
    completion_tokens: int | None = Field(default=None, ge=0)
    reasoning_tokens: int | None = Field(default=None, ge=0)
    output_chars: int | None = Field(default=None, ge=0)
    error_detail: str | None = Field(default=None, max_length=400)


class LLMResponse(BaseModel):
    """Standardized response returned by all LLM provider implementations."""

    model_config = ConfigDict(extra="forbid")

    text: str = Field(..., description="Generated text (empty string permitted when provider outputs nothing).")
    provider: str = Field(..., min_length=1, description="Name of the provider that served the request.")
    model: str = Field(..., min_length=1, description="Model identifier used for generation.")
    is_mock: bool = Field(
        default=False,
        description="Explicit flag distinguishing deterministic mock responses from real LLMs.",
    )
    finish_reason: str = Field(default="stop", min_length=1)
    usage: LLMUsage | None = None
    request_metadata: dict[str, MetadataScalar] = Field(default_factory=dict)

    @field_validator("request_metadata")
    @classmethod
    def validate_safe_request_metadata(
        cls, value: dict[str, MetadataScalar]
    ) -> dict[str, MetadataScalar]:
        """Ensure serialized response metadata never carries secret keys."""
        return _reject_sensitive_metadata_keys(value)
