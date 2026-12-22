"""Custom application exceptions mapped cleanly to HTTP responses."""


from typing import Any


class AppError(Exception):
    """Base exception for domain and persistence errors."""

    def __init__(
        self,
        message: str,
        status_code: int = 400,
        *,
        diagnostics: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(message)
        self.message = message
        self.status_code = status_code
        self.diagnostics = dict(diagnostics) if diagnostics is not None else None


class NotFoundError(AppError):
    """Raised when a requested database record does not exist."""

    def __init__(self, message: str) -> None:
        super().__init__(message, status_code=404)


class ConflictError(AppError):
    """Raised when an operation violates a uniqueness or state constraint."""

    def __init__(self, message: str) -> None:
        super().__init__(message, status_code=409)


class CollectorConfigurationError(AppError):
    """Raised when a collector request requires missing configuration (e.g., cursor without API key)."""

    def __init__(self, message: str) -> None:
        super().__init__(message, status_code=400)


class ExternalAPIError(AppError):
    """Raised when external academic APIs fail completely and no results can be returned."""

    def __init__(self, message: str, status_code: int = 502) -> None:
        super().__init__(message, status_code=status_code)


class UnsafeURLError(AppError):
    """Raised when a URL violates SSRF, scheme, or access-safety validation."""

    def __init__(self, message: str) -> None:
        super().__init__(message, status_code=400)


class IngestionError(AppError):
    """Raised when document download, extraction, cleaning, or chunking fails."""

    def __init__(self, message: str, status_code: int = 422) -> None:
        super().__init__(message, status_code=status_code)


class EmbeddingError(AppError):
    """Raised when embedding model loading, validation, or inference fails."""

    def __init__(self, message: str, status_code: int = 500) -> None:
        super().__init__(message, status_code=status_code)


class VectorStoreError(AppError):
    """Raised when vector store persistence, validation, or querying fails."""

    def __init__(self, message: str, status_code: int = 500) -> None:
        super().__init__(message, status_code=status_code)


class BM25Error(AppError):
    """Raised when BM25 index construction, validation, or search fails."""

    def __init__(self, message: str, status_code: int = 400) -> None:
        super().__init__(message, status_code=status_code)


class RRFFusionError(AppError):
    """Raised when Reciprocal Rank Fusion inputs, ranks, scores, or metadata are invalid."""

    def __init__(self, message: str, status_code: int = 400) -> None:
        super().__init__(message, status_code=status_code)


class HybridSearchError(AppError):
    """Raised when hybrid retrieval orchestration fails under fail-closed policy."""

    def __init__(self, message: str, status_code: int = 500) -> None:
        super().__init__(message, status_code=status_code)


class LLMConfigurationError(AppError):
    """Raised when LLM provider configuration is unsupported or disabled."""

    def __init__(self, message: str, status_code: int = 400) -> None:
        super().__init__(message, status_code=status_code)


class LLMProviderError(AppError):
    """Raised when an LLM provider fails during request validation or generation."""

    def __init__(
        self,
        message: str,
        status_code: int = 502,
        *,
        provider: str | None = None,
        returned_model: str | None = None,
        finish_reason: str | None = None,
        upstream_status: int | None = None,
        attempts: list[dict[str, Any]] | None = None,
        usage: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(message, status_code=status_code)
        self.provider = provider
        self.returned_model = returned_model
        self.finish_reason = finish_reason
        self.upstream_status = upstream_status
        self.attempts = list(attempts) if attempts is not None else []
        self.usage = dict(usage) if usage is not None else None


class ContextBuildError(AppError):
    """Raised when retrieved hits cannot be assembled into a valid RAG context."""

    def __init__(self, message: str, status_code: int = 400) -> None:
        super().__init__(message, status_code=status_code)


class RAGError(AppError):
    """Raised when RAG orchestration fails during retrieval, prompt, or generation."""

    def __init__(self, message: str, status_code: int = 500) -> None:
        super().__init__(message, status_code=status_code)


class WorkflowError(AppError):
    """Base exception for multi-agent research workflow failures."""

    def __init__(
        self,
        message: str,
        status_code: int = 500,
        *,
        diagnostics: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(message, status_code=status_code, diagnostics=diagnostics)


class WorkflowConfigurationError(WorkflowError):
    """Raised when workflow inputs or resource-limit settings are invalid or exceeded."""

    def __init__(self, message: str, status_code: int = 400) -> None:
        super().__init__(message, status_code=status_code)


class EvidenceRegistryError(WorkflowError):
    """Raised when evidence registration violates lifecycle freeze or provenance rules."""

    def __init__(self, message: str, status_code: int = 400) -> None:
        super().__init__(message, status_code=status_code)


class AgentExecutionError(WorkflowError):
    """Raised when an agent fails generation or exhausts structured-output repair attempts."""

    def __init__(
        self,
        message: str,
        status_code: int = 502,
        *,
        stage_name: str | None = None,
        repair_attempts_used: int = 0,
        diagnostics: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(message, status_code=status_code, diagnostics=diagnostics)
        self.stage_name = stage_name
        self.repair_attempts_used = repair_attempts_used


class WorkflowTimeoutError(WorkflowError):
    """Raised when a multi-agent workflow exceeds its configured wall-clock duration budget."""

    def __init__(
        self,
        message: str,
        status_code: int = 504,
        *,
        diagnostics: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(message, status_code=status_code, diagnostics=diagnostics)


class ResearchSynthesisError(AppError):
    """Base exception for V1.0 direct RAG + LLM research synthesis failures."""

    def __init__(
        self,
        message: str,
        status_code: int = 500,
        *,
        diagnostics: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(message, status_code=status_code)
        self.diagnostics = dict(diagnostics) if diagnostics is not None else None


class SynthesisConfigurationError(ResearchSynthesisError):
    """Raised when V1.0 research synthesis inputs or resource limits are invalid."""

    def __init__(
        self,
        message: str,
        status_code: int = 400,
        *,
        diagnostics: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(message, status_code=status_code, diagnostics=diagnostics)
