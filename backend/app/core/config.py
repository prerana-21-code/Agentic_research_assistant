"""Application configuration using Pydantic Settings."""

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field, SecretStr, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

# Resolve project root: backend/app/core/config.py -> repo root is 3 levels up from backend/
BACKEND_DIR = Path(__file__).resolve().parents[2]
PROJECT_ROOT = BACKEND_DIR.parent


class Settings(BaseSettings):
    """Central application settings loaded from environment variables or .env."""

    model_config = SettingsConfigDict(
        env_file=str(BACKEND_DIR / ".env"),
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    # Application metadata
    app_name: str = Field(
        default="Hybrid ML-NLP and Agentic RAG Research Assistant",
        description="Human-readable service name.",
    )
    app_version: str = Field(
        default="0.1.0",
        description="Semantic version of the backend API.",
    )
    environment: str = Field(
        default="development",
        description="Runtime environment (development, staging, production).",
    )
    debug: bool = Field(
        default=True,
        description="Enable debug-level diagnostics.",
    )
    log_level: str = Field(
        default="INFO",
        description="Python logging level (DEBUG, INFO, WARNING, ERROR).",
    )

    # CORS settings for the future React + Vite frontend
    cors_origins: list[str] = Field(
        default_factory=lambda: [
            "http://localhost:5173",
            "http://127.0.0.1:5173",
        ],
        description="Allowed frontend origins for Cross-Origin Resource Sharing.",
    )

    # Local runtime data directory (kept outside Git)
    data_dir: Path = Field(
        default=PROJECT_ROOT / "data",
        description="Root directory for SQLite DB, PDFs, datasets, models, indexes, and reports.",
    )
    database_filename: str = Field(
        default="research_assistant.db",
        description="SQLite database filename stored under data/db/.",
    )

    # Module 3: Academic Paper Collectors (optional credentials)
    openalex_email: str | None = Field(
        default=None,
        description="Optional email for OpenAlex polite-pool requests.",
    )
    openalex_api_key: str | None = Field(
        default=None,
        description="Optional OpenAlex API key (required only for cursor pagination).",
    )
    semantic_scholar_api_key: str | None = Field(
        default=None,
        description="Optional Semantic Scholar API key for higher rate limits.",
    )
    collector_timeout_seconds: float = Field(
        default=15.0,
        ge=1.0,
        le=120.0,
        description="HTTP timeout in seconds for external academic API calls.",
    )
    collector_max_retries: int = Field(
        default=3,
        ge=0,
        le=10,
        description="Maximum retries for transient 429/5xx collector failures.",
    )
    openalex_per_page_max: int = Field(
        default=100,
        ge=1,
        le=100,
        description="Maximum results per page supported by OpenAlex (capped at 100).",
    )
    semantic_scholar_page_max: int = Field(
        default=100,
        ge=1,
        le=100,
        description="Maximum results per page supported by Semantic Scholar (capped at 100).",
    )
    openalex_min_interval_seconds: float = Field(
        default=0.1,
        ge=0.0,
        le=60.0,
        description="Minimum delay between OpenAlex requests.",
    )
    semantic_scholar_min_interval_seconds: float = Field(
        default=1.0,
        ge=0.0,
        le=60.0,
        description="Minimum delay between Semantic Scholar requests.",
    )
    collector_max_pages_per_source: int = Field(
        default=10,
        ge=1,
        le=100,
        description="Safety cap on automatic pagination requests per source.",
    )

    # Module 4: Open-Access PDF Download, Extraction & Character-Based Chunking
    pdf_download_timeout_seconds: float = Field(
        default=30.0,
        ge=1.0,
        le=300.0,
        description="HTTP timeout in seconds for streaming open-access PDF downloads.",
    )
    pdf_max_retries: int = Field(
        default=2,
        ge=0,
        le=5,
        description="Maximum retries for transient PDF download failures.",
    )
    pdf_max_size_mb: int = Field(
        default=50,
        ge=1,
        le=250,
        description="Maximum allowed PDF file size in megabytes.",
    )
    pdf_max_redirects: int = Field(
        default=5,
        ge=0,
        le=10,
        description="Maximum HTTP redirect hops validated against SSRF rules.",
    )
    pdf_ocr_min_chars_per_page: int = Field(
        default=50,
        ge=0,
        le=1000,
        description="Minimum average alphanumeric chars/page before flagging needs_ocr.",
    )
    chunk_max_chars: int = Field(
        default=1000,
        ge=200,
        le=10000,
        description="Target maximum chunk length in characters (not tokens).",
    )
    chunk_overlap_sentences: int = Field(
        default=1,
        ge=0,
        le=5,
        description="Number of trailing sentences carried over between adjacent chunks.",
    )
    chunk_min_chars: int = Field(
        default=100,
        ge=1,
        le=1000,
        description="Minimum preferred chunk size in characters before merging/flushing.",
    )

    # Module 5: Sentence Transformers Embeddings & ChromaDB Vector Store
    embedding_model_name: str = Field(
        default="sentence-transformers/all-MiniLM-L6-v2",
        description="Hugging Face / Sentence Transformers model identifier.",
    )
    embedding_dimension: int = Field(
        default=384,
        ge=1,
        le=4096,
        description="Expected embedding vector dimensionality.",
    )
    embedding_batch_size: int = Field(
        default=32,
        ge=1,
        le=512,
        description="Batch size used during embedding inference.",
    )
    embedding_normalize: bool = Field(
        default=True,
        description="Whether output embeddings are L2-normalized to unit length.",
    )
    embedding_device: str | None = Field(
        default=None,
        description="Optional PyTorch device override (e.g., 'cpu', 'cuda'); None auto-detects.",
    )
    chroma_collection_name: str = Field(
        default="research_chunks",
        description="Shared ChromaDB collection name for canonical research chunks.",
    )
    chroma_distance_space: str = Field(
        default="cosine",
        description="HNSW distance space configured on the ChromaDB collection.",
    )
    retrieval_default_top_k: int = Field(
        default=10,
        ge=1,
        le=100,
        description="Default number of top matching chunks returned by retrieval queries.",
    )
    bm25_index_cache_max_projects: int = Field(
        default=16,
        ge=0,
        le=256,
        description="Maximum number of project BM25 indexes kept in bounded in-memory LRU cache (0 disables caching).",
    )
    hybrid_default_candidate_top_k: int = Field(
        default=20,
        ge=1,
        le=50,
        description="Default candidate pool size requested from each retriever during hybrid search.",
    )
    hybrid_default_rrf_k: int = Field(
        default=60,
        ge=1,
        le=1000,
        description="Default Reciprocal Rank Fusion smoothing constant k.",
    )

    # Module 8: LLM Provider Abstraction (Mock default; external providers disabled in Phase 1)
    llm_provider: str = Field(
        default="mock",
        description="Configured LLM provider ('mock' active default; 'openrouter' planned for Phase 2).",
    )
    llm_model: str = Field(
        default="mock-research-llm",
        min_length=1,
        max_length=200,
        description="Default LLM model identifier passed to the active provider.",
    )
    llm_temperature: float = Field(
        default=0.2,
        ge=0.0,
        le=2.0,
        description="Default sampling temperature for LLM text generation.",
    )
    llm_max_tokens: int = Field(
        default=1024,
        ge=1,
        le=32768,
        description="Default maximum output token budget per LLM generation call.",
    )
    llm_timeout_seconds: float = Field(
        default=60.0,
        ge=1.0,
        le=300.0,
        description="Request timeout in seconds for external LLM API calls.",
    )
    openrouter_api_key: SecretStr | None = Field(
        default=None,
        description="Optional OpenRouter API key stored as SecretStr (never logged or serialized).",
    )
    openrouter_base_url: str = Field(
        default="https://openrouter.ai/api/v1/chat/completions",
        description="OpenRouter Chat Completions API endpoint URL.",
    )
    openrouter_site_url: str | None = Field(
        default=None,
        description="Optional HTTP-Referer URL identifying the application to OpenRouter.",
    )
    openrouter_app_title: str | None = Field(
        default=None,
        description="Optional X-OpenRouter-Title header value for OpenRouter requests.",
    )
    openrouter_reasoning_effort: (
        Literal["none", "minimal", "low", "medium", "high", "xhigh", "max"] | None
    ) = Field(
        default=None,
        description=(
            "Optional OpenRouter reasoning effort level (e.g., 'low') sent as "
            "reasoning.effort when configured."
        ),
    )
    # NVIDIA NIM Provider (OpenAI-compatible Chat Completions)
    nvidia_api_key: SecretStr | None = Field(
        default=None,
        description="Optional NVIDIA NIM API key stored as SecretStr (never logged or serialized).",
    )
    nvidia_base_url: str = Field(
        default="https://integrate.api.nvidia.com/v1",
        min_length=1,
        max_length=300,
        description="NVIDIA NIM OpenAI-compatible base URL (the /chat/completions path is appended).",
    )
    nvidia_model: str = Field(
        default="nvidia/nemotron-3.5-super-vl-120b-a12b",
        min_length=1,
        max_length=200,
        description="Default NVIDIA NIM model identifier for this project.",
    )
    nvidia_temperature: float = Field(
        default=1.0,
        ge=0.0,
        le=2.0,
        description="NVIDIA sampling temperature (NVIDIA recommends 1.0 for Nemotron 3).",
    )
    nvidia_top_p: float = Field(
        default=0.95,
        ge=0.0,
        le=1.0,
        description="NVIDIA nucleus sampling top_p (NVIDIA recommends 0.95 for Nemotron 3).",
    )
    nvidia_timeout_seconds: float = Field(
        default=120.0,
        ge=1.0,
        le=300.0,
        description="Per-request HTTP timeout in seconds for NVIDIA NIM calls.",
    )
    nvidia_enable_thinking: bool = Field(
        default=False,
        description=(
            "Keep NVIDIA reasoning/thinking enabled. Default False sends "
            "chat_template_kwargs {'enable_thinking': false} so the whole "
            "max_tokens budget is available for the visible answer."
        ),
    )
    llm_max_retries: int = Field(
        default=2,
        ge=0,
        le=5,
        description="Maximum bounded retries for transient 429/5xx/network LLM API failures.",
    )

    # Module 8 Phase 3: Context Builder, Prompt Builder & RAG Orchestration
    rag_max_context_chars: int = Field(
        default=12000,
        ge=200,
        le=100_000,
        description="Maximum character budget for formatted RAG evidence context.",
    )
    rag_max_sources: int = Field(
        default=8,
        ge=1,
        le=50,
        description="Maximum number of retrieved evidence chunks included in RAG context.",
    )
    rag_prompt_version: str = Field(
        default="rag-v1.0",
        min_length=1,
        max_length=50,
        description="Active version identifier for centralized RAG prompt templates.",
    )

    # Module 9: Multi-Agent Research Workflow & Free-Tier Resource Limits
    workflow_max_papers: int = Field(
        default=8,
        ge=1,
        le=50,
        description="Maximum number of selected papers permitted per multi-agent workflow run.",
    )
    workflow_max_concurrent_llm_calls: int = Field(
        default=2,
        ge=1,
        le=10,
        description="Maximum concurrent LLM requests permitted in parallel workflow stages.",
    )
    workflow_agent_max_tokens: int = Field(
        default=900,
        ge=64,
        le=32768,
        description="Default maximum output tokens per agent LLM invocation.",
    )
    workflow_research_gap_max_tokens: int = Field(
        default=3200,
        ge=64,
        le=32768,
        description=(
            "Maximum output tokens for the Research Gap Analyst only; "
            "other workflow agents use workflow_agent_max_tokens."
        ),
    )
    workflow_agent_call_timeout_seconds: float = Field(
        default=180.0,
        ge=1.0,
        le=3600.0,
        description=(
            "Maximum wall-clock seconds for one agent LLM call including provider retries; "
            "always capped by the remaining workflow budget."
        ),
    )
    workflow_max_duration_seconds: float = Field(
        default=420.0,
        ge=5.0,
        le=3600.0,
        description="Maximum overall wall-clock budget in seconds for a multi-agent workflow.",
    )
    workflow_max_repair_attempts: int = Field(
        default=1,
        ge=0,
        le=3,
        description="Maximum structured-output JSON validation repair attempts per agent call.",
    )
    workflow_max_initial_chunks_per_paper: int = Field(
        default=25,
        ge=1,
        le=500,
        description="Maximum initial JSONL chunks loaded per paper prior to planner retrieval.",
    )
    workflow_version: str = Field(
        default="agentic-v1.0",
        min_length=1,
        max_length=50,
        description="Active version identifier for multi-agent workflow contracts and prompts.",
    )

    # Version 1.0: Direct RAG + LLM Research Synthesis Configuration
    research_synthesis_max_tokens: int = Field(
        default=2400,
        ge=256,
        le=32768,
        description="Maximum completion token budget for single-call V1.0 research synthesis.",
    )
    research_synthesis_max_papers: int = Field(
        default=8,
        ge=1,
        le=50,
        description="Maximum number of selected papers permitted per V1.0 research synthesis run.",
    )
    research_synthesis_max_sources: int = Field(
        default=16,
        ge=1,
        le=60,
        description="Maximum balanced evidence blocks included in V1.0 research synthesis context.",
    )
    research_synthesis_max_context_chars: int = Field(
        default=14000,
        ge=500,
        le=100_000,
        description="Maximum character budget for formatted V1.0 research synthesis evidence context.",
    )
    research_synthesis_max_repair_attempts: int = Field(
        default=1,
        ge=0,
        le=3,
        description="Maximum bounded structured-output JSON repair attempts for V1.0 synthesis.",
    )
    research_synthesis_max_duration_seconds: float = Field(
        default=210.0,
        ge=10.0,
        le=300.0,
        description=(
            "Maximum overall wall-clock synthesis deadline in seconds covering retrieval, "
            "initial LLM generation (with bounded retries), and optional JSON repair."
        ),
    )
    research_synthesis_per_paper_candidate_top_k: int = Field(
        default=12,
        ge=1,
        le=50,
        description="Candidate pool size per retriever per selected paper for balanced hybrid retrieval.",
    )
    research_synthesis_prompt_version: str = Field(
        default="synthesis-v1.0",
        min_length=1,
        max_length=50,
        description="Active version identifier for V1.0 research synthesis prompts.",
    )

    @field_validator("llm_provider", mode="before")
    @classmethod
    def normalize_llm_provider(cls, value: str | None) -> str:
        """Normalize provider name whitespace and case while preserving explicit empty detection."""
        if value is None:
            return ""
        return str(value).strip().lower()

    @field_validator("openrouter_reasoning_effort", mode="before")
    @classmethod
    def normalize_openrouter_reasoning_effort(cls, value: str | None) -> str | None:
        """Normalize optional OpenRouter reasoning effort strings; treat blanks as unset."""
        if value is None:
            return None
        stripped = str(value).strip().lower()
        return stripped or None

    @field_validator(
        "openalex_email",
        "openalex_api_key",
        "semantic_scholar_api_key",
        "embedding_device",
        "nvidia_api_key",
        "openrouter_api_key",
        "openrouter_site_url",
        "openrouter_app_title",
        mode="before",
    )
    @classmethod
    def empty_str_to_none(cls, value: str | None) -> str | None:
        """Treat blank env strings as unset (None) so optional keys stay clean."""
        if value is None:
            return None
        stripped = value.strip()
        return stripped or None

    @property
    def db_dir(self) -> Path:
        """Directory storing the SQLite database file."""
        return self.data_dir / "db"

    @property
    def database_path(self) -> Path:
        """Full filesystem path to the SQLite database file."""
        return self.db_dir / self.database_filename

    @property
    def database_url(self) -> str:
        """SQLAlchemy SQLite connection URL."""
        return f"sqlite:///{self.database_path.as_posix()}"

    @property
    def raw_pdfs_dir(self) -> Path:
        """Directory storing downloaded open-access PDFs."""
        return self.data_dir / "raw" / "pdfs"

    @property
    def processed_chunks_dir(self) -> Path:
        """Directory storing sentence-aware JSONL chunk files."""
        return self.data_dir / "processed" / "chunks"

    @property
    def chroma_dir(self) -> Path:
        """Directory storing persistent ChromaDB vector index data."""
        return self.data_dir / "indexes" / "chroma"

    @property
    def logs_dir(self) -> Path:
        """Directory storing rotating backend application log files."""
        return self.data_dir / "logs"

    @property
    def pdf_max_size_bytes(self) -> int:
        """Maximum allowed PDF download size in bytes."""
        return self.pdf_max_size_mb * 1024 * 1024

    def to_relative_data_path(self, path: Path) -> str:
        """Convert an absolute path inside data_dir to a portable POSIX relative path."""
        resolved_data = self.data_dir.resolve()
        resolved_target = path.resolve()
        if not resolved_target.is_relative_to(resolved_data):
            raise ValueError(f"Path '{resolved_target}' escapes data_dir '{resolved_data}'.")
        return resolved_target.relative_to(resolved_data).as_posix()

    def resolve_data_path(self, relative_path: str) -> Path:
        """Resolve a stored relative path safely inside data_dir."""
        resolved_data = self.data_dir.resolve()
        candidate = (resolved_data / relative_path).resolve()
        if not candidate.is_relative_to(resolved_data):
            raise ValueError(f"Relative path '{relative_path}' escapes data_dir.")
        return candidate


@lru_cache
def get_settings() -> Settings:
    """Return a cached Settings instance so .env is parsed once per process."""
    return Settings()
