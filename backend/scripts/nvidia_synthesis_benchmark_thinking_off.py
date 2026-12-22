"""Isolated Version 1.0 RAG + LLM research-synthesis benchmark for NVIDIA NIM.

Second benchmark variant: identical evidence retrieval, prompt, and citation
validation as ``nvidia_synthesis_benchmark.py``, but the request disables the
model's reasoning with ``chat_template_kwargs={"enable_thinking": false}`` so
the whole ``max_tokens`` budget is available for the visible JSON answer.

This module reuses the existing ResearchEvidenceRetriever,
ResearchContextBuilder, ResearchPromptBuilder, extract_json_object,
LLMSynthesisDraft, and ResearchOutputValidator in strictly read-only mode. It
does NOT modify SQLite, ChromaDB, Settings, LLMFactory, OpenRouterProvider, the
synthesis service, or ResearchAnalysisRun.
"""

import argparse
import asyncio
import json
from pathlib import Path
import re
import sqlite3
import sys
import time
from typing import Any, Callable
from urllib.parse import quote, quote_plus

import httpx
from pydantic import BaseModel, ConfigDict, Field, SecretStr, ValidationError
from pydantic_settings import BaseSettings, SettingsConfigDict
from sqlalchemy import create_engine
from sqlalchemy.orm import Session, sessionmaker

BACKEND_DIR = Path(__file__).resolve().parents[1]
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.agents.base import _StructuredParseError  # noqa: E402
from app.core.config import Settings  # noqa: E402
from app.core.exceptions import AppError  # noqa: E402
from app.retrieval.hybrid_search import HybridSearchService  # noqa: E402
from app.synthesis import (  # noqa: E402
    ResearchContextBuilder,
    ResearchEvidenceRetriever,
    ResearchOutputValidator,
    ResearchPromptBuilder,
)
from app.synthesis.schemas import LLMSynthesisDraft  # noqa: E402

BENCHMARK_PROJECT_ID = 6
BENCHMARK_PAPER_IDS = [91, 99]
BENCHMARK_RESEARCH_GOAL = (
    "Compare machine learning, deep learning, and causality concepts across the "
    "selected works and identify limitations and potential research gaps."
)
BENCHMARK_INCLUDE_ABSTRACT_FALLBACK = False
BENCHMARK_BASELINE_RUN_ID = 5

DEFAULT_NVIDIA_BASE_URL = "https://integrate.api.nvidia.com/v1"
CHAT_COMPLETIONS_PATH = "/chat/completions"
DEFAULT_NVIDIA_MODEL = "nvidia/nemotron-3.5-super-vl-120b-a12b"
BENCHMARK_MAX_TOKENS = 4096
BENCHMARK_STREAM = False
BENCHMARK_TIMEOUT_SECONDS = 120.0
BENCHMARK_RETRIES = 0
BENCHMARK_TEMPERATURE = 1.0
BENCHMARK_TOP_P = 0.95
# NVIDIA NIM: reasoning is on by default for Nemotron 3.5 models. This flag
# gives the full max_tokens budget to the visible answer.
BENCHMARK_CHAT_TEMPLATE_KWARGS: dict[str, bool] = {"enable_thinking": False}
DEFAULT_OUTPUT_PATH = (
    BACKEND_DIR.parent
    / "data"
    / "benchmarks"
    / "nvidia_nemotron_v1_benchmark_thinking_off.json"
)
RAW_CAPTURE_DIR = BACKEND_DIR.parent / "data" / "benchmarks" / "raw"
JSON_RECOVERY_WARNING = "recovered_trailing_closing_brace"

_BEARER_TOKEN_RE = re.compile(r"(Bearer\s+)[A-Za-z0-9._\-]+", re.IGNORECASE)
_CODE_FENCE_RE = re.compile(r"^\s*```(?:json)?\s*\n?(.*?)\n?\s*```\s*$", re.DOTALL | re.IGNORECASE)


class NvidiaBenchmarkSettings(BaseSettings):
    """Isolated settings loader reading NVIDIA_API_KEY strictly as SecretStr."""

    model_config = SettingsConfigDict(
        env_file=str(BACKEND_DIR / ".env"),
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    nvidia_api_key: SecretStr | None = Field(default=None)
    nvidia_base_url: str = Field(default=DEFAULT_NVIDIA_BASE_URL)
    nvidia_model: str = Field(default=DEFAULT_NVIDIA_MODEL, min_length=1, max_length=200)


class BenchmarkRetrievalMetrics(BaseModel):
    """Read-only retrieval and prompt footprint metrics matching V1.0 pipeline inputs."""

    model_config = ConfigDict(extra="forbid")

    selected_paper_count: int = Field(..., ge=0)
    chunked_paper_count: int = Field(..., ge=0)
    abstract_fallback_paper_count: int = Field(..., ge=0)
    insufficient_paper_count: int = Field(..., ge=0)
    total_retrieved_sources: int = Field(..., ge=0)
    included_source_count: int = Field(..., ge=0)
    per_paper_source_counts: dict[int, int] = Field(default_factory=dict)
    deduplicated_chunks_removed: int = Field(..., ge=0)
    truncated_source_count: int = Field(..., ge=0)
    context_char_count: int = Field(..., ge=0)
    system_prompt_chars: int = Field(..., ge=0)
    user_prompt_chars: int = Field(..., ge=0)


class NvidiaSynthesisDiagnostics(BaseModel):
    """Sanitized single-attempt telemetry and validation checks for NVIDIA benchmark."""

    model_config = ConfigDict(extra="forbid")

    http_status: int | None = Field(default=None, ge=100, le=599)
    requested_model: str
    returned_model: str | None = None
    response_time_seconds: float = Field(..., ge=0.0)
    finish_reason: str | None = None
    prompt_tokens: int | None = Field(default=None, ge=0)
    completion_tokens: int | None = Field(default=None, ge=0)
    reasoning_tokens: int | None = Field(default=None, ge=0)
    visible_completion_tokens: int | None = Field(default=None, ge=0)
    total_tokens: int | None = Field(default=None, ge=0)
    output_chars: int | None = Field(default=None, ge=0)
    reasoning_disabled_requested: bool = True
    reasoning_disabled_confirmed: bool = False
    valid_json: bool = False
    schema_valid: bool = False
    citations_valid: bool = False
    citations_grounded: bool = False
    cited_source_ids: list[str] = Field(default_factory=list)
    unknown_source_ids: list[str] = Field(default_factory=list)
    paper_mismatched_source_ids: list[str] = Field(default_factory=list)
    gaps_all_unverified: bool | None = None
    limitations_separated: bool | None = None
    sections_present: dict[str, bool] = Field(default_factory=dict)
    section_counts: dict[str, int] = Field(default_factory=dict)
    validation_warnings: list[str] = Field(default_factory=list)
    json_recovery_warning: str | None = None
    error_category: str | None = None
    error_detail: str | None = None


class OpenRouterBaselineSnapshot(BaseModel):
    """Read-only snapshot of OpenRouter ResearchAnalysisRun ID 5 for comparison."""

    model_config = ConfigDict(extra="forbid")

    run_id: int
    status: str
    provider: str
    model: str | None = None
    duration_seconds: float | None = None
    finish_reason: str | None = None
    repair_attempts_used: int | None = None
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    reasoning_tokens: int | None = None
    visible_completion_tokens: int | None = None
    total_tokens: int | None = None
    output_chars: int | None = None
    all_citations_valid: bool | None = None
    citations_grounded: bool | None = None
    cited_source_count: int | None = None
    section_counts: dict[str, int] = Field(default_factory=dict)


class BenchmarkComparisonSummary(BaseModel):
    """Structured side-by-side comparison template: NVIDIA Nemotron vs OpenRouter ID 5."""

    model_config = ConfigDict(extra="forbid")

    baseline_available: bool
    baseline_run_id: int
    model_nvidia: str | None = None
    model_openrouter: str | None = None
    status_nvidia: str
    status_openrouter: str | None = None
    latency_seconds_nvidia: float
    latency_seconds_openrouter: float | None = None
    prompt_tokens_nvidia: int | None = None
    prompt_tokens_openrouter: int | None = None
    completion_tokens_nvidia: int | None = None
    completion_tokens_openrouter: int | None = None
    reasoning_tokens_nvidia: int | None = None
    reasoning_tokens_openrouter: int | None = None
    visible_tokens_nvidia: int | None = None
    visible_tokens_openrouter: int | None = None
    output_chars_nvidia: int | None = None
    output_chars_openrouter: int | None = None
    all_seven_sections_nvidia: bool
    all_citations_valid_nvidia: bool
    all_citations_valid_openrouter: bool | None = None
    gaps_unverified_nvidia: bool | None = None


class NvidiaSynthesisBenchmarkReport(BaseModel):
    """Complete secret-free, read-only NVIDIA V1.0 synthesis benchmark report."""

    model_config = ConfigDict(extra="forbid")

    ok: bool
    benchmark_config: dict[str, Any]
    retrieval_metrics: BenchmarkRetrievalMetrics | None = None
    nvidia_diagnostics: NvidiaSynthesisDiagnostics
    openrouter_baseline: OpenRouterBaselineSnapshot | None = None
    comparison_summary: BenchmarkComparisonSummary
    validated_synthesis: dict[str, Any] | None = None
    raw_response_path: str | None = None


def _safe_non_negative_int(value: Any) -> int | None:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        return None
    return value


def _sanitize_text(message: str | None, secrets: list[str | None]) -> str:
    if not message:
        return "Unknown error"
    cleaned = _BEARER_TOKEN_RE.sub(r"\1[REDACTED]", str(message))
    for secret in secrets:
        if secret:
            for variant in {secret, quote(secret, safe=""), quote_plus(secret)}:
                if variant:
                    cleaned = cleaned.replace(variant, "[REDACTED]")
    return cleaned.strip()[:500]


def _build_endpoint_url(base_url: str) -> str:
    cleaned = base_url.strip().rstrip("/")
    if cleaned.endswith(CHAT_COMPLETIONS_PATH):
        return cleaned
    return f"{cleaned}{CHAT_COMPLETIONS_PATH}"


def _extract_usage(raw_usage: Any) -> tuple[int | None, int | None, int | None, int | None, int | None]:
    if not isinstance(raw_usage, dict):
        return None, None, None, None, None
    p_tok = _safe_non_negative_int(raw_usage.get("prompt_tokens"))
    c_tok = _safe_non_negative_int(raw_usage.get("completion_tokens"))
    t_tok = _safe_non_negative_int(raw_usage.get("total_tokens"))
    details = raw_usage.get("completion_tokens_details")
    r_tok = (
        _safe_non_negative_int(details.get("reasoning_tokens"))
        if isinstance(details, dict)
        else None
    )
    visible = max(0, c_tok - r_tok) if (c_tok is not None and r_tok is not None) else c_tok
    return p_tok, c_tok, r_tok, visible, t_tok


def _extract_upstream_error(response: httpx.Response) -> str | None:
    try:
        data = response.json()
    except Exception:
        return None
    if not isinstance(data, dict):
        return None
    for key in ("error", "detail", "message"):
        val = data.get(key)
        if isinstance(val, dict) and val.get("message"):
            return str(val["message"])
        if isinstance(val, str) and val.strip():
            return val.strip()
    return None


def _compute_section_counts(synthesis_dict: dict[str, Any]) -> dict[str, int]:
    lims = synthesis_dict.get("limitations") or {}
    lit = synthesis_dict.get("literature_review") or {}
    meth = synthesis_dict.get("methodology_comparison") or {}
    find = synthesis_dict.get("findings_comparison") or {}
    return {
        "executive_summary_words": len(str(synthesis_dict.get("executive_summary") or "").split()),
        "paper_analyses": len(synthesis_dict.get("paper_analyses") or []),
        "methodology_comparison_rows": len(meth.get("comparison_rows") or []),
        "findings_comparison_rows": len(find.get("comparison_rows") or []),
        "author_reported_limitations": len(lims.get("author_reported_limitations") or []),
        "ai_interpretations": len(lims.get("ai_interpretations") or []),
        "corpus_and_evidence_limitations": len(lims.get("corpus_and_evidence_limitations") or []),
        "potential_research_gaps": len(synthesis_dict.get("potential_research_gaps") or []),
        "literature_review_thematic_sections": len(lit.get("thematic_sections") or []),
    }


def _check_seven_sections(payload: dict[str, Any]) -> dict[str, bool]:
    required = (
        "executive_summary",
        "paper_analyses",
        "methodology_comparison",
        "findings_comparison",
        "limitations",
        "potential_research_gaps",
        "literature_review",
    )
    return {name: bool(name in payload and payload[name] is not None) for name in required}


def _reasoning_disabled_confirmed(content: str | None, reasoning_tokens: int | None) -> bool:
    """True only when visible text exists and no reasoning tokens were reported (or they were 0)."""
    if not isinstance(content, str) or not content.strip():
        return False
    return reasoning_tokens in (None, 0)


def _extract_object_span(text: str) -> tuple[str, str, bool]:
    """Return (first balanced JSON object, trailing text, opening fence seen)."""
    stripped = text.strip()
    fence_match = _CODE_FENCE_RE.match(stripped)
    if fence_match is not None:
        stripped = fence_match.group(1).strip()

    if not stripped:
        raise _StructuredParseError("LLM returned an empty response instead of JSON.")

    start = stripped.find("{")
    if start == -1:
        raise _StructuredParseError("No JSON object found in LLM output.")

    fence_opened = "```" in stripped[:start]
    depth = 0
    in_string = False
    escaped = False
    for idx in range(start, len(stripped)):
        ch = stripped[idx]
        if in_string:
            if escaped:
                escaped = False
            elif ch == "\\":
                escaped = True
            elif ch == '"':
                in_string = False
            continue

        if ch == '"':
            in_string = True
        elif ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return stripped[start : idx + 1], stripped[idx + 1 :], fence_opened

    raise _StructuredParseError("Incomplete/unbalanced JSON object in LLM output.")


def _parse_first_json_object_conservative(raw_text: str) -> tuple[Any, str | None]:
    """Parse the first complete JSON object with one narrow, auditable recovery.

    Acceptance rules for the text after the first balanced object:
      * empty or whitespace only -> plain parse, no warning;
      * a same-line-free closing code fence when a fence was opened -> plain parse;
      * exactly one `}` plus whitespace -> ``recovered_trailing_closing_brace``;
      * anything else (second object, prose, arrays, more braces) -> rejected.

    Nothing is deleted from the object itself, and strict Pydantic validation and
    citation validation still run afterwards on the recovered object.
    """
    object_text, tail, fence_opened = _extract_object_span(raw_text)
    parsed = json.loads(object_text)
    if not isinstance(parsed, dict):
        raise _StructuredParseError("First JSON value was not an object.")

    tail_clean = tail.strip()
    if tail_clean == "":
        return parsed, None
    if fence_opened and tail_clean == "```":
        return parsed, None
    if tail_clean == "}":
        return parsed, JSON_RECOVERY_WARNING

    raise _StructuredParseError(
        f"Unexpected data after the JSON object ({len(tail_clean)} chars); refusing to recover."
    )


def _write_raw_response(raw_content: str, output_path: Path | None = None) -> Path:
    """Write the exact visible response to its own file without overwriting any file.

    Only the visible assistant ``content`` string is written. API keys, headers,
    and reasoning traces are never passed to this function.
    """
    if output_path is None:
        RAW_CAPTURE_DIR.mkdir(parents=True, exist_ok=True)
        stamp = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
        path = RAW_CAPTURE_DIR / f"nvidia_thinking_off_raw_{stamp}.txt"
    else:
        path = output_path
        path.parent.mkdir(parents=True, exist_ok=True)

    attempt = 0
    while True:
        candidate = path if attempt == 0 else path.with_name(f"{path.stem}_{attempt}{path.suffix}")
        try:
            with candidate.open("x", encoding="utf-8", newline="\n") as handle:
                handle.write(raw_content)
            return candidate
        except FileExistsError:
            attempt += 1
            if attempt > 50:
                raise OSError(f"Could not find a free raw-capture file name near {path}.")


def _non_overwriting_path(path: Path) -> Path:
    """Return a path that does not exist yet, so earlier reports are never overwritten."""
    if not path.exists():
        return path
    stamp = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
    candidate = path.with_name(f"{path.stem}_{stamp}{path.suffix}")
    attempt = 1
    while candidate.exists():
        candidate = path.with_name(f"{path.stem}_{stamp}_{attempt}{path.suffix}")
        attempt += 1
    return candidate


def _load_openrouter_baseline_ro(
    app_settings: Settings,
    *,
    run_id: int = BENCHMARK_BASELINE_RUN_ID,
) -> OpenRouterBaselineSnapshot | None:
    """Read-only SQLite lookup of baseline ResearchAnalysisRun ID 5 (never writes)."""
    raw_url = str(app_settings.database_url)
    if not raw_url.startswith("sqlite:///"):
        return None
    db_path = Path(raw_url.replace("sqlite:///", "", 1))
    if not db_path.is_file():
        return None

    try:
        conn = sqlite3.connect(f"file:{db_path.resolve()}?mode=ro", uri=True)
        conn.row_factory = sqlite3.Row
    except sqlite3.Error:
        return None

    try:
        row = conn.execute(
            "SELECT id, status, provider, model, diagnostics_json, result_json "
            "FROM research_analyses WHERE id = ?",
            (run_id,),
        ).fetchone()
    except sqlite3.Error:
        return None
    finally:
        conn.close()

    if row is None:
        return None

    diag = json.loads(row["diagnostics_json"]) if row["diagnostics_json"] else {}
    res = json.loads(row["result_json"]) if row["result_json"] else {}
    usage = diag.get("usage") or {}
    attempts = diag.get("attempts") or []
    first_attempt = attempts[0] if attempts and isinstance(attempts[0], dict) else {}
    c_tok = _safe_non_negative_int(usage.get("completion_tokens"))
    r_tok = _safe_non_negative_int(usage.get("reasoning_tokens"))
    vis_tok = max(0, c_tok - r_tok) if (c_tok is not None and r_tok is not None) else c_tok
    duration_ms = diag.get("duration_ms")
    dur_sec = round(float(duration_ms) / 1000.0, 3) if isinstance(duration_ms, (int, float)) else None
    cit_audit = res.get("citation_audit") or {}
    syn = res.get("synthesis") or {}

    return OpenRouterBaselineSnapshot(
        run_id=int(row["id"]),
        status=str(row["status"]),
        provider=str(row["provider"]),
        model=diag.get("routed_model") or row["model"],
        duration_seconds=dur_sec,
        finish_reason=diag.get("finish_reason"),
        repair_attempts_used=_safe_non_negative_int(diag.get("repair_attempts_used")),
        prompt_tokens=_safe_non_negative_int(usage.get("prompt_tokens")),
        completion_tokens=c_tok,
        reasoning_tokens=r_tok,
        visible_completion_tokens=vis_tok,
        total_tokens=_safe_non_negative_int(usage.get("total_tokens")),
        output_chars=_safe_non_negative_int(first_attempt.get("output_chars")),
        all_citations_valid=cit_audit.get("all_citations_valid"),
        citations_grounded=cit_audit.get("citations_grounded"),
        cited_source_count=len(cit_audit.get("cited_source_ids") or []) if cit_audit else None,
        section_counts=_compute_section_counts(syn) if syn else {},
    )


def _create_readonly_session_factory(app_settings: Settings) -> sessionmaker[Session]:
    """Build a SQLAlchemy sessionmaker without running DDL or schema creation."""
    raw_url = str(app_settings.database_url)
    if raw_url.startswith("sqlite:///"):
        db_file = Path(raw_url.replace("sqlite:///", "", 1))
        if not db_file.is_file():
            raise FileNotFoundError(f"SQLite database not found at expected path: {db_file}")
        ro_uri = f"sqlite:///file:{db_file.resolve()}?mode=ro&uri=true"
        engine = create_engine(ro_uri, future=True)
    else:
        engine = create_engine(raw_url, future=True)
    return sessionmaker(bind=engine, autoflush=False, autocommit=False, expire_on_commit=False)


def _build_payload(requested_model: str, messages: list[dict[str, str]], max_tokens: int) -> dict[str, Any]:
    """Build the exact NVIDIA NIM request body for the thinking-disabled benchmark."""
    return {
        "model": requested_model,
        "messages": messages,
        "stream": BENCHMARK_STREAM,
        "max_tokens": max_tokens,
        "temperature": BENCHMARK_TEMPERATURE,
        "top_p": BENCHMARK_TOP_P,
        "chat_template_kwargs": dict(BENCHMARK_CHAT_TEMPLATE_KWARGS),
    }


async def run_nvidia_synthesis_benchmark_thinking_off(
    *,
    app_settings: Settings | None = None,
    nvidia_settings: NvidiaBenchmarkSettings | None = None,
    project_id: int = BENCHMARK_PROJECT_ID,
    paper_ids: list[int] | None = None,
    research_goal: str = BENCHMARK_RESEARCH_GOAL,
    include_abstract_fallback: bool = BENCHMARK_INCLUDE_ABSTRACT_FALLBACK,
    max_tokens: int = BENCHMARK_MAX_TOKENS,
    timeout_seconds: float = BENCHMARK_TIMEOUT_SECONDS,
    baseline_run_id: int = BENCHMARK_BASELINE_RUN_ID,
    capture_raw: bool = False,
    raw_output_path: Path | None = None,
    hybrid_search_service: HybridSearchService | None = None,
    session_factory_provider: Callable[[], sessionmaker[Session]] | None = None,
    transport: httpx.BaseTransport | None = None,
) -> NvidiaSynthesisBenchmarkReport:
    """Execute one isolated, read-only V1.0 synthesis benchmark with NVIDIA reasoning disabled."""
    resolved_app = app_settings or Settings(_env_file=str(BACKEND_DIR / ".env"))
    resolved_nv = nvidia_settings or NvidiaBenchmarkSettings()
    target_papers = list(BENCHMARK_PAPER_IDS if paper_ids is None else paper_ids)
    requested_model = resolved_nv.nvidia_model.strip() or DEFAULT_NVIDIA_MODEL
    endpoint_url = _build_endpoint_url(resolved_nv.nvidia_base_url or DEFAULT_NVIDIA_BASE_URL)
    secret_val = (
        resolved_nv.nvidia_api_key.get_secret_value().strip()
        if resolved_nv.nvidia_api_key is not None
        else ""
    )
    openrouter_secret = (
        resolved_app.openrouter_api_key.get_secret_value()
        if resolved_app.openrouter_api_key is not None
        else None
    )
    secrets_to_scrub: list[str | None] = [secret_val, openrouter_secret]

    baseline = _load_openrouter_baseline_ro(resolved_app, run_id=baseline_run_id)
    benchmark_config = {
        "project_id": project_id,
        "paper_ids": target_papers,
        "research_goal": research_goal,
        "include_abstract_fallback": include_abstract_fallback,
        "endpoint_url": endpoint_url,
        "requested_model": requested_model,
        "max_tokens": max_tokens,
        "stream": BENCHMARK_STREAM,
        "temperature": BENCHMARK_TEMPERATURE,
        "top_p": BENCHMARK_TOP_P,
        "chat_template_kwargs": dict(BENCHMARK_CHAT_TEMPLATE_KWARGS),
        "reasoning_disabled": True,
        "reasoning_param_sent": False,
        "timeout_seconds": timeout_seconds,
        "retries": BENCHMARK_RETRIES,
        "prompt_version": "synthesis-v1.0",
        "max_context_chars": resolved_app.research_synthesis_max_context_chars,
        "max_sources": resolved_app.research_synthesis_max_sources,
        "capture_raw": capture_raw,
    }
    raw_capture_state: dict[str, Any] = {"path": None, "error": False}

    def _build_report(
        *,
        ok: bool,
        retrieval_metrics: BenchmarkRetrievalMetrics | None,
        diag: NvidiaSynthesisDiagnostics,
        validated_synthesis: dict[str, Any] | None = None,
    ) -> NvidiaSynthesisBenchmarkReport:
        comp = BenchmarkComparisonSummary(
            baseline_available=baseline is not None,
            baseline_run_id=baseline_run_id,
            model_nvidia=diag.returned_model or diag.requested_model,
            model_openrouter=baseline.model if baseline else None,
            status_nvidia="completed" if ok else (diag.error_category or "failed"),
            status_openrouter=baseline.status if baseline else None,
            latency_seconds_nvidia=diag.response_time_seconds,
            latency_seconds_openrouter=baseline.duration_seconds if baseline else None,
            prompt_tokens_nvidia=diag.prompt_tokens,
            prompt_tokens_openrouter=baseline.prompt_tokens if baseline else None,
            completion_tokens_nvidia=diag.completion_tokens,
            completion_tokens_openrouter=baseline.completion_tokens if baseline else None,
            reasoning_tokens_nvidia=diag.reasoning_tokens,
            reasoning_tokens_openrouter=baseline.reasoning_tokens if baseline else None,
            visible_tokens_nvidia=diag.visible_completion_tokens,
            visible_tokens_openrouter=baseline.visible_completion_tokens if baseline else None,
            output_chars_nvidia=diag.output_chars,
            output_chars_openrouter=baseline.output_chars if baseline else None,
            all_seven_sections_nvidia=(
                bool(diag.sections_present) and all(diag.sections_present.values())
            ),
            all_citations_valid_nvidia=diag.citations_valid,
            all_citations_valid_openrouter=baseline.all_citations_valid if baseline else None,
            gaps_unverified_nvidia=diag.gaps_all_unverified,
        )
        return NvidiaSynthesisBenchmarkReport(
            ok=ok,
            benchmark_config=benchmark_config,
            retrieval_metrics=retrieval_metrics,
            nvidia_diagnostics=diag,
            openrouter_baseline=baseline,
            comparison_summary=comp,
            validated_synthesis=validated_synthesis,
            raw_response_path=raw_capture_state["path"],
        )

    if not secret_val:
        return _build_report(
            ok=False,
            retrieval_metrics=None,
            diag=NvidiaSynthesisDiagnostics(
                requested_model=requested_model,
                response_time_seconds=0.0,
                error_category="config_error",
                error_detail="NVIDIA_API_KEY is not configured or is empty.",
            ),
        )

    # Stage A: Reuse existing V1.0 read-only evidence retrieval, context builder, and prompt builder.
    sf_provider = session_factory_provider or (
        lambda: _create_readonly_session_factory(resolved_app)
    )
    retriever = ResearchEvidenceRetriever(
        settings=resolved_app,
        hybrid_search_service=hybrid_search_service,
        session_factory_provider=sf_provider,
    )
    context_builder = ResearchContextBuilder(settings=resolved_app)
    prompt_builder = ResearchPromptBuilder(settings=resolved_app)

    try:
        bundle = await retriever.retrieve(
            project_id,
            research_goal=research_goal,
            paper_ids=target_papers,
            include_abstract_fallback=include_abstract_fallback,
        )
        context = context_builder.build(bundle)
        llm_request, prompt_version = prompt_builder.build_request(
            bundle,
            context,
            model=requested_model,
            temperature=BENCHMARK_TEMPERATURE,
            max_tokens=max_tokens,
        )
    except Exception as exc:
        return _build_report(
            ok=False,
            retrieval_metrics=None,
            diag=NvidiaSynthesisDiagnostics(
                requested_model=requested_model,
                response_time_seconds=0.0,
                error_category="retrieval_or_prompt_error",
                error_detail=_sanitize_text(f"{type(exc).__name__}: {exc}", secrets_to_scrub),
            ),
        )

    retrieval_metrics = BenchmarkRetrievalMetrics(
        selected_paper_count=bundle.stats.selected_paper_count,
        chunked_paper_count=bundle.stats.chunked_paper_count,
        abstract_fallback_paper_count=bundle.stats.abstract_fallback_paper_count,
        insufficient_paper_count=bundle.stats.insufficient_paper_count,
        total_retrieved_sources=bundle.stats.total_retrieved_sources,
        included_source_count=context.included_source_count,
        per_paper_source_counts=dict(context.per_paper_included_counts),
        deduplicated_chunks_removed=bundle.stats.deduplicated_chunks_removed,
        truncated_source_count=context.truncated_source_count,
        context_char_count=context.total_context_chars,
        system_prompt_chars=len(llm_request.system_instruction or ""),
        user_prompt_chars=len(llm_request.prompt),
    )
    benchmark_config["prompt_version"] = prompt_version

    # Stage B: ONE direct request to NVIDIA NIM with reasoning disabled (stream=false, 0 retries).
    messages: list[dict[str, str]] = []
    if llm_request.system_instruction:
        messages.append({"role": "system", "content": llm_request.system_instruction})
    messages.append({"role": "user", "content": llm_request.prompt})

    payload = _build_payload(requested_model, messages, max_tokens)
    headers = {
        "Authorization": f"Bearer {secret_val}",
        "Content-Type": "application/json",
        "Accept": "application/json",
    }

    client_kwargs: dict[str, Any] = {"timeout": httpx.Timeout(timeout_seconds)}
    if transport is not None:
        client_kwargs["transport"] = transport

    started = time.perf_counter()
    try:
        with httpx.Client(**client_kwargs) as client:
            response = client.post(endpoint_url, headers=headers, json=payload)
    except httpx.TimeoutException as exc:
        elapsed = round(time.perf_counter() - started, 3)
        return _build_report(
            ok=False,
            retrieval_metrics=retrieval_metrics,
            diag=NvidiaSynthesisDiagnostics(
                requested_model=requested_model,
                response_time_seconds=elapsed,
                error_category="timeout",
                error_detail=_sanitize_text(
                    f"NVIDIA benchmark request timed out after {timeout_seconds:.1f}s ({type(exc).__name__}).",
                    secrets_to_scrub,
                ),
            ),
        )
    except httpx.TransportError as exc:
        elapsed = round(time.perf_counter() - started, 3)
        return _build_report(
            ok=False,
            retrieval_metrics=retrieval_metrics,
            diag=NvidiaSynthesisDiagnostics(
                requested_model=requested_model,
                response_time_seconds=elapsed,
                error_category="network_error",
                error_detail=_sanitize_text(
                    f"NVIDIA benchmark network transport error ({type(exc).__name__}).",
                    secrets_to_scrub,
                ),
            ),
        )

    elapsed = round(time.perf_counter() - started, 3)
    status = response.status_code
    if status != 200:
        upstream_msg = _extract_upstream_error(response)
        safe_upstream = _sanitize_text(upstream_msg, secrets_to_scrub) if upstream_msg else None
        if status == 401:
            category = "authentication_error"
            detail = "NVIDIA API rejected authentication credentials (HTTP 401)."
        elif status == 403:
            category = "access_restricted"
            detail = f"Access restricted for NVIDIA model or key (HTTP 403){': ' + safe_upstream if safe_upstream else '.'}"
        elif status == 404:
            category = "not_found"
            detail = f"NVIDIA endpoint or model not found (HTTP 404){': ' + safe_upstream if safe_upstream else '.'}"
        elif status == 429:
            category = "rate_limited"
            retry_after = response.headers.get("Retry-After")
            retry_note = f" Retry-After={retry_after.strip()}s." if retry_after and retry_after.strip() else ""
            detail = f"NVIDIA API rate limit exceeded (HTTP 429).{retry_note}"
        elif status >= 500:
            category = "upstream_error"
            detail = f"NVIDIA upstream service error (HTTP {status}){': ' + safe_upstream if safe_upstream else '.'}"
        else:
            category = "http_client_error"
            detail = f"NVIDIA API returned HTTP {status}{': ' + safe_upstream if safe_upstream else '.'}"

        return _build_report(
            ok=False,
            retrieval_metrics=retrieval_metrics,
            diag=NvidiaSynthesisDiagnostics(
                http_status=status,
                requested_model=requested_model,
                response_time_seconds=elapsed,
                error_category=category,
                error_detail=_sanitize_text(detail, secrets_to_scrub),
            ),
        )

    try:
        data = response.json()
    except Exception:
        return _build_report(
            ok=False,
            retrieval_metrics=retrieval_metrics,
            diag=NvidiaSynthesisDiagnostics(
                http_status=status,
                requested_model=requested_model,
                response_time_seconds=elapsed,
                error_category="unexpected_response",
                error_detail="NVIDIA API returned HTTP 200 with non-JSON response body.",
            ),
        )

    if not isinstance(data, dict):
        return _build_report(
            ok=False,
            retrieval_metrics=retrieval_metrics,
            diag=NvidiaSynthesisDiagnostics(
                http_status=status,
                requested_model=requested_model,
                response_time_seconds=elapsed,
                error_category="unexpected_response",
                error_detail="NVIDIA API response root JSON was not an object.",
            ),
        )

    returned_model = (
        data["model"].strip()
        if isinstance(data.get("model"), str) and data["model"].strip()
        else requested_model
    )
    p_tok, c_tok, r_tok, vis_tok, t_tok = _extract_usage(data.get("usage"))
    choices = data.get("choices")
    if not isinstance(choices, list) or not choices or not isinstance(choices[0], dict):
        return _build_report(
            ok=False,
            retrieval_metrics=retrieval_metrics,
            diag=NvidiaSynthesisDiagnostics(
                http_status=status,
                requested_model=requested_model,
                returned_model=returned_model,
                response_time_seconds=elapsed,
                prompt_tokens=p_tok,
                completion_tokens=c_tok,
                reasoning_tokens=r_tok,
                visible_completion_tokens=vis_tok,
                total_tokens=t_tok,
                error_category="unexpected_response",
                error_detail="NVIDIA API response missing valid choices[0] entry.",
            ),
        )

    choice0 = choices[0]
    raw_fr = choice0.get("finish_reason")
    finish_reason = raw_fr.strip() if isinstance(raw_fr, str) and raw_fr.strip() else None
    message = choice0.get("message")
    if not isinstance(message, dict):
        return _build_report(
            ok=False,
            retrieval_metrics=retrieval_metrics,
            diag=NvidiaSynthesisDiagnostics(
                http_status=status,
                requested_model=requested_model,
                returned_model=returned_model,
                response_time_seconds=elapsed,
                finish_reason=finish_reason,
                prompt_tokens=p_tok,
                completion_tokens=c_tok,
                reasoning_tokens=r_tok,
                visible_completion_tokens=vis_tok,
                total_tokens=t_tok,
                error_category="unexpected_response",
                error_detail="NVIDIA API choice did not contain a valid message object.",
            ),
        )

    raw_content = message.get("content")
    output_chars = len(raw_content) if isinstance(raw_content, str) else (0 if raw_content is None else None)

    # Optional, explicitly configured raw capture: exact visible text only, before parsing.
    if capture_raw and isinstance(raw_content, str) and raw_content.strip():
        try:
            written = _write_raw_response(raw_content, raw_output_path)
            raw_capture_state["path"] = str(written)
        except OSError:
            raw_capture_state["error"] = True
            benchmark_config["raw_capture_failed"] = True

    if not isinstance(raw_content, str) or not raw_content.strip():
        has_reasoning = bool(message.get("reasoning_content") or message.get("reasoning"))
        reason_note = "; reasoning field present without text content" if has_reasoning else ""
        return _build_report(
            ok=False,
            retrieval_metrics=retrieval_metrics,
            diag=NvidiaSynthesisDiagnostics(
                http_status=status,
                requested_model=requested_model,
                returned_model=returned_model,
                response_time_seconds=elapsed,
                finish_reason=finish_reason,
                prompt_tokens=p_tok,
                completion_tokens=c_tok,
                reasoning_tokens=r_tok,
                visible_completion_tokens=vis_tok,
                total_tokens=t_tok,
                output_chars=output_chars,
                reasoning_disabled_confirmed=False,
                error_category="empty_response",
                error_detail=(
                    f"NVIDIA returned empty generated text (finish_reason={finish_reason or 'unknown'}"
                    f"{reason_note})."
                ),
            ),
        )

    # Stage C: Strict JSON parsing, LLMSynthesisDraft schema check, and ResearchOutputValidator audit.
    recovery_warning: str | None = None
    try:
        parsed_raw, recovery_warning = _parse_first_json_object_conservative(raw_content)
    except (_StructuredParseError, json.JSONDecodeError) as exc:
        return _build_report(
            ok=False,
            retrieval_metrics=retrieval_metrics,
            diag=NvidiaSynthesisDiagnostics(
                http_status=status,
                requested_model=requested_model,
                returned_model=returned_model,
                response_time_seconds=elapsed,
                finish_reason=finish_reason,
                prompt_tokens=p_tok,
                completion_tokens=c_tok,
                reasoning_tokens=r_tok,
                visible_completion_tokens=vis_tok,
                total_tokens=t_tok,
                output_chars=output_chars,
                reasoning_disabled_confirmed=_reasoning_disabled_confirmed(raw_content, r_tok),
                valid_json=False,
                json_recovery_warning=None,
                error_category="invalid_json",
                error_detail=_sanitize_text(f"JSON extraction failed: {exc}", secrets_to_scrub),
            ),
        )

    sections_present = _check_seven_sections(parsed_raw) if isinstance(parsed_raw, dict) else {}
    try:
        draft = LLMSynthesisDraft.model_validate(parsed_raw)
    except ValidationError as exc:
        return _build_report(
            ok=False,
            retrieval_metrics=retrieval_metrics,
            diag=NvidiaSynthesisDiagnostics(
                http_status=status,
                requested_model=requested_model,
                returned_model=returned_model,
                response_time_seconds=elapsed,
                finish_reason=finish_reason,
                prompt_tokens=p_tok,
                completion_tokens=c_tok,
                reasoning_tokens=r_tok,
                visible_completion_tokens=vis_tok,
                total_tokens=t_tok,
                output_chars=output_chars,
                reasoning_disabled_confirmed=_reasoning_disabled_confirmed(raw_content, r_tok),
                valid_json=True,
                schema_valid=False,
                sections_present=sections_present,
                json_recovery_warning=recovery_warning,
                validation_warnings=([recovery_warning] if recovery_warning else []),
                error_category="schema_validation_error",
                error_detail=_sanitize_text(
                    f"LLMSynthesisDraft schema validation failed: {exc.errors()[0].get('msg') if exc.errors() else exc}",
                    secrets_to_scrub,
                ),
            ),
        )

    validator = ResearchOutputValidator()
    try:
        outcome = validator.validate_and_hydrate(
            draft,
            bundle=bundle,
            context=context,
            reject_on_invalid_citations=True,
        )
    except AppError as exc:
        # Run non-strict audit once purely to capture unknown/mismatched citation lists in diagnostics.
        audit_detail = _sanitize_text(exc.message, secrets_to_scrub)
        soft_unknown: list[str] = []
        soft_mismatched: list[str] = []
        try:
            soft = validator.validate_and_hydrate(
                draft,
                bundle=bundle,
                context=context,
                reject_on_invalid_citations=False,
            )
            soft_unknown = list(soft.citation_audit.unknown_source_ids)
            soft_mismatched = list(soft.citation_audit.paper_mismatched_source_ids)
        except Exception:
            pass
        return _build_report(
            ok=False,
            retrieval_metrics=retrieval_metrics,
            diag=NvidiaSynthesisDiagnostics(
                http_status=status,
                requested_model=requested_model,
                returned_model=returned_model,
                response_time_seconds=elapsed,
                finish_reason=finish_reason,
                prompt_tokens=p_tok,
                completion_tokens=c_tok,
                reasoning_tokens=r_tok,
                visible_completion_tokens=vis_tok,
                total_tokens=t_tok,
                output_chars=output_chars,
                reasoning_disabled_confirmed=_reasoning_disabled_confirmed(raw_content, r_tok),
                valid_json=True,
                schema_valid=True,
                citations_valid=False,
                citations_grounded=False,
                unknown_source_ids=soft_unknown,
                paper_mismatched_source_ids=soft_mismatched,
                sections_present=sections_present,
                json_recovery_warning=recovery_warning,
                validation_warnings=([recovery_warning] if recovery_warning else []),
                error_category="citation_validation_error",
                error_detail=audit_detail,
            ),
        )

    syn_dict = outcome.synthesis.model_dump(mode="json")
    gaps_unverified = all(g.is_verified_finding is False for g in outcome.synthesis.potential_research_gaps)
    lims_separated = all(item.is_ai_interpretation is True for item in outcome.synthesis.limitations.ai_interpretations)

    diag = NvidiaSynthesisDiagnostics(
        http_status=status,
        requested_model=requested_model,
        returned_model=returned_model,
        response_time_seconds=elapsed,
        finish_reason=finish_reason,
        prompt_tokens=p_tok,
        completion_tokens=c_tok,
        reasoning_tokens=r_tok,
        visible_completion_tokens=vis_tok,
        total_tokens=t_tok,
        output_chars=output_chars,
        reasoning_disabled_confirmed=_reasoning_disabled_confirmed(raw_content, r_tok),
        valid_json=True,
        schema_valid=True,
        citations_valid=outcome.citation_audit.all_citations_valid,
        citations_grounded=outcome.citation_audit.citations_grounded,
        cited_source_ids=list(outcome.citation_audit.cited_source_ids),
        unknown_source_ids=list(outcome.citation_audit.unknown_source_ids),
        paper_mismatched_source_ids=list(outcome.citation_audit.paper_mismatched_source_ids),
        gaps_all_unverified=gaps_unverified,
        limitations_separated=lims_separated,
        sections_present=_check_seven_sections(syn_dict),
        section_counts=_compute_section_counts(syn_dict),
        json_recovery_warning=recovery_warning,
        validation_warnings=list(outcome.warnings) + ([recovery_warning] if recovery_warning else []),
    )
    return _build_report(
        ok=True,
        retrieval_metrics=retrieval_metrics,
        diag=diag,
        validated_synthesis=syn_dict,
    )


def main() -> int:
    """CLI entrypoint executing one isolated NVIDIA V1.0 synthesis benchmark with reasoning off."""
    parser = argparse.ArgumentParser(
        description="Isolated NVIDIA V1.0 synthesis benchmark (chat_template_kwargs enable_thinking=false)"
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT_PATH,
        help=(
            "Path to save the sanitized JSON benchmark report. "
            f"Default: {DEFAULT_OUTPUT_PATH}"
        ),
    )
    parser.add_argument(
        "--no-save",
        action="store_true",
        help="Print the report only and do not write it to disk.",
    )
    parser.add_argument(
        "--capture-raw",
        action="store_true",
        help=(
            "Save the exact visible model response to a separate file under "
            f"{RAW_CAPTURE_DIR}. Off by default. Never saves keys or reasoning text."
        ),
    )
    parser.add_argument(
        "--raw-output",
        type=Path,
        default=None,
        help="Optional explicit raw-capture file path. Existing files are never overwritten.",
    )
    args = parser.parse_args()

    if args.raw_output is not None and not args.capture_raw:
        parser.error("--raw-output requires --capture-raw.")
    if args.raw_output is not None:
        try:
            args.raw_output.resolve().relative_to(RAW_CAPTURE_DIR.resolve())
        except ValueError:
            parser.error(f"--raw-output must be inside {RAW_CAPTURE_DIR}.")

    report = asyncio.run(
        run_nvidia_synthesis_benchmark_thinking_off(
            capture_raw=args.capture_raw,
            raw_output_path=args.raw_output,
        )
    )
    rendered = json.dumps(report.model_dump(mode="json"), indent=2)
    if not args.no_save:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        target = _non_overwriting_path(args.output)
        if target != args.output:
            print(f"Report target already exists; saved a new file instead: {target}")
        target.write_text(rendered + "\n", encoding="utf-8")
        print(f"Benchmark report saved to: {target}")
    print(rendered)
    if report.raw_response_path:
        print(f"Raw visible response saved to: {report.raw_response_path}")
    return 0 if report.ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
