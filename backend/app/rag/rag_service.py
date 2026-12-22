"""Core RAG orchestration connecting HybridSearch, ContextBuilder, PromptBuilder, and LLMProvider."""

import re
from urllib.parse import quote, quote_plus

from app.core.config import PROJECT_ROOT, Settings, get_settings
from app.core.exceptions import (
    ContextBuildError,
    LLMConfigurationError,
    LLMProviderError,
    NotFoundError,
    RAGError,
)
from app.core.logging import get_logger
from app.llm import BaseLLMProvider, create_llm_provider
from app.rag.context_builder import ContextBuilder
from app.rag.prompt_builder import PromptBuilder
from app.rag.schemas import (
    CitationValidationSummary,
    PreparedContext,
    RAGRequest,
    RAGResponse,
    RAGRetrievalDiagnostics,
    RAGSourceRecord,
    RAGSourceReference,
)
from app.retrieval.hybrid_search import HybridSearchService
from app.schemas.retrieval import HybridSearchRequest

logger = get_logger(__name__)

_BRACKET_BLOCK_RE = re.compile(r"\[([^\[\]]+)\]")
_SOURCE_ID_RE = re.compile(r"\bS(\d+)\b")
_ABS_WIN_PATH_RE = re.compile(r"[A-Za-z]:\\[^\s'\"]+")
_ABS_UNIX_PATH_RE = re.compile(r"/(?:home|Users|var|tmp|etc|opt|srv)/[^\s'\"]+")
_BEARER_TOKEN_RE = re.compile(r"(Bearer\s+)[A-Za-z0-9._\-]+", re.IGNORECASE)


def validate_answer_citations(
    answer: str,
    source_map: dict[str, RAGSourceRecord],
) -> CitationValidationSummary:
    """Extract [S#] citations from generated text and verify each exists in source_map.

    Note: This verifies source-ID mapping integrity only (`verified_claims=False`),
    not semantic claim-level entailment.
    """
    cited: list[str] = []
    unknown: list[str] = []
    seen_cited: set[str] = set()
    seen_unknown: set[str] = set()

    for block_match in _BRACKET_BLOCK_RE.finditer(answer or ""):
        inner = block_match.group(1)
        for id_match in _SOURCE_ID_RE.finditer(inner):
            sid = f"S{int(id_match.group(1))}"
            if sid in source_map:
                if sid not in seen_cited:
                    seen_cited.add(sid)
                    cited.append(sid)
            else:
                if sid not in seen_unknown:
                    seen_unknown.add(sid)
                    unknown.append(sid)

    return CitationValidationSummary(
        cited_source_ids=cited,
        unknown_source_ids=unknown,
        all_citations_valid=len(unknown) == 0,
        citations_grounded=bool(cited) and len(unknown) == 0,
        verified_claims=False,
    )


def _to_source_reference(record: RAGSourceRecord) -> RAGSourceReference:
    """Map an internal RAGSourceRecord to trusted RAGSourceReference provenance."""
    return RAGSourceReference(
        source_id=record.source_id,
        chunk_id=record.chunk_id,
        paper_id=record.paper_id,
        chunk_index=record.chunk_index,
        title=record.title,
        doi=record.doi,
        publication_year=record.publication_year,
        page_start=record.page_start,
        page_end=record.page_end,
        retrieval_rank=record.rank,
        bm25_rank=record.bm25_rank,
        bm25_score=record.bm25_score,
        semantic_rank=record.semantic_rank,
        semantic_score=record.semantic_score,
        rrf_score=record.rrf_score,
        is_truncated=record.is_truncated,
    )


class RAGService:
    """Coordinates retrieval, context assembly, prompt construction, and LLM generation."""

    def __init__(
        self,
        settings: Settings | None = None,
        *,
        hybrid_search_service: HybridSearchService | None = None,
        context_builder: ContextBuilder | None = None,
        prompt_builder: PromptBuilder | None = None,
        llm_provider: BaseLLMProvider | None = None,
    ) -> None:
        self.settings = settings or get_settings()
        self.hybrid_search_service = hybrid_search_service or HybridSearchService(
            settings=self.settings
        )
        self.context_builder = context_builder or ContextBuilder(settings=self.settings)
        self.prompt_builder = prompt_builder or PromptBuilder(settings=self.settings)
        self.llm_provider = llm_provider or create_llm_provider(settings=self.settings)

    def _sanitize_error(self, message: str | None) -> str:
        """Remove local filesystem paths and configured secrets from surfaced errors."""
        if not message:
            return "Unexpected error"
        cleaned = _BEARER_TOKEN_RE.sub(r"\1[REDACTED]", str(message))
        for prefix in (
            str(self.settings.data_dir.resolve()),
            str(self.settings.data_dir),
            str(PROJECT_ROOT.resolve()),
            str(PROJECT_ROOT),
        ):
            if prefix:
                cleaned = cleaned.replace(prefix, "<data>")

        cleaned = _ABS_WIN_PATH_RE.sub("<path>", cleaned)
        cleaned = _ABS_UNIX_PATH_RE.sub("<path>", cleaned)

        openrouter_key = (
            self.settings.openrouter_api_key.get_secret_value()
            if self.settings.openrouter_api_key is not None
            else None
        )
        for secret in (
            self.settings.openalex_api_key,
            self.settings.semantic_scholar_api_key,
            self.settings.openalex_email,
            openrouter_key,
        ):
            if secret:
                for variant in {secret, quote(secret, safe=""), quote_plus(secret)}:
                    if variant:
                        cleaned = cleaned.replace(variant, "[REDACTED]")
        return cleaned

    @staticmethod
    def _build_insufficient_evidence_response(
        *,
        request: RAGRequest,
        provider: BaseLLMProvider,
        diagnostics: RAGRetrievalDiagnostics,
        prompt_version: str,
        reason: str,
    ) -> RAGResponse:
        """Build controlled no-evidence RAGResponse without invoking the LLM."""
        resolved_model = request.model or provider.default_model
        return RAGResponse(
            project_id=request.project_id,
            question=request.question,
            answer=reason,
            has_sufficient_evidence=False,
            sources=[],
            citation_validation=CitationValidationSummary(
                cited_source_ids=[],
                unknown_source_ids=[],
                all_citations_valid=True,
                citations_grounded=False,
                verified_claims=False,
            ),
            retrieval_diagnostics=diagnostics,
            provider=provider.provider_name,
            model=resolved_model,
            is_mock=(provider.provider_name == "mock"),
            usage=None,
            prompt_version=prompt_version,
        )

    async def answer_question(self, request: RAGRequest) -> RAGResponse:
        """Execute end-to-end RAG synthesis scoped to selected papers of a project."""
        if not isinstance(request, RAGRequest):
            raise RAGError(
                f"Expected RAGRequest instance, got {type(request).__name__}.",
                status_code=400,
            )

        candidate_top_k = (
            request.candidate_top_k
            if request.candidate_top_k is not None
            else self.settings.hybrid_default_candidate_top_k
        )
        top_k = (
            request.top_k
            if request.top_k is not None
            else self.settings.retrieval_default_top_k
        )
        rrf_k = (
            request.rrf_k
            if request.rrf_k is not None
            else self.settings.hybrid_default_rrf_k
        )

        # Step 1: Retrieve fused hybrid evidence directly (zero self-HTTP calls).
        hybrid_req = HybridSearchRequest(
            query=request.question,
            candidate_top_k=candidate_top_k,
            top_k=top_k,
            rrf_k=rrf_k,
            paper_ids=request.paper_ids,
        )
        try:
            hybrid_resp = await self.hybrid_search_service.hybrid_search(
                request.project_id,
                hybrid_req,
            )
        except NotFoundError:
            raise
        except Exception as exc:
            logger.warning(
                "RAG retrieval stage failed for project_id=%d (%s)",
                request.project_id,
                type(exc).__name__,
            )
            status = getattr(exc, "status_code", 500)
            raise RAGError(
                f"RAG retrieval failed: {self._sanitize_error(str(exc))}",
                status_code=status if isinstance(status, int) else 500,
            ) from exc

        # Step 2: Short-circuit cleanly if retrieval found zero evidence.
        if not hybrid_resp.results:
            diagnostics = RAGRetrievalDiagnostics(
                candidate_top_k=hybrid_resp.candidate_top_k,
                top_k=hybrid_resp.top_k,
                rrf_k=hybrid_resp.rrf_k,
                bm25_candidate_count=hybrid_resp.bm25_candidate_count,
                semantic_candidate_count=hybrid_resp.semantic_candidate_count,
                hybrid_result_count=0,
                searched_paper_count=hybrid_resp.searched_paper_count,
                included_source_count=0,
                excluded_source_count=0,
            )
            return self._build_insufficient_evidence_response(
                request=request,
                provider=self.llm_provider,
                diagnostics=diagnostics,
                prompt_version=self.prompt_builder.prompt_version,
                reason=(
                    "Insufficient evidence: no relevant research chunks were retrieved from "
                    "the selected papers in this project to answer the question."
                ),
            )

        # Step 3: Assemble deduplicated, bounded context preserving full provenance.
        try:
            prepared: PreparedContext = self.context_builder.build(
                hybrid_resp,
                max_context_chars=request.max_context_chars,
                max_sources=request.max_sources,
            )
        except ContextBuildError as exc:
            logger.warning(
                "RAG context builder failed for project_id=%d: %s",
                request.project_id,
                exc.message,
            )
            raise RAGError(
                f"RAG context construction failed: {self._sanitize_error(exc.message)}",
                status_code=exc.status_code,
            ) from exc
        except Exception as exc:
            raise RAGError(
                f"RAG context construction failed ({type(exc).__name__}): {self._sanitize_error(str(exc))}",
                status_code=500,
            ) from exc

        diagnostics = RAGRetrievalDiagnostics(
            candidate_top_k=hybrid_resp.candidate_top_k,
            top_k=hybrid_resp.top_k,
            rrf_k=hybrid_resp.rrf_k,
            bm25_candidate_count=hybrid_resp.bm25_candidate_count,
            semantic_candidate_count=hybrid_resp.semantic_candidate_count,
            hybrid_result_count=hybrid_resp.total_results,
            searched_paper_count=hybrid_resp.searched_paper_count,
            included_source_count=prepared.included_source_count,
            excluded_source_count=len(prepared.excluded_sources),
            duplicate_chunks_removed=prepared.duplicate_count,
            truncated_source_count=prepared.truncated_count,
            context_char_count=prepared.total_context_chars,
            excluded_sources=list(prepared.excluded_sources),
        )

        if not prepared.sources:
            return self._build_insufficient_evidence_response(
                request=request,
                provider=self.llm_provider,
                diagnostics=diagnostics,
                prompt_version=self.prompt_builder.prompt_version,
                reason=(
                    "Insufficient evidence: retrieved chunks could not fit within the configured "
                    "context budget."
                ),
            )

        # Step 4: Construct hardened system/user LLMRequest.
        try:
            llm_request, prompt_version = self.prompt_builder.build_request(
                request.question,
                prepared,
                model=request.model,
                temperature=request.temperature,
                max_tokens=request.max_tokens,
                metadata={"project_id": request.project_id},
            )
        except ContextBuildError as exc:
            raise RAGError(
                f"RAG prompt construction failed: {self._sanitize_error(exc.message)}",
                status_code=exc.status_code,
            ) from exc

        # Step 5: Invoke LLM provider without holding SQLite sessions open.
        try:
            llm_response = await self.llm_provider.generate(llm_request)
        except (LLMProviderError, LLMConfigurationError) as exc:
            logger.warning(
                "RAG generation failed for project_id=%d via provider '%s' (HTTP %d)",
                request.project_id,
                self.llm_provider.provider_name,
                exc.status_code,
            )
            raise RAGError(
                f"RAG LLM generation failed: {self._sanitize_error(exc.message)}",
                status_code=exc.status_code,
            ) from exc
        except Exception as exc:
            raise RAGError(
                f"RAG LLM generation failed ({type(exc).__name__}): {self._sanitize_error(str(exc))}",
                status_code=502,
            ) from exc

        # Step 6: Deterministically audit [S#] references against trusted retrieved map.
        citation_summary = validate_answer_citations(
            llm_response.text,
            prepared.source_map,
        )
        trusted_sources = [_to_source_reference(src) for src in prepared.sources]

        return RAGResponse(
            project_id=request.project_id,
            question=request.question,
            answer=llm_response.text,
            has_sufficient_evidence=True,
            sources=trusted_sources,
            citation_validation=citation_summary,
            retrieval_diagnostics=diagnostics,
            provider=llm_response.provider,
            model=llm_response.model,
            is_mock=llm_response.is_mock,
            usage=llm_response.usage,
            prompt_version=prompt_version,
        )
