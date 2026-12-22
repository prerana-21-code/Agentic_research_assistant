"""Orchestration service coordinating academic collectors, deduplication, and persistence."""

import asyncio
from collections.abc import Callable
from dataclasses import dataclass
from urllib.parse import quote, quote_plus

from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session, sessionmaker
from starlette.concurrency import run_in_threadpool

from app.collectors.base import (
    BaseCollector,
    CollectorPageResult,
    CollectorSearchParams,
    NormalizedPaper,
)
from app.collectors.deduplicator import DeduplicationResult, PaperDeduplicator
from app.collectors.openalex import OpenAlexCollector
from app.collectors.semantic_scholar import SemanticScholarCollector
from app.core.config import Settings, get_settings
from app.core.exceptions import (
    AppError,
    CollectorConfigurationError,
    ExternalAPIError,
)
from app.core.logging import get_logger
from app.database.repositories import PaperRepository, ProjectRepository
from app.database.session import get_session_factory
from app.schemas.collector import (
    CollectedPaperResult,
    PaperCollectResponse,
    PaperSearchRequest,
    PaperSearchResponse,
    PreviewPaperItem,
    ProjectCollectRequest,
    SourceCollectionStatus,
)
from app.schemas.paper import ProjectPaperResponse

logger = get_logger(__name__)


@dataclass
class _SourceFetchOutcome:
    """Internal outcome for a single source across one or more fetched pages."""

    status: SourceCollectionStatus
    items: list[NormalizedPaper]
    config_error: CollectorConfigurationError | None = None


class PaperCollectionService:
    """Coordinates OpenAlex and Semantic Scholar collection without blocking the event loop."""

    def __init__(
        self,
        settings: Settings | None = None,
        *,
        session_factory_provider: Callable[[], sessionmaker[Session]] = get_session_factory,
        collectors: dict[str, BaseCollector] | None = None,
        deduplicator: PaperDeduplicator | None = None,
    ) -> None:
        self.settings = settings or get_settings()
        self._session_factory_provider = session_factory_provider
        self.collectors: dict[str, BaseCollector] = collectors or {
            "openalex": OpenAlexCollector(settings=self.settings),
            "semantic_scholar": SemanticScholarCollector(settings=self.settings),
        }
        self.deduplicator = deduplicator or PaperDeduplicator()

    def _sanitize_error(self, exc: Exception) -> str:
        """Strip configured API keys or emails from any error message."""
        if isinstance(exc, AppError):
            raw = exc.message
        else:
            raw = f"Unexpected collector failure ({type(exc).__name__})."

        for secret in (
            self.settings.openalex_api_key,
            self.settings.semantic_scholar_api_key,
            self.settings.openalex_email,
        ):
            if secret:
                for variant in {secret, quote(secret, safe=""), quote_plus(secret)}:
                    if variant:
                        raw = raw.replace(variant, "[REDACTED]")
        return raw

    def _source_page_cap(self, source_name: str) -> int:
        if source_name == "openalex":
            return self.settings.openalex_per_page_max
        if source_name == "semantic_scholar":
            return self.settings.semantic_scholar_page_max
        return 100

    async def _fetch_single_page_outcome(
        self,
        source_name: str,
        params: CollectorSearchParams,
    ) -> _SourceFetchOutcome:
        collector = self.collectors.get(source_name)
        if collector is None:
            err = CollectorConfigurationError(f"Unsupported paper source '{source_name}'.")
            return _SourceFetchOutcome(
                status=SourceCollectionStatus(
                    source=source_name,
                    ok=False,
                    error=self._sanitize_error(err),
                ),
                items=[],
                config_error=err,
            )

        try:
            page_result: CollectorPageResult = await collector.fetch_page(params)
            return _SourceFetchOutcome(
                status=SourceCollectionStatus(
                    source=source_name,
                    ok=True,
                    fetched_count=len(page_result.items),
                    pages_fetched=1,
                    total_available=page_result.total_available,
                    has_more=page_result.has_more,
                    next_page=page_result.next_page,
                    next_offset=page_result.next_offset,
                    next_cursor=page_result.next_cursor,
                ),
                items=page_result.items,
            )
        except CollectorConfigurationError as exc:
            sanitized = self._sanitize_error(exc)
            logger.warning("Configuration error in %s: %s", source_name, sanitized)
            return _SourceFetchOutcome(
                status=SourceCollectionStatus(
                    source=source_name,
                    ok=False,
                    error=sanitized,
                ),
                items=[],
                config_error=exc,
            )
        except Exception as exc:
            sanitized = self._sanitize_error(exc)
            logger.warning("Collection error in %s: %s", source_name, sanitized)
            return _SourceFetchOutcome(
                status=SourceCollectionStatus(
                    source=source_name,
                    ok=False,
                    error=sanitized,
                ),
                items=[],
            )

    async def _fetch_paginated_source_outcome(
        self,
        *,
        source_name: str,
        query: str,
        year_from: int | None,
        year_to: int | None,
        max_papers: int,
    ) -> _SourceFetchOutcome:
        collector = self.collectors.get(source_name)
        if collector is None:
            err = CollectorConfigurationError(f"Unsupported paper source '{source_name}'.")
            return _SourceFetchOutcome(
                status=SourceCollectionStatus(
                    source=source_name,
                    ok=False,
                    error=self._sanitize_error(err),
                ),
                items=[],
                config_error=err,
            )

        collected: list[NormalizedPaper] = []
        pages_fetched = 0
        page = 1
        offset: int | None = 0 if source_name == "semantic_scholar" else None
        cursor: str | None = None
        last_page_result: CollectorPageResult | None = None
        page_cap = self._source_page_cap(source_name)
        max_pages = self.settings.collector_max_pages_per_source
        partial_error: str | None = None
        config_error: CollectorConfigurationError | None = None

        while len(collected) < max_papers and pages_fetched < max_pages:
            remaining = max_papers - len(collected)
            per_page = min(remaining, page_cap, 100)
            params = CollectorSearchParams(
                query=query,
                year_from=year_from,
                year_to=year_to,
                page=page,
                per_page=per_page,
                offset=offset,
                cursor=cursor,
            )

            try:
                page_result = await collector.fetch_page(params)
            except CollectorConfigurationError as exc:
                config_error = exc
                partial_error = self._sanitize_error(exc)
                logger.warning("Configuration error in %s: %s", source_name, partial_error)
                break
            except Exception as exc:
                partial_error = self._sanitize_error(exc)
                logger.warning("Paginated fetch error in %s: %s", source_name, partial_error)
                break

            pages_fetched += 1
            last_page_result = page_result
            if not page_result.items:
                break

            collected.extend(page_result.items[:remaining])
            if len(collected) >= max_papers or not page_result.has_more:
                break

            page = page_result.next_page or (page + 1)
            offset = page_result.next_offset
            cursor = page_result.next_cursor

        succeeded = pages_fetched > 0 and (partial_error is None or len(collected) > 0)
        status = SourceCollectionStatus(
            source=source_name,
            ok=succeeded,
            fetched_count=len(collected),
            pages_fetched=pages_fetched,
            total_available=last_page_result.total_available if last_page_result else None,
            has_more=last_page_result.has_more if last_page_result else False,
            next_page=last_page_result.next_page if last_page_result else None,
            next_offset=last_page_result.next_offset if last_page_result else None,
            next_cursor=last_page_result.next_cursor if last_page_result else None,
            error=partial_error,
        )
        return _SourceFetchOutcome(
            status=status,
            items=collected[:max_papers],
            config_error=config_error if not succeeded else None,
        )

    @staticmethod
    def _raise_if_total_failure(outcomes: list[_SourceFetchOutcome]) -> None:
        if any(outcome.status.ok for outcome in outcomes):
            return
        if all(outcome.config_error is not None for outcome in outcomes):
            messages = "; ".join(
                f"{o.status.source}: {o.status.error}" for o in outcomes if o.status.error
            )
            raise CollectorConfigurationError(messages)
        summary = "; ".join(
            f"{o.status.source}: {o.status.error}" for o in outcomes if o.status.error
        )
        raise ExternalAPIError(f"All requested paper sources failed ({summary}).", status_code=502)

    async def search_preview(self, request: PaperSearchRequest) -> PaperSearchResponse:
        """Run a stateless preview search across sources without touching SQLite."""
        tasks = [
            self._fetch_single_page_outcome(
                source_name,
                CollectorSearchParams(
                    query=request.query,
                    year_from=request.year_from,
                    year_to=request.year_to,
                    page=request.page,
                    per_page=request.per_page,
                    cursor=request.cursor if source_name == "openalex" else None,
                ),
            )
            for source_name in request.sources
        ]
        outcomes = await asyncio.gather(*tasks)
        self._raise_if_total_failure(outcomes)

        all_items: list[NormalizedPaper] = []
        statuses: list[SourceCollectionStatus] = []
        for outcome in outcomes:
            statuses.append(outcome.status)
            all_items.extend(outcome.items)

        dedup = self.deduplicator.deduplicate_batch(all_items)
        preview_items = [
            PreviewPaperItem(
                **entry.paper.model_dump(),
                merged_count=entry.merged_count,
                potential_title_duplicate_indices=entry.potential_title_duplicate_indices,
            )
            for entry in dedup.items
        ]
        partial_failure = any((not s.ok) or (s.error is not None) for s in statuses)

        return PaperSearchResponse(
            query=request.query,
            page=request.page,
            per_page=request.per_page,
            total_raw=dedup.total_input,
            total_deduplicated=dedup.total_unique,
            duplicates_merged=dedup.duplicates_merged,
            title_warning_count=dedup.title_warning_count,
            partial_failure=partial_failure,
            source_statuses=statuses,
            papers=preview_items,
        )

    def _load_project_defaults(self, project_id: int) -> dict:
        """Read project preferences in a short-lived DB session and close immediately."""
        session_factory = self._session_factory_provider()
        with session_factory() as db:
            project = ProjectRepository(db).get_by_id(project_id)
            return {
                "research_topic": project.research_topic,
                "year_from": project.year_from,
                "year_to": project.year_to,
                "preferred_sources": list(project.preferred_sources or []),
                "max_papers": project.max_papers,
            }

    def _persist_collection_batch(
        self,
        *,
        project_id: int,
        query: str,
        sources_used: list[str],
        year_from: int | None,
        year_to: int | None,
        max_papers_per_source: int,
        dedup: DeduplicationResult,
    ) -> tuple[int, list[CollectedPaperResult], int, int]:
        """Persist canonical papers, PaperSource rows, SelectedPaper links, and SearchHistory."""
        session_factory = self._session_factory_provider()
        with session_factory() as db:
            try:
                project_repo = ProjectRepository(db)
                paper_repo = PaperRepository(db)

                existing_title_map = paper_repo.find_existing_title_map(
                    [entry.paper.normalized_title for entry in dedup.items]
                )
                self.deduplicator.annotate_existing_title_signals(dedup, existing_title_map)

                newly_created_count = 0
                newly_linked_count = 0
                persisted_entries: list[
                    tuple[int, bool, bool, list[int], list[int]]
                ] = []

                for entry in dedup.items:
                    p = entry.paper
                    canonical, created_paper = paper_repo.upsert_canonical_paper_in_tx(
                        title=p.title,
                        normalized_title=p.normalized_title,
                        authors=p.authors,
                        abstract=p.abstract,
                        doi=p.doi,
                        publication_year=p.publication_year,
                        venue=p.venue,
                        primary_source=p.primary_source,
                        primary_source_paper_id=p.primary_source_paper_id,
                        url=p.url,
                        pdf_url=p.pdf_url,
                        is_open_access=p.is_open_access,
                        sources=[src.model_dump() for src in p.sources],
                    )
                    if created_paper:
                        newly_created_count += 1

                    # Default newly associated papers to is_selected=False while preserving
                    # existing user selection choices on repeated collection runs.
                    _link, created_link = paper_repo.ensure_project_link_in_tx(
                        project_id=project_id,
                        paper_id=canonical.id,
                        default_is_selected=False,
                    )
                    if created_link:
                        newly_linked_count += 1

                    persisted_entries.append(
                        (
                            canonical.id,
                            created_paper,
                            created_link,
                            entry.potential_title_duplicate_indices,
                            entry.potential_existing_paper_ids,
                        )
                    )

                history = project_repo.add_search_history(
                    project_id=project_id,
                    query=query,
                    source=",".join(sources_used),
                    filters={
                        "year_from": year_from,
                        "year_to": year_to,
                        "max_papers_per_source": max_papers_per_source,
                        "sources": sources_used,
                    },
                    results_count=dedup.total_unique,
                    commit=False,
                )

                db.commit()

                results: list[CollectedPaperResult] = []
                for (
                    paper_id,
                    created_paper,
                    created_link,
                    title_dup_indices,
                    existing_dup_ids,
                ) in persisted_entries:
                    loaded_link = paper_repo.get_project_paper(project_id, paper_id)
                    results.append(
                        CollectedPaperResult(
                            project_paper=ProjectPaperResponse.model_validate(loaded_link),
                            newly_created_paper=created_paper,
                            newly_linked_to_project=created_link,
                            potential_title_duplicate_indices=title_dup_indices,
                            potential_existing_paper_ids=[
                                pid for pid in existing_dup_ids if pid != paper_id
                            ],
                        )
                    )

                return history.id, results, newly_created_count, newly_linked_count
            except SQLAlchemyError:
                db.rollback()
                raise
            except Exception:
                db.rollback()
                raise

    async def collect_for_project(
        self,
        project_id: int,
        request: ProjectCollectRequest,
    ) -> PaperCollectResponse:
        """Collect papers across sources up to per-source limits and persist to SQLite."""
        project_defaults = await run_in_threadpool(
            self._load_project_defaults, project_id
        )

        effective_query = request.query or project_defaults["research_topic"]
        effective_year_from = (
            request.year_from
            if request.year_from is not None
            else project_defaults["year_from"]
        )
        effective_year_to = (
            request.year_to
            if request.year_to is not None
            else project_defaults["year_to"]
        )
        if (
            effective_year_from is not None
            and effective_year_to is not None
            and effective_year_from > effective_year_to
        ):
            raise AppError(
                "year_from must be less than or equal to year_to.",
                status_code=422,
            )

        if request.sources is not None:
            effective_sources = list(request.sources)
        else:
            preferred = [
                src
                for src in project_defaults["preferred_sources"]
                if src in self.collectors
            ]
            effective_sources = preferred or ["openalex", "semantic_scholar"]

        effective_limit = request.max_papers_per_source or project_defaults["max_papers"]

        tasks = [
            self._fetch_paginated_source_outcome(
                source_name=source_name,
                query=effective_query,
                year_from=effective_year_from,
                year_to=effective_year_to,
                max_papers=effective_limit,
            )
            for source_name in effective_sources
        ]
        outcomes = await asyncio.gather(*tasks)
        self._raise_if_total_failure(outcomes)

        all_items: list[NormalizedPaper] = []
        statuses: list[SourceCollectionStatus] = []
        for outcome in outcomes:
            statuses.append(outcome.status)
            all_items.extend(outcome.items)

        dedup = self.deduplicator.deduplicate_batch(all_items)

        (
            search_history_id,
            collected_results,
            newly_created_papers,
            newly_linked_to_project,
        ) = await run_in_threadpool(
            self._persist_collection_batch,
            project_id=project_id,
            query=effective_query,
            sources_used=effective_sources,
            year_from=effective_year_from,
            year_to=effective_year_to,
            max_papers_per_source=effective_limit,
            dedup=dedup,
        )

        partial_failure = any((not s.ok) or (s.error is not None) for s in statuses)

        return PaperCollectResponse(
            project_id=project_id,
            search_history_id=search_history_id,
            query=effective_query,
            max_papers_per_source=effective_limit,
            total_fetched=dedup.total_input,
            unique_papers_count=dedup.total_unique,
            duplicates_merged=dedup.duplicates_merged,
            title_warning_count=dedup.title_warning_count,
            newly_created_papers=newly_created_papers,
            newly_linked_to_project=newly_linked_to_project,
            partial_failure=partial_failure,
            source_statuses=statuses,
            collected_papers=collected_results,
        )
