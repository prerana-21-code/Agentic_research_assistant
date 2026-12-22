"""Tests for Module 9 Phase 4C.2: WorkflowRun persistence, API routes, and initial chunk limit."""

import asyncio
import json
from pathlib import Path

import httpx
from fastapi.testclient import TestClient
from sqlalchemy import select
from sqlalchemy.orm import sessionmaker

from app.agents import ResearchOrchestrator
from app.api.deps import get_research_orchestrator
from app.core.config import Settings, get_settings
from app.core.exceptions import NotFoundError
from app.database.models import Paper, PaperDocument, ResearchProject, SelectedPaper, WorkflowRun
from app.database.repositories import WorkflowRepository
from app.database.session import configure_database, get_session_factory, init_db
from app.ingestion.chunker import ChunkPaperMetadata, SentenceChunker
from app.ingestion.text_cleaner import CleanedPage
from app.llm import MockProvider, OpenRouterProvider
from app.llm.base import BaseLLMProvider
from app.main import create_app
from app.schemas.llm import LLMRequest


def _setup_test_app_and_project(
    tmp_path: Path,
    *,
    paper_specs: list[dict],
    max_initial_chunks_per_paper: int = 25,
    chunk_max_chars: int = 1000,
    chunk_min_chars: int = 100,
    openrouter_api_key: str | None = None,
) -> tuple[Settings, sessionmaker, int]:
    """Create isolated SQLite DB, chunk files, and project without touching dev DB."""
    settings = Settings(
        _env_file=None,
        data_dir=tmp_path / "data",
        openrouter_api_key=openrouter_api_key,  # type: ignore[arg-type]
        chunk_max_chars=chunk_max_chars,
        chunk_min_chars=chunk_min_chars,
        chunk_overlap_sentences=0,
        workflow_max_initial_chunks_per_paper=max_initial_chunks_per_paper,
        workflow_max_repair_attempts=0,
    )
    init_db(database_url=settings.database_url)
    configure_database(settings.database_url)
    session_factory = get_session_factory()
    chunker = SentenceChunker(settings=settings)

    with session_factory() as db:
        project = ResearchProject(
            name="Agentic Workflow API Project",
            research_topic="Compare RAG architectures",
        )
        db.add(project)
        db.flush()

        for spec in paper_specs:
            paper = Paper(
                title=spec["title"],
                normalized_title=spec["title"].lower(),
                authors=spec.get("authors", ["Researcher One"]),
                abstract=spec.get("abstract"),
                doi=spec.get("doi"),
                publication_year=spec.get("year", 2024),
                source=spec.get("source", "openalex"),
            )
            db.add(paper)
            db.flush()

            db.add(
                SelectedPaper(
                    project_id=project.id,
                    paper_id=paper.id,
                    is_selected=spec.get("is_selected", True),
                )
            )

            chunks_text = spec.get("chunks")
            if chunks_text:
                pages = [
                    CleanedPage(page_number=idx + 1, text=txt, char_count=len(txt))
                    for idx, txt in enumerate(chunks_text)
                ]
                chunks = chunker.chunk_pages(
                    pages,
                    metadata=ChunkPaperMetadata(
                        paper_id=paper.id,
                        title=paper.title,
                        doi=paper.doi,
                        publication_year=paper.publication_year,
                        source=paper.source,
                    ),
                )
                _, rel_path = chunker.write_chunks_jsonl(paper.id, chunks)
                db.add(
                    PaperDocument(
                        paper_id=paper.id,
                        download_status="downloaded",
                        extraction_status="extracted",
                        cleaning_status="cleaned",
                        chunking_status="chunked",
                        chunks_file_path=rel_path,
                        chunk_count=len(chunks),
                    )
                )

        db.commit()
        return settings, session_factory, project.id


def test_workflow_repository_crud_and_project_fk_cascade(tmp_path: Path) -> None:
    """Tests WorkflowRun create, get, paginated list, delete isolation, and project ON DELETE CASCADE."""
    settings, session_factory, project_id = _setup_test_app_and_project(
        tmp_path,
        paper_specs=[{"title": "Preserved Paper", "chunks": ["Paper chunk remains after workflow delete."]}],
        openrouter_api_key="sk-or-secret-repo-test",
    )

    with session_factory() as db:
        repo = WorkflowRepository(db)

        # Create 3 runs verifying secret & path sanitization on persistence.
        run_1 = repo.create(
            project_id=project_id,
            status="completed",
            query_focus=f"Goal 1 with Bearer sk-or-secret-repo-test at {tmp_path / 'secret.txt'}",
            provider="mock",
            model="mock-research-llm",
            is_mock=True,
            selected_paper_count=1,
            result_json={"note": "Bearer sk-or-secret-repo-test"},
            warnings_json=[f"Warning at {tmp_path / 'chunk.jsonl'}"],
            diagnostics_json={"models_used": ["mock-research-llm"]},
            settings=settings,
        )
        run_2 = repo.create(
            project_id=project_id,
            status="partial_failure",
            query_focus="Goal 2",
            provider="mock",
            model="mock-research-llm",
            is_mock=True,
            selected_paper_count=2,
            settings=settings,
        )
        run_3 = repo.create(
            project_id=project_id,
            status="insufficient_evidence",
            query_focus="Goal 3",
            provider="mock",
            model="mock-research-llm",
            is_mock=True,
            selected_paper_count=0,
            settings=settings,
        )

        # Retrieve & inspect sanitization.
        fetched = repo.get_by_id(run_1.id)
        assert "sk-or-secret-repo-test" not in fetched.query_focus
        assert str(tmp_path) not in fetched.query_focus
        assert "[REDACTED]" in (fetched.result_json or {}).get("note", "")
        assert str(tmp_path) not in fetched.warnings_json[0]

        # Pagination newest-first.
        page_items, total = repo.list_by_project(project_id, skip=1, limit=2)
        assert total == 3
        assert len(page_items) == 2

        # Deleting one WorkflowRun preserves project, paper, and chunk file.
        repo.delete_record(run_2.id)
        try:
            repo.get_by_id(run_2.id)
            raise AssertionError("Expected NotFoundError after delete")
        except NotFoundError:
            pass
        assert db.get(ResearchProject, project_id) is not None
        assert db.scalar(select(Paper)) is not None

        # Deleting parent ResearchProject cascades cleanly to remaining WorkflowRun rows.
        project = db.get(ResearchProject, project_id)
        assert project is not None
        db.delete(project)
        db.commit()

        assert db.scalar(select(WorkflowRun).where(WorkflowRun.id == run_1.id)) is None
        assert db.scalar(select(WorkflowRun).where(WorkflowRun.id == run_3.id)) is None
        # Global Paper stays preserved.
        assert db.scalar(select(Paper)) is not None


def test_workflow_api_execution_persistence_partial_failure_truncation_and_no_db_lock(
    tmp_path: Path,
) -> None:
    """Tests POST/GET/DELETE workflow APIs, initial chunk cap metadata, partial failure, and zero open DB during LLM."""
    settings, base_factory, project_id = _setup_test_app_and_project(
        tmp_path,
        max_initial_chunks_per_paper=2,
        chunk_max_chars=200,
        chunk_min_chars=20,
        openrouter_api_key="sk-or-secret-api-test",
        paper_specs=[
            {
                "title": "Long Multi-Page Paper",
                "doi": "10.1000/long",
                "chunks": [
                    "Chunk one describes the dual-encoder transformer architecture, tokenization steps, passage pooling details, and hard negative sampling across large open-domain question answering benchmarks.",
                    "Chunk two reports the exact 78.4 percent recall benchmark numbers measured across Natural Questions and TriviaQA evaluation datasets under a fixed 14 GB dense index memory budget.",
                    "Chunk three contains appendix ablation tables over batch sizes, learning-rate warmup schedules, inner-product scaling factors, and cross-encoder reranking depths excluded initially.",
                    "Chunk four discusses future scaling considerations, quantized inverted file compression, multi-GPU sharding throughput, and out-of-domain robustness limitations excluded initially.",
                ],
            },
            {
                "title": "Failing Paper",
                "doi": "10.1000/fail",
                "chunks": ["This paper fails JSON generation."],
            },
        ],
    )

    active_sessions = 0
    max_sessions = 0

    class TrackingSessionFactory:
        def __call__(self):
            return self._ctx()

        class _ctx:
            def __enter__(self):
                nonlocal active_sessions, max_sessions
                active_sessions += 1
                max_sessions = max(max_sessions, active_sessions)
                self._db = base_factory()
                return self._db

            def __exit__(self, exc_type, exc, tb):
                nonlocal active_sessions
                try:
                    self._db.close()
                finally:
                    active_sessions -= 1

    def workflow_mock_factory(req: LLMRequest, model: str) -> str:
        # Must NEVER hold a SQLite session open during LLM calls!
        assert active_sessions == 0
        agent = str(req.metadata.get("agent", ""))
        stage = str(req.metadata.get("stage", ""))

        if agent == "research_planner":
            return json.dumps(
                {
                    "refined_goal": "Compare multi-page retrieval studies",
                    "sub_questions": ["What methodologies are reported?"],
                    "comparison_dimensions": ["Methodology"],
                    "retrieval_queries": [],
                    "review_outline_sections": ["Methodology Summary"],
                }
            )
        if agent == "paper_analysis":
            if stage == "paper_analysis:2":
                return "{invalid json output"
            assert "Partial" in (req.prompt or "") or "PARTIAL (2 of 4" in (req.prompt or "")
            assert "PAPER-1-S3" not in (req.prompt or "")  # Bounded to 2 initial chunks!
            return json.dumps(
                {
                    "paper_id": 1,
                    "title": "Long Multi-Page Paper",
                    "evidence_coverage": "full_text",
                    "objective": "Evaluate chunked retrieval.",
                    "methodology": "Sentence-aware chunking.",
                    "key_findings": [
                        {
                            "claim_id": "CLM-1",
                            "statement": "Chunk 2 reports benchmark numbers.",
                            "citations": [{"source_id": "PAPER-1-S2", "paper_id": 1}],
                        }
                    ],
                    "interpretations": [],
                    "limitations": [],
                    "cited_source_ids": ["PAPER-1-S1", "PAPER-1-S2"],
                }
            )
        if agent == "comparison":
            return json.dumps({"dimension_comparisons": [], "cross_paper_themes": [], "methodological_tradeoffs": []})
        if agent == "research_gap":
            return json.dumps({"candidate_gaps": [], "evidence_insufficiencies": ["Paper 2 failed analysis."]})
        return json.dumps(
            {
                "title": "Partial-Failure Review",
                "executive_summary": "Summary grounded in [PAPER-1-S2].",
                "research_background_and_scope": "Evaluates selected papers.",
                "thematic_sections": [
                    {
                        "heading": "Methodology Summary",
                        "narrative": "Initial evidence covered [PAPER-1-S1] and [PAPER-1-S2].",
                        "verified_claims_used": [],
                        "cited_source_ids": ["PAPER-1-S1", "PAPER-1-S2"],
                    }
                ],
                "comparison_synthesis": "Single successful paper analyzed.",
                "findings_and_disagreements": "Mock audit preserved uncertainty.",
                "evidence_limitations": [],
            }
        )

    mock_provider = MockProvider(settings=settings, response_factory=workflow_mock_factory)
    tracking_factory = TrackingSessionFactory()

    app = create_app(settings_override=settings)
    app.dependency_overrides[get_settings] = lambda: settings
    app.dependency_overrides[get_research_orchestrator] = lambda: ResearchOrchestrator(
        settings=settings,
        llm_provider=mock_provider,
        session_factory_provider=lambda: tracking_factory,  # type: ignore[return-value]
    )

    with TestClient(app) as client:
        # 1. Execute workflow -> persists partial_failure + truncation metadata.
        post_resp = client.post(
            f"/api/v1/projects/{project_id}/workflows",
            json={"research_goal": "Compare multi-page retrieval studies"},
        )
        assert post_resp.status_code == 201, post_resp.text
        created = post_resp.json()
        workflow_id = created["workflow_id"]
        assert created["status"] == "partial_failure"
        assert created["result"]["registered_evidence_count"] == 3  # 2 truncated chunks for P1 + 1 chunk for P2
        assert created["result"]["failed_paper_ids"] == [2]
        assert created["result"]["diagnostics"]["resource_limits"]["max_initial_chunks_per_paper"] == 2
        assert any("truncated to 2 of 4" in w for w in created["result"]["warnings"])
        # Partial chunk coverage limitation propagated deterministically into review & analysis!
        assert any(
            "Partial initial chunk coverage" in note
            for note in created["result"]["literature_review"]["evidence_limitations"]
        )
        assert active_sessions == 0

        # 2. Retrieve workflow detail via GET /api/v1/workflows/{workflow_id}.
        detail_resp = client.get(f"/api/v1/workflows/{workflow_id}")
        assert detail_resp.status_code == 200
        detail = detail_resp.json()
        assert detail["id"] == workflow_id
        assert detail["status"] == "partial_failure"
        assert detail["is_mock"] is True
        assert detail["result"]["literature_review"]["title"] == "Partial-Failure Review"

        # 3. List project workflows with pagination.
        list_resp = client.get(f"/api/v1/projects/{project_id}/workflows?skip=0&limit=10")
        assert list_resp.status_code == 200
        listed = list_resp.json()
        assert listed["total"] == 1
        assert len(listed["items"]) == 1
        assert listed["items"][0]["id"] == workflow_id

        # 4. Delete ONLY the WorkflowRun record; paper and chunks remain intact.
        del_resp = client.delete(f"/api/v1/workflows/{workflow_id}")
        assert del_resp.status_code == 204
        assert client.get(f"/api/v1/workflows/{workflow_id}").status_code == 404
        assert client.get(f"/api/v1/projects/{project_id}").status_code == 200
        assert SentenceChunker(settings=settings).target_chunks_path(1).is_file()

        # 5. Missing project & workflow 404 checks + invalid path validation 422.
        assert client.post(
            "/api/v1/projects/99999/workflows",
            json={"research_goal": "Missing project"},
        ).status_code == 404
        assert client.get("/api/v1/projects/99999/workflows").status_code == 404
        assert client.get("/api/v1/workflows/99999").status_code == 404
        assert client.delete("/api/v1/workflows/99999").status_code == 404
        assert client.post(
            "/api/v1/projects/0/workflows",
            json={"research_goal": "Invalid project ID"},
        ).status_code == 422

    app.dependency_overrides.clear()


def test_workflow_api_insufficient_evidence_and_critical_failure_sanitization(
    tmp_path: Path,
) -> None:
    """Persists insufficient_evidence runs and sanitizes persisted/returned failure errors."""
    settings, _, empty_project_id = _setup_test_app_and_project(
        tmp_path / "empty",
        paper_specs=[],
        openrouter_api_key="sk-or-super-secret-leak",
    )

    app = create_app(settings_override=settings)
    app.dependency_overrides[get_settings] = lambda: settings
    app.dependency_overrides[get_research_orchestrator] = lambda: ResearchOrchestrator(
        settings=settings,
        llm_provider=MockProvider(settings=settings),
    )

    with TestClient(app) as client:
        # 1. Zero selected papers persists as insufficient_evidence.
        resp = client.post(
            f"/api/v1/projects/{empty_project_id}/workflows",
            json={"research_goal": "Analyze empty project"},
        )
        assert resp.status_code == 201
        body = resp.json()
        assert body["status"] == "insufficient_evidence"
        wf_id = body["workflow_id"]
        assert client.get(f"/api/v1/workflows/{wf_id}").json()["status"] == "insufficient_evidence"

    # 2. Critical agent error persists failed run and returns sanitized 502 without leaking secrets/paths.
    settings_fail, _, fail_pid = _setup_test_app_and_project(
        tmp_path / "fail",
        paper_specs=[{"title": "Secret Test Paper", "chunks": ["Some chunk."]}],
        openrouter_api_key="sk-or-critical-leak-key",
    )
    failing_provider = MockProvider(
        settings=settings_fail,
        fail_with=f"Bearer sk-or-critical-leak-key leaked at {tmp_path / 'private.txt'}",
    )
    app_fail = create_app(settings_override=settings_fail)
    app_fail.dependency_overrides[get_settings] = lambda: settings_fail
    app_fail.dependency_overrides[get_research_orchestrator] = lambda: ResearchOrchestrator(
        settings=settings_fail,
        llm_provider=failing_provider,
    )

    with TestClient(app_fail) as client_fail:
        fail_resp = client_fail.post(
            f"/api/v1/projects/{fail_pid}/workflows",
            json={"research_goal": "Trigger sanitized error"},
        )
        assert fail_resp.status_code == 502
        detail_msg = fail_resp.json()["detail"]
        assert "sk-or-critical-leak-key" not in detail_msg
        assert str(tmp_path) not in detail_msg
        assert "[REDACTED]" in detail_msg

        # Failed run was persisted safely in project workflow history with sanitized error_message.
        hist = client_fail.get(f"/api/v1/projects/{fail_pid}/workflows").json()
        assert hist["total"] == 1
        assert hist["items"][0]["status"] == "failed"
        assert "sk-or-critical-leak-key" not in (hist["items"][0]["error_message"] or "")


def test_workflow_api_openrouter_empty_response_recovery_persists_once(tmp_path: Path) -> None:
    """OpenRouter empty-response retry during research_planner recovers and persists only 1 WorkflowRun."""
    base_settings, _, project_id = _setup_test_app_and_project(
        tmp_path / "or_recover",
        paper_specs=[{"title": "Study One", "chunks": ["Hybrid retrieval combines BM25 and dense vectors."]}],
        openrouter_api_key="sk-or-test-key-workflow",
    )
    settings = base_settings.model_copy(
        update={
            "llm_provider": "openrouter",
            "llm_model": "openrouter/free",
            "llm_max_retries": 2,
        }
    )

    planner_calls = {"count": 0}

    async def _no_sleep(_sec: float) -> None:
        return None

    def openrouter_transport_handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        assert body["model"] == "openrouter/free"
        meta = {}
        msgs_text = "\n".join(m["content"] for m in body["messages"])
        if "Research Planner Agent" in msgs_text:
            planner_calls["count"] += 1
            if planner_calls["count"] == 1:
                return httpx.Response(
                    200,
                    json={
                        "model": "nvidia/nemotron-3.5-lightning:free",
                        "choices": [
                            {
                                "finish_reason": "length",
                                "message": {"role": "assistant", "content": None, "reasoning": "thinking..."},
                            }
                        ],
                    },
                )
            content_json = json.dumps(
                {
                    "refined_goal": "Compare hybrid retrieval methods",
                    "sub_questions": ["How does hybrid retrieval perform?"],
                    "comparison_dimensions": ["Methodology"],
                    "retrieval_queries": [],
                    "review_outline_sections": ["Methodology"],
                }
            )
        elif "Paper Analysis Agent" in msgs_text:
            content_json = json.dumps(
                {
                    "paper_id": 1,
                    "title": "Study One",
                    "evidence_coverage": "full_text",
                    "objective": "Evaluate retrieval.",
                    "methodology": "Hybrid search.",
                    "key_findings": [],
                    "interpretations": [],
                    "limitations": [],
                    "cited_source_ids": ["PAPER-1-S1"],
                }
            )
        elif "Comparison Agent" in msgs_text:
            content_json = json.dumps(
                {"dimension_comparisons": [], "cross_paper_themes": [], "methodological_tradeoffs": []}
            )
        elif "Research Gap Agent" in msgs_text:
            content_json = json.dumps({"candidate_gaps": [], "evidence_insufficiencies": []})
        elif "Evidence and Citation" in msgs_text:
            content_json = json.dumps({"assessments": []})
        else:
            content_json = json.dumps(
                {
                    "title": "Recovered Review",
                    "executive_summary": "Recovered after transient OpenRouter null content.",
                    "research_background_and_scope": "Hybrid retrieval review.",
                    "thematic_sections": [
                        {
                            "heading": "Methodology",
                            "narrative": "Hybrid retrieval combines BM25 and dense vectors [PAPER-1-S1].",
                            "verified_claims_used": [],
                            "cited_source_ids": ["PAPER-1-S1"],
                        }
                    ],
                    "comparison_synthesis": "One study reviewed.",
                    "findings_and_disagreements": "None noted.",
                    "evidence_limitations": [],
                }
            )

        _ = meta
        return httpx.Response(
            200,
            json={
                "model": "openrouter/free",
                "choices": [{"finish_reason": "stop", "message": {"role": "assistant", "content": content_json}}],
            },
        )

    or_provider = OpenRouterProvider(
        settings=settings,
        transport=httpx.MockTransport(openrouter_transport_handler),
        sleep_fn=_no_sleep,
    )

    app = create_app(settings_override=settings)
    app.dependency_overrides[get_research_orchestrator] = lambda: ResearchOrchestrator(
        settings=settings,
        llm_provider=or_provider,
    )

    with TestClient(app) as client:
        resp = client.post(
            f"/api/v1/projects/{project_id}/workflows",
            json={"research_goal": "Compare hybrid retrieval methods"},
        )
        assert resp.status_code == 201, resp.text
        assert planner_calls["count"] == 2
        listed = client.get(f"/api/v1/projects/{project_id}/workflows").json()
        assert listed["total"] == 1
        assert len(listed["items"]) == 1

    app.dependency_overrides.clear()


def test_workflow_api_llm_wait_for_timeout_persists_clean_504_failure(tmp_path: Path) -> None:
    """In-flight asyncio.wait_for timeout in Python 3.10 maps cleanly to HTTP 504 and persists failed run detail."""
    base_settings, _, project_id = _setup_test_app_and_project(
        tmp_path / "timeout_504",
        paper_specs=[{"title": "Slow Study", "chunks": ["Chunk content for slow timeout test."]}],
        openrouter_api_key="sk-or-test-key-timeout",
    )
    object.__setattr__(base_settings, "workflow_agent_call_timeout_seconds", 0.03)

    class _HangingProvider(BaseLLMProvider):
        @property
        def provider_name(self) -> str:
            return "openrouter"

        @property
        def default_model(self) -> str:
            return "openrouter/free"

        async def generate(self, request: LLMRequest):  # type: ignore[override]
            await asyncio.sleep(0.25)
            return request

    app = create_app(settings_override=base_settings)
    app.dependency_overrides[get_research_orchestrator] = lambda: ResearchOrchestrator(
        settings=base_settings,
        llm_provider=_HangingProvider(settings=base_settings),
    )

    with TestClient(app) as client:
        resp = client.post(
            f"/api/v1/projects/{project_id}/workflows",
            json={"research_goal": "Check stage timeout"},
        )
        assert resp.status_code == 504, resp.text
        detail = resp.json()["detail"]
        assert "research_planner" in detail
        assert "timed out" in detail
        assert "unexpected internal error" not in detail.lower()

        listed = client.get(f"/api/v1/projects/{project_id}/workflows").json()
        assert listed["total"] == 1
        item = listed["items"][0]
        assert item["status"] == "failed"
        assert "timed out" in (item["error_message"] or "")
        diag = item["diagnostics"]
        assert diag is not None
        assert diag["failed_stage"] == "research_planner"
        assert diag["provider"] == "openrouter"
        assert diag["model"] == "openrouter/free"
        assert diag["timeout_info"]["timeout_kind"] == "agent_call_timeout"
        assert diag["timeout_info"]["agent_call_timeout_seconds"] == 0.03
        assert diag["stage_traces"][-1]["stage_name"] == "research_planner"
        assert diag["stage_traces"][-1]["status"] == "timed_out"

    app.dependency_overrides.clear()


