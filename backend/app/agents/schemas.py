"""Pydantic schemas for Module 9 multi-agent research workflows, evidence provenance, and telemetry."""

from collections.abc import Sequence
from typing import Any, Literal
import re

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from app.ingestion.chunker import ChunkRecord
from app.rag.schemas import RAGSourceRecord
from app.retrieval.rrf import RRFMergedHit
from app.schemas.llm import LLMUsage
from app.schemas.retrieval import HybridSearchHitResponse

WORKFLOW_SOURCE_ID_RE = re.compile(r"^PAPER-([1-9]\d*)-(S([1-9]\d*)|ABS-1)$")

EvidenceKind = Literal["chunk", "abstract"]
PaperEvidenceCoverage = Literal["full_text", "abstract_only", "insufficient"]
CitationValidityStatus = Literal[
    "valid_provenance",
    "missing_citation",
    "unknown_source_id",
    "provenance_mismatch",
]
ClaimSupportStatus = Literal[
    "supported",
    "partially_supported",
    "unsupported",
    "contradicted",
    "uncertain",
]
SupportAssessmentMode = Literal["llm_and_rules", "rules_only", "mock"]
ClaimOriginStage = Literal["paper_analysis", "comparison", "research_gap"]
GapCategory = Literal[
    "methodological",
    "empirical_evaluation",
    "dataset_coverage",
    "contradictory_evidence",
    "scalability_or_generalization",
    "other",
]
AgentStageStatus = Literal["completed", "degraded", "failed", "timed_out"]
WorkflowResultStatus = Literal["completed", "partial_failure", "insufficient_evidence"]


def validate_workflow_source_id(value: str) -> str:
    """Validate strict workflow-scoped evidence identifiers (`PAPER-{id}-S{n}` or `PAPER-{id}-ABS-1`)."""
    if not isinstance(value, str):
        raise ValueError("source_id must be a string.")
    cleaned = value.strip()
    if not WORKFLOW_SOURCE_ID_RE.match(cleaned):
        raise ValueError(
            f"Invalid workflow source_id '{value}'. Expected 'PAPER-<paper_id>-S<seq>' "
            "or 'PAPER-<paper_id>-ABS-1' with positive integers."
        )
    return cleaned


def extract_paper_id_from_source_id(source_id: str) -> int:
    """Extract the embedded numeric paper_id from a validated workflow source_id."""
    cleaned = validate_workflow_source_id(source_id)
    match = WORKFLOW_SOURCE_ID_RE.match(cleaned)
    assert match is not None
    return int(match.group(1))


class CandidateEvidence(BaseModel):
    """Normalized candidate evidence item submitted to TrustedEvidenceRegistry."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    paper_id: int = Field(..., ge=1)
    chunk_id: str = Field(..., min_length=1, max_length=255)
    chunk_index: int = Field(..., ge=0)
    text: str = Field(..., min_length=1)
    evidence_kind: EvidenceKind = "chunk"
    page_start: int | None = Field(default=None, ge=1)
    page_end: int | None = Field(default=None, ge=1)
    title: str | None = None
    doi: str | None = None
    publication_year: int | None = Field(default=None, ge=1500, le=2100)
    source: str | None = None

    @field_validator("chunk_id", "text")
    @classmethod
    def validate_non_blank_required(cls, value: str) -> str:
        """Ensure required text/identifier strings are non-blank."""
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("Field must not be blank.")
        return cleaned

    @model_validator(mode="after")
    def validate_page_span(self) -> "CandidateEvidence":
        """Ensure page_end >= page_start when both page bounds are provided."""
        if (
            self.page_start is not None
            and self.page_end is not None
            and self.page_end < self.page_start
        ):
            raise ValueError(
                f"page_end ({self.page_end}) cannot be less than page_start ({self.page_start})."
            )
        return self

    @classmethod
    def from_chunk_record(cls, chunk: ChunkRecord) -> "CandidateEvidence":
        """Adapt a Module 4 JSONL ChunkRecord into CandidateEvidence."""
        return cls(
            paper_id=chunk.paper_id,
            chunk_id=chunk.chunk_id,
            chunk_index=chunk.chunk_index,
            text=chunk.text,
            evidence_kind="chunk",
            page_start=chunk.page_start,
            page_end=chunk.page_end,
            title=chunk.title,
            doi=chunk.doi,
            publication_year=chunk.publication_year,
            source=chunk.source,
        )

    @classmethod
    def from_rag_source(cls, record: RAGSourceRecord) -> "CandidateEvidence":
        """Adapt a Module 8 RAGSourceRecord into CandidateEvidence."""
        return cls(
            paper_id=record.paper_id,
            chunk_id=record.chunk_id,
            chunk_index=record.chunk_index,
            text=record.text,
            evidence_kind="chunk",
            page_start=record.page_start,
            page_end=record.page_end,
            title=record.title,
            doi=record.doi,
            publication_year=record.publication_year,
            source=record.source,
        )

    @classmethod
    def from_hybrid_hit(
        cls,
        hit: HybridSearchHitResponse | RRFMergedHit,
    ) -> "CandidateEvidence":
        """Adapt a Module 7 hybrid search hit into CandidateEvidence."""
        return cls(
            paper_id=hit.paper_id,
            chunk_id=hit.chunk_id,
            chunk_index=hit.chunk_index,
            text=hit.text,
            evidence_kind="chunk",
            page_start=hit.page_start,
            page_end=hit.page_end,
            title=hit.title,
            doi=hit.doi,
            publication_year=hit.publication_year,
            source=hit.source,
        )


class RegisteredEvidence(BaseModel):
    """Immutable workflow-scoped evidence record owned by TrustedEvidenceRegistry."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    source_id: str
    paper_id: int = Field(..., ge=1)
    chunk_id: str = Field(..., min_length=1, max_length=255)
    chunk_index: int = Field(..., ge=0)
    evidence_kind: EvidenceKind
    text: str = Field(..., min_length=1)
    page_start: int | None = Field(default=None, ge=1)
    page_end: int | None = Field(default=None, ge=1)
    title: str | None = None
    doi: str | None = None
    publication_year: int | None = Field(default=None, ge=1500, le=2100)
    source: str | None = None
    registration_batch: str = Field(default="initial", min_length=1, max_length=100)

    @field_validator("source_id")
    @classmethod
    def check_source_id(cls, value: str) -> str:
        """Validate canonical workflow source ID syntax."""
        return validate_workflow_source_id(value)


class EvidenceRef(BaseModel):
    """Citation provenance reference preserved across claims, audits, and reviews."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    source_id: str
    paper_id: int = Field(..., ge=1)
    chunk_id: str | None = None
    doi: str | None = None
    page_start: int | None = Field(default=None, ge=1)
    page_end: int | None = Field(default=None, ge=1)

    @field_validator("source_id")
    @classmethod
    def check_source_id(cls, value: str) -> str:
        """Validate strict workflow-scoped citation identifier format."""
        return validate_workflow_source_id(value)


class AgentClaim(BaseModel):
    """Structured research claim emitted by an agent with explicit EvidenceRef citations."""

    model_config = ConfigDict(extra="forbid")

    claim_id: str = Field(..., min_length=1, max_length=100)
    statement: str = Field(..., min_length=1, max_length=4000)
    citations: list[EvidenceRef] = Field(default_factory=list)

    @field_validator("claim_id", "statement")
    @classmethod
    def validate_non_blank_strings(cls, value: str) -> str:
        """Strip outer whitespace and disallow blank claim IDs or statements."""
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("Field must not be blank.")
        return cleaned


class AuditedClaim(BaseModel):
    """Two-axis claim audit separating citation provenance validity from evidence support."""

    model_config = ConfigDict(extra="forbid")

    claim_id: str = Field(..., min_length=1, max_length=100)
    origin_stage: ClaimOriginStage
    statement: str = Field(..., min_length=1, max_length=4000)
    citations: list[EvidenceRef] = Field(default_factory=list)
    citation_validity: CitationValidityStatus
    support_status: ClaimSupportStatus
    assessment_mode: SupportAssessmentMode
    support_rationale: str | None = None
    issues: list[str] = Field(default_factory=list)

    @property
    def is_fully_verified(self) -> bool:
        """Return True only when BOTH provenance validity and direct claim support pass."""
        return (
            self.citation_validity == "valid_provenance"
            and self.support_status == "supported"
        )


class PaperOverview(BaseModel):
    """Lightweight selected-paper metadata passed to planner and paper-analysis inputs."""

    model_config = ConfigDict(extra="forbid")

    paper_id: int = Field(..., ge=1)
    title: str = Field(..., min_length=1)
    authors: list[str] = Field(default_factory=list)
    doi: str | None = None
    publication_year: int | None = Field(default=None, ge=1500, le=2100)
    source: str | None = None
    has_chunks: bool = True
    initial_evidence_truncated: bool = False
    total_available_chunks: int | None = Field(default=None, ge=0)
    loaded_initial_chunks: int | None = Field(default=None, ge=0)


class BibliographyEntry(BaseModel):
    """Authentic bibliography metadata sourced exclusively from PaperOverview/TrustedEvidenceRegistry."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    paper_id: int = Field(..., ge=1)
    title: str = Field(..., min_length=1)
    authors: list[str] = Field(default_factory=list)
    doi: str | None = None
    publication_year: int | None = Field(default=None, ge=1500, le=2100)
    source: str | None = None
    cited_source_ids: list[str] = Field(default_factory=list)

    @field_validator("cited_source_ids")
    @classmethod
    def check_bib_source_ids(cls, values: list[str]) -> list[str]:
        """Validate workflow-scoped evidence IDs associated with each referenced paper."""
        return [validate_workflow_source_id(v) for v in values]


class RetrievalPlanQuery(BaseModel):
    """Targeted hybrid-search query proposed by ResearchPlannerAgent."""

    model_config = ConfigDict(extra="forbid")

    query: str = Field(..., min_length=2, max_length=500)
    rationale: str = Field(..., min_length=1, max_length=500)
    target_paper_ids: list[int] = Field(default_factory=list)

    @field_validator("query", "rationale")
    @classmethod
    def strip_required_text(cls, value: str) -> str:
        """Ensure planner query and rationale are non-blank."""
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("Planner query and rationale must not be blank.")
        return cleaned


class ResearchPlannerInput(BaseModel):
    """Validated input contract for ResearchPlannerAgent."""

    model_config = ConfigDict(extra="forbid")

    project_id: int = Field(..., ge=1)
    research_goal: str = Field(..., min_length=3, max_length=2000)
    selected_papers: list[PaperOverview] = Field(..., min_length=1)
    initial_source_ids: list[str] = Field(default_factory=list)

    @field_validator("initial_source_ids")
    @classmethod
    def check_initial_source_ids(cls, values: list[str]) -> list[str]:
        """Validate workflow-scoped evidence IDs passed to the planner."""
        return [validate_workflow_source_id(v) for v in values]


class ResearchPlannerOutput(BaseModel):
    """Structured planning output decomposing scope, comparison axes, and retrieval queries."""

    model_config = ConfigDict(extra="forbid")

    refined_goal: str = Field(..., min_length=3, max_length=2000)
    sub_questions: list[str] = Field(..., min_length=1, max_length=6)
    comparison_dimensions: list[str] = Field(..., min_length=1, max_length=6)
    retrieval_queries: list[RetrievalPlanQuery] = Field(default_factory=list, max_length=6)
    review_outline_sections: list[str] = Field(..., min_length=1, max_length=8)


class PaperAnalysisInput(BaseModel):
    """Validated input contract for analyzing one paper from frozen registry evidence."""

    model_config = ConfigDict(extra="forbid")

    project_id: int = Field(..., ge=1)
    research_goal: str = Field(..., min_length=3, max_length=2000)
    paper: PaperOverview
    analysis_mode: PaperEvidenceCoverage = "full_text"
    sub_questions: list[str] = Field(..., min_length=1)
    comparison_dimensions: list[str] = Field(..., min_length=1)
    evidence_block: str = ""
    allowed_source_ids: list[str] = Field(default_factory=list)

    @field_validator("allowed_source_ids")
    @classmethod
    def check_allowed_source_ids(cls, values: list[str]) -> list[str]:
        """Validate workflow-scoped evidence IDs exposed to PaperAnalysisAgent."""
        return [validate_workflow_source_id(v) for v in values]


class PaperAnalysisOutput(BaseModel):
    """Structured single-paper synthesis grounded exclusively in registered paper evidence."""

    model_config = ConfigDict(extra="forbid")

    paper_id: int = Field(..., ge=1)
    title: str = Field(..., min_length=1)
    evidence_coverage: PaperEvidenceCoverage = "full_text"
    objective: str = Field(..., min_length=1)
    methodology: str = Field(..., min_length=1)
    datasets_and_benchmarks: list[str] = Field(default_factory=list)
    metrics_and_results: list[str] = Field(default_factory=list)
    key_findings: list[AgentClaim] = Field(default_factory=list)
    interpretations: list[AgentClaim] = Field(default_factory=list)
    limitations: list[AgentClaim] = Field(default_factory=list)
    evidence_notes: list[str] = Field(default_factory=list)
    cited_source_ids: list[str] = Field(default_factory=list)

    @field_validator("cited_source_ids")
    @classmethod
    def check_cited_source_ids(cls, values: list[str]) -> list[str]:
        """Validate workflow-scoped evidence IDs listed by PaperAnalysisAgent."""
        return [validate_workflow_source_id(v) for v in values]


class ComparisonEntry(BaseModel):
    """Per-paper stance within a single cross-paper comparison dimension."""

    model_config = ConfigDict(extra="forbid")

    paper_id: int = Field(..., ge=1)
    summary: str = Field(..., min_length=1)
    citations: list[EvidenceRef] = Field(default_factory=list)


class ComparisonDimensionResult(BaseModel):
    """Cross-paper comparison matrix row for one comparison dimension."""

    model_config = ConfigDict(extra="forbid")

    dimension: str = Field(..., min_length=1)
    synthesis: str = Field(..., min_length=1)
    paper_entries: list[ComparisonEntry] = Field(default_factory=list)
    agreements: list[AgentClaim] = Field(default_factory=list)
    contradictions: list[AgentClaim] = Field(default_factory=list)


class ComparisonInput(BaseModel):
    """Validated input contract for ComparisonAgent (precedes ResearchGapAgent)."""

    model_config = ConfigDict(extra="forbid")

    project_id: int = Field(..., ge=1)
    research_goal: str = Field(..., min_length=3, max_length=2000)
    comparison_dimensions: list[str] = Field(..., min_length=1)
    paper_analyses: list[PaperAnalysisOutput] = Field(..., min_length=1)
    evidence_block: str = ""
    allowed_source_ids: list[str] = Field(default_factory=list)

    @field_validator("allowed_source_ids")
    @classmethod
    def check_allowed_comparison_source_ids(cls, values: list[str]) -> list[str]:
        """Validate allowed workflow source IDs available during comparison."""
        return [validate_workflow_source_id(v) for v in values]


class ComparisonOutput(BaseModel):
    """Structured cross-paper comparison output feeding ResearchGapAgent and Review."""

    model_config = ConfigDict(extra="forbid")

    dimension_comparisons: list[ComparisonDimensionResult] = Field(default_factory=list)
    cross_paper_themes: list[AgentClaim] = Field(default_factory=list)
    methodological_tradeoffs: list[AgentClaim] = Field(default_factory=list)


class CandidateResearchGap(BaseModel):
    """Hypothesized research gap explicitly marked as a candidate rather than a verified fact."""

    model_config = ConfigDict(extra="forbid")

    gap_id: str = Field(..., min_length=1, max_length=100)
    title: str = Field(..., min_length=1, max_length=500)
    description: str = Field(..., min_length=1, max_length=4000)
    gap_category: GapCategory = "other"
    supporting_claims: list[AgentClaim] = Field(default_factory=list, max_length=2)
    related_paper_ids: list[int] = Field(default_factory=list)
    suggested_direction: str = Field(..., min_length=1, max_length=2000)
    is_verified_finding: Literal[False] = False


class ResearchGapInput(BaseModel):
    """Validated input contract for ResearchGapAgent (consumes planner, analyses, and comparison)."""

    model_config = ConfigDict(extra="forbid")

    project_id: int = Field(..., ge=1)
    research_goal: str = Field(..., min_length=3, max_length=2000)
    plan: ResearchPlannerOutput
    paper_analyses: list[PaperAnalysisOutput] = Field(..., min_length=1)
    comparison: ComparisonOutput
    evidence_block: str = ""
    allowed_source_ids: list[str] = Field(default_factory=list)

    @field_validator("allowed_source_ids")
    @classmethod
    def check_allowed_gap_source_ids(cls, values: list[str]) -> list[str]:
        """Validate allowed workflow source IDs available during gap identification."""
        return [validate_workflow_source_id(v) for v in values]


class ResearchGapOutput(BaseModel):
    """Candidate research gaps derived strictly from paper analyses and comparison results."""

    model_config = ConfigDict(extra="forbid")

    candidate_gaps: list[CandidateResearchGap] = Field(default_factory=list, max_length=3)
    evidence_insufficiencies: list[str] = Field(default_factory=list, max_length=3)


class EvidenceCitationInput(BaseModel):
    """Validated input contract for EvidenceCitationAgent auditing upstream claims."""

    model_config = ConfigDict(extra="forbid")

    project_id: int = Field(..., ge=1)
    research_goal: str = Field(..., min_length=3, max_length=2000)
    paper_analyses: list[PaperAnalysisOutput] = Field(default_factory=list)
    comparison: ComparisonOutput
    research_gaps: ResearchGapOutput
    evidence_block: str = ""
    registry_records: list[RegisteredEvidence] = Field(default_factory=list)
    allowed_source_ids: list[str] = Field(default_factory=list)

    @field_validator("allowed_source_ids")
    @classmethod
    def check_allowed_audit_source_ids(cls, values: list[str]) -> list[str]:
        """Validate workflow-scoped evidence IDs supplied to EvidenceCitationAgent."""
        return [validate_workflow_source_id(v) for v in values]


class EvidenceCitationOutput(BaseModel):
    """Full claim audit preserving explicit separation between valid, unsupported, contradicted, and uncertain claims."""

    model_config = ConfigDict(extra="forbid")

    audited_claims: list[AuditedClaim] = Field(default_factory=list)
    verified_claim_ids: list[str] = Field(default_factory=list)
    partially_supported_claim_ids: list[str] = Field(default_factory=list)
    unsupported_claims: list[AuditedClaim] = Field(default_factory=list)
    contradicted_claims: list[AuditedClaim] = Field(default_factory=list)
    uncertain_claims: list[AuditedClaim] = Field(default_factory=list)
    invalid_citation_ids: list[str] = Field(default_factory=list)
    assessment_mode: SupportAssessmentMode


class ReviewSection(BaseModel):
    """Structured narrative section inside LiteratureReviewOutput."""

    model_config = ConfigDict(extra="forbid")

    heading: str = Field(..., min_length=1, max_length=300)
    narrative: str = Field(..., min_length=1)
    verified_claims_used: list[str] = Field(default_factory=list)
    citations: list[EvidenceRef] = Field(default_factory=list)


class FinalCitationValidationSummary(BaseModel):
    """Deterministic post-review check guaranteeing no ungrounded citation IDs survive synthesis."""

    model_config = ConfigDict(extra="forbid")

    all_citations_valid: bool
    total_cited_sources: int = Field(..., ge=0)
    valid_source_ids: list[str] = Field(default_factory=list)
    unknown_source_ids: list[str] = Field(default_factory=list)
    provenance_mismatch_ids: list[str] = Field(default_factory=list)
    verified_claim_count: int = Field(..., ge=0)
    unsupported_or_uncertain_claim_count: int = Field(..., ge=0)


class LiteratureReviewInput(BaseModel):
    """Validated input contract for LiteratureReviewAgent."""

    model_config = ConfigDict(extra="forbid")

    project_id: int = Field(..., ge=1)
    research_goal: str = Field(..., min_length=3, max_length=2000)
    plan: ResearchPlannerOutput
    paper_analyses: list[PaperAnalysisOutput] = Field(default_factory=list)
    comparison: ComparisonOutput
    research_gaps: ResearchGapOutput
    audit: EvidenceCitationOutput
    papers: list[PaperOverview] = Field(default_factory=list)
    evidence_block: str = ""
    registry_records: list[RegisteredEvidence] = Field(default_factory=list)
    allowed_source_ids: list[str] = Field(default_factory=list)

    @field_validator("allowed_source_ids")
    @classmethod
    def check_allowed_review_source_ids(cls, values: list[str]) -> list[str]:
        """Validate workflow-scoped evidence IDs supplied to LiteratureReviewAgent."""
        return [validate_workflow_source_id(v) for v in values]


class LiteratureReviewOutput(BaseModel):
    """Final structured literature review explicitly surfacing gaps and non-verified claims."""

    model_config = ConfigDict(extra="forbid")

    status: Literal["completed", "insufficient_evidence"] = "completed"
    title: str = Field(..., min_length=1, max_length=500)
    executive_summary: str = Field(..., min_length=1)
    research_background_and_scope: str = Field(..., min_length=1)
    thematic_sections: list[ReviewSection] = Field(default_factory=list)
    comparison_synthesis: str = Field(..., min_length=1)
    findings_and_disagreements: str = Field(..., min_length=1)
    verified_observations: list[AuditedClaim] = Field(default_factory=list)
    partially_supported_claims: list[AuditedClaim] = Field(default_factory=list)
    unsupported_claims: list[AuditedClaim] = Field(default_factory=list)
    contradicted_claims: list[AuditedClaim] = Field(default_factory=list)
    uncertain_claims: list[AuditedClaim] = Field(default_factory=list)
    candidate_research_gaps: list[CandidateResearchGap] = Field(default_factory=list)
    evidence_limitations: list[str] = Field(default_factory=list)
    unsupported_or_uncertain_claims: list[AuditedClaim] = Field(default_factory=list)
    cited_sources: list[EvidenceRef] = Field(default_factory=list)
    referenced_sources: list[BibliographyEntry] = Field(default_factory=list)
    final_citation_validation: FinalCitationValidationSummary | None = None


class AgentStageTrace(BaseModel):
    """Per-agent execution, token usage, repair count, and actual routed model telemetry."""

    model_config = ConfigDict(extra="forbid")

    stage_name: str = Field(..., min_length=1, max_length=120)
    provider: str = Field(..., min_length=1, max_length=60)
    requested_model: str = Field(..., min_length=1, max_length=200)
    actual_model: str = Field(..., min_length=1, max_length=200)
    models_observed: list[str] = Field(default_factory=list)
    is_mock: bool
    usage: LLMUsage | None = None
    usage_calls: int = Field(default=0, ge=0)
    total_calls: int = Field(default=1, ge=0)
    repair_attempts_used: int = Field(default=0, ge=0)
    duration_ms: float = Field(..., ge=0.0)
    status: AgentStageStatus
    error_message: str | None = None


class WorkflowResourceLimits(BaseModel):
    """Snapshot of configurable free-tier limits enforced during a workflow run."""

    model_config = ConfigDict(extra="forbid")

    max_papers: int = Field(..., ge=1)
    max_concurrent_llm_calls: int = Field(..., ge=1)
    agent_max_tokens: int = Field(..., ge=64)
    research_gap_max_tokens: int | None = Field(default=None, ge=64)
    agent_call_timeout_seconds: float | None = Field(default=None, gt=0.0)
    max_duration_seconds: float = Field(..., ge=5.0)
    max_repair_attempts: int = Field(..., ge=0)
    max_initial_chunks_per_paper: int | None = Field(default=None, ge=1)


class WorkflowExecutionDiagnostics(BaseModel):
    """Aggregated token, model, timing, and resource-limit telemetry for a workflow."""

    model_config = ConfigDict(extra="forbid")

    workflow_version: str = Field(..., min_length=1, max_length=50)
    total_prompt_tokens: int = Field(default=0, ge=0)
    total_completion_tokens: int = Field(default=0, ge=0)
    total_tokens: int = Field(default=0, ge=0)
    usage_reported_calls: int = Field(default=0, ge=0)
    total_llm_calls: int = Field(default=0, ge=0)
    models_used: list[str] = Field(default_factory=list)
    total_duration_ms: float = Field(..., ge=0.0)
    resource_limits: WorkflowResourceLimits
    stage_traces: list[AgentStageTrace] = Field(default_factory=list)
    execution_order: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
    failed_stage: str | None = None
    error_message: str | None = None
    provider: str | None = None
    model: str | None = None
    attempt_diagnostics: list[dict[str, Any]] = Field(default_factory=list)
    timeout_info: dict[str, Any] | None = None
    selected_paper_ids: list[int] = Field(default_factory=list)
    finish_reason: str | None = None
    truncation_detected: bool = False

    @classmethod
    def from_stage_traces(
        cls,
        *,
        workflow_version: str,
        resource_limits: WorkflowResourceLimits,
        stage_traces: list[AgentStageTrace],
        total_duration_ms: float,
        execution_order: Sequence[str] | None = None,
        warnings: Sequence[str] | None = None,
    ) -> "WorkflowExecutionDiagnostics":
        """Aggregate observed token counts and models cleanly from stage traces without inventing usage."""
        prompt_tokens = 0
        completion_tokens = 0
        total_tokens = 0
        usage_reported_calls = 0
        total_llm_calls = 0
        models_used: list[str] = []
        seen_models: set[str] = set()

        for trace in stage_traces:
            total_llm_calls += trace.total_calls
            usage_reported_calls += trace.usage_calls
            if trace.usage is not None:
                prompt_tokens += trace.usage.prompt_tokens
                completion_tokens += trace.usage.completion_tokens
                total_tokens += trace.usage.total_tokens

            candidate_models = trace.models_observed or [trace.actual_model]
            for model_name in candidate_models:
                if model_name and model_name not in seen_models:
                    seen_models.add(model_name)
                    models_used.append(model_name)

        return cls(
            workflow_version=workflow_version,
            total_prompt_tokens=prompt_tokens,
            total_completion_tokens=completion_tokens,
            total_tokens=total_tokens,
            usage_reported_calls=usage_reported_calls,
            total_llm_calls=total_llm_calls,
            models_used=models_used,
            total_duration_ms=total_duration_ms,
            resource_limits=resource_limits,
            stage_traces=list(stage_traces),
            execution_order=list(execution_order or ()),
            warnings=list(warnings or ()),
        )


class MultiAgentWorkflowRequest(BaseModel):
    """Top-level request contract for running the project-scoped multi-agent workflow."""

    model_config = ConfigDict(extra="forbid")

    research_goal: str = Field(..., min_length=3, max_length=2000)
    paper_ids: list[int] | None = Field(
        default=None,
        description="Optional subset of project paper IDs; intersected with selected papers.",
    )
    include_abstract_fallback: bool = False
    max_papers: int | None = Field(default=None, ge=1, le=50)

    @field_validator("research_goal")
    @classmethod
    def validate_non_blank_goal(cls, value: str) -> str:
        """Ensure research_goal is non-blank after trimming whitespace."""
        cleaned = value.strip()
        if len(cleaned) < 3:
            raise ValueError("research_goal must contain at least 3 non-whitespace characters.")
        return cleaned


class ResearchWorkflowResult(BaseModel):
    """Complete verified output bundle returned by the ResearchOrchestrator."""

    model_config = ConfigDict(extra="forbid")

    status: WorkflowResultStatus = "completed"
    project_id: int = Field(..., ge=1)
    research_goal: str
    execution_order: list[str] = Field(default_factory=list)
    selected_paper_ids: list[int] = Field(default_factory=list)
    failed_paper_ids: list[int] = Field(default_factory=list)
    insufficient_paper_ids: list[int] = Field(default_factory=list)
    registered_evidence_count: int = Field(..., ge=0)
    registry_frozen: bool
    warnings: list[str] = Field(default_factory=list)
    plan: ResearchPlannerOutput | None = None
    paper_analyses: list[PaperAnalysisOutput] = Field(default_factory=list)
    comparison: ComparisonOutput | None = None
    research_gaps: ResearchGapOutput | None = None
    citation_audit: EvidenceCitationOutput | None = None
    literature_review: LiteratureReviewOutput
    diagnostics: WorkflowExecutionDiagnostics


MultiAgentWorkflowResponse = ResearchWorkflowResult
