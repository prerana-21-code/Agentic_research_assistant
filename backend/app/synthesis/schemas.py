"""Pydantic contracts for Version 1.0 RAG-powered research synthesis, citations, and persistence."""

from datetime import datetime
import math
import re
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from app.schemas.llm import LLMAttemptDiagnostic, LLMUsage

SYNTHESIS_SOURCE_ID_RE = re.compile(r"^PAPER-([1-9]\d*)-(S([1-9]\d*)|ABS-1)$")

EvidenceKind = Literal["chunk", "abstract"]
EvidenceCoverage = Literal["full_text", "abstract_only", "insufficient"]
FindingAgreementLevel = Literal["consistent", "mixed", "conflicting", "single_paper"]
SynthesisRunStatus = Literal["completed", "insufficient_evidence"]
PersistedAnalysisStatus = Literal["completed", "insufficient_evidence", "failed"]


def validate_synthesis_source_id(value: str) -> str:
    """Validate canonical source identifiers (`PAPER-{paper_id}-S{seq}` or `PAPER-{paper_id}-ABS-1`)."""
    if not isinstance(value, str):
        raise ValueError("source_id must be a string.")
    cleaned = value.strip()
    if not SYNTHESIS_SOURCE_ID_RE.match(cleaned):
        raise ValueError(
            f"Invalid synthesis source_id '{value}'. Expected 'PAPER-<paper_id>-S<seq>' "
            "or 'PAPER-<paper_id>-ABS-1' with positive integers."
        )
    return cleaned


def extract_paper_id_from_synthesis_source_id(source_id: str) -> int:
    """Extract the embedded positive numeric paper_id from a validated synthesis source_id."""
    cleaned = validate_synthesis_source_id(source_id)
    match = SYNTHESIS_SOURCE_ID_RE.match(cleaned)
    assert match is not None
    return int(match.group(1))


def _strip_required_str(value: str, field_name: str = "Field") -> str:
    """Strip outer whitespace and reject blank strings."""
    cleaned = value.strip()
    if not cleaned:
        raise ValueError(f"{field_name} must not be blank.")
    return cleaned


def _strip_optional_str(value: str | None) -> str | None:
    """Normalize blank optional strings to None."""
    if value is None:
        return None
    cleaned = value.strip()
    return cleaned or None


class TrustedPaperMetadata(BaseModel):
    """Canonical bibliographic metadata hydrated strictly from SQLite Paper records."""

    model_config = ConfigDict(extra="forbid")

    paper_id: int = Field(..., ge=1)
    title: str = Field(..., min_length=1, max_length=500)
    authors: list[str] = Field(default_factory=list)
    doi: str | None = Field(default=None, max_length=255)
    publication_year: int | None = Field(default=None, ge=1500, le=2100)
    venue: str | None = Field(default=None, max_length=255)
    url: str | None = Field(default=None, max_length=1000)
    source: str | None = Field(default=None, max_length=50)
    is_open_access: bool = False

    @field_validator("title")
    @classmethod
    def check_title(cls, value: str) -> str:
        return _strip_required_str(value, "Paper title")

    @field_validator("doi", "venue", "url", "source")
    @classmethod
    def check_optional_strings(cls, value: str | None) -> str | None:
        return _strip_optional_str(value)


class SynthesisCitation(BaseModel):
    """Traceable source reference linking a synthesized statement back to retrieved paper evidence."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    source_id: str
    paper_id: int = Field(..., ge=1)
    chunk_id: str | None = None
    doi: str | None = None
    page_start: int | None = Field(default=None, ge=1)
    page_end: int | None = Field(default=None, ge=1)
    evidence_kind: EvidenceKind = "chunk"
    is_abstract_only: bool = False

    @field_validator("source_id")
    @classmethod
    def check_source_id(cls, value: str) -> str:
        return validate_synthesis_source_id(value)

    @model_validator(mode="after")
    def validate_provenance_consistency(self) -> "SynthesisCitation":
        """Ensure source_id aligns with paper_id, page range, and abstract-only flags."""
        embedded_pid = extract_paper_id_from_synthesis_source_id(self.source_id)
        if self.paper_id != embedded_pid:
            raise ValueError(
                f"Citation source_id '{self.source_id}' conflicts with paper_id={self.paper_id}."
            )
        if (
            self.page_start is not None
            and self.page_end is not None
            and self.page_end < self.page_start
        ):
            raise ValueError(
                f"page_end ({self.page_end}) cannot be less than page_start ({self.page_start})."
            )
        is_abs_source = self.source_id.endswith("-ABS-1") or self.evidence_kind == "abstract"
        if is_abs_source:
            object.__setattr__(self, "evidence_kind", "abstract")
            object.__setattr__(self, "is_abstract_only", True)
        elif self.is_abstract_only:
            object.__setattr__(self, "evidence_kind", "abstract")
        return self


class GroundedStatement(BaseModel):
    """Factual claim or comparative point requiring at least one traceable citation."""

    model_config = ConfigDict(extra="forbid")

    statement: str = Field(..., min_length=1, max_length=2500)
    citations: list[SynthesisCitation] = Field(..., min_length=1)

    @field_validator("statement")
    @classmethod
    def check_statement(cls, value: str) -> str:
        return _strip_required_str(value, "Grounded statement")


class SynthesisSourceReference(BaseModel):
    """Trusted server-hydrated bibliography and evidence provenance record for frontend rendering."""

    model_config = ConfigDict(extra="forbid")

    source_id: str
    chunk_id: str = Field(..., min_length=1, max_length=255)
    paper_id: int = Field(..., ge=1)
    chunk_index: int = Field(..., ge=0)
    evidence_kind: EvidenceKind
    is_abstract_only: bool = False
    title: str = Field(..., min_length=1, max_length=500)
    authors: list[str] = Field(default_factory=list)
    doi: str | None = None
    publication_year: int | None = Field(default=None, ge=1500, le=2100)
    venue: str | None = None
    url: str | None = None
    source: str | None = None
    page_start: int | None = Field(default=None, ge=1)
    page_end: int | None = Field(default=None, ge=1)
    bm25_rank: int | None = Field(default=None, ge=1)
    bm25_score: float | None = None
    semantic_rank: int | None = Field(default=None, ge=1)
    semantic_score: float | None = None
    rrf_score: float | None = None
    excerpt: str = Field(..., min_length=1)
    is_truncated: bool = False

    @field_validator("source_id")
    @classmethod
    def check_source_id(cls, value: str) -> str:
        return validate_synthesis_source_id(value)

    @model_validator(mode="after")
    def validate_reference_consistency(self) -> "SynthesisSourceReference":
        embedded_pid = extract_paper_id_from_synthesis_source_id(self.source_id)
        if self.paper_id != embedded_pid:
            raise ValueError(
                f"Reference source_id '{self.source_id}' conflicts with paper_id={self.paper_id}."
            )
        if self.evidence_kind == "abstract" or self.source_id.endswith("-ABS-1"):
            self.evidence_kind = "abstract"
            self.is_abstract_only = True
        return self


# ---------------------------------------------------------------------------
# LLM-facing compact draft schemas (omit trusted bibliographic fields so the
# model cannot fabricate authors, titles, DOIs, years, or venues).
# ---------------------------------------------------------------------------


class LLMPaperAnalysisDraft(BaseModel):
    """Compact LLM output for one paper prior to trusted DB metadata hydration."""

    model_config = ConfigDict(extra="forbid")

    paper_id: int = Field(..., ge=1)
    evidence_coverage: EvidenceCoverage
    objective_or_focus: str = Field(..., min_length=1, max_length=1200)
    methodology_summary: str = Field(..., min_length=1, max_length=1600)
    datasets_and_domain: str | None = Field(default=None, max_length=800)
    key_findings: list[GroundedStatement] = Field(default_factory=list)
    author_reported_limitations: list[GroundedStatement] = Field(default_factory=list)

    @field_validator("objective_or_focus", "methodology_summary")
    @classmethod
    def check_required_text(cls, value: str) -> str:
        return _strip_required_str(value)


class LLMMethodologyRowDraft(BaseModel):
    """Compact LLM-authored table row comparing one paper's methodology."""

    model_config = ConfigDict(extra="forbid")

    paper_id: int = Field(..., ge=1)
    approach_or_method: str = Field(..., min_length=1, max_length=800)
    datasets_or_domain: str | None = Field(default=None, max_length=600)
    evaluation_metrics: str | None = Field(default=None, max_length=600)
    key_strengths: str = Field(..., min_length=1, max_length=800)
    methodological_limitations: str = Field(..., min_length=1, max_length=800)
    citations: list[SynthesisCitation] = Field(..., min_length=1)

    @field_validator("approach_or_method", "key_strengths", "methodological_limitations")
    @classmethod
    def check_required_cells(cls, value: str) -> str:
        return _strip_required_str(value)


class LLMMethodologyComparisonDraft(BaseModel):
    """LLM-authored methodology comparison section."""

    model_config = ConfigDict(extra="forbid")

    overview: str = Field(..., min_length=1, max_length=2000)
    comparison_rows: list[LLMMethodologyRowDraft] = Field(default_factory=list)
    key_differences: list[GroundedStatement] = Field(default_factory=list)

    @field_validator("overview")
    @classmethod
    def check_overview(cls, value: str) -> str:
        return _strip_required_str(value, "Methodology overview")


class LLMFindingsPaperCellDraft(BaseModel):
    """Single paper entry inside a structured Findings & Results comparison table row."""

    model_config = ConfigDict(extra="forbid")

    paper_id: int = Field(..., ge=1)
    reported_outcome: str = Field(..., min_length=1, max_length=800)
    reported_metrics: str | None = Field(default=None, max_length=400)
    citations: list[SynthesisCitation] = Field(..., min_length=1)

    @field_validator("reported_outcome")
    @classmethod
    def check_outcome(cls, value: str) -> str:
        return _strip_required_str(value, "Reported outcome")


class LLMFindingsRowDraft(BaseModel):
    """Theme-aligned comparison row contrasting findings across selected papers."""

    model_config = ConfigDict(extra="forbid")

    theme: str = Field(..., min_length=1, max_length=300)
    agreement_level: FindingAgreementLevel
    synthesis_summary: str = Field(..., min_length=1, max_length=1200)
    paper_results: list[LLMFindingsPaperCellDraft] = Field(default_factory=list)
    citations: list[SynthesisCitation] = Field(..., min_length=1)

    @field_validator("theme", "synthesis_summary")
    @classmethod
    def check_row_text(cls, value: str) -> str:
        return _strip_required_str(value)


class LLMFindingsComparisonDraft(BaseModel):
    """LLM-authored findings and results comparison section."""

    model_config = ConfigDict(extra="forbid")

    overview: str = Field(..., min_length=1, max_length=2000)
    comparison_rows: list[LLMFindingsRowDraft] = Field(default_factory=list)
    key_agreements: list[GroundedStatement] = Field(default_factory=list)
    key_disagreements: list[GroundedStatement] = Field(default_factory=list)

    @field_validator("overview")
    @classmethod
    def check_overview(cls, value: str) -> str:
        return _strip_required_str(value, "Findings overview")


class AIInterpretedLimitation(BaseModel):
    """AI-synthesized limitation or caveat explicitly marked as an interpretation."""

    model_config = ConfigDict(extra="forbid")

    statement: str = Field(..., min_length=1, max_length=1500)
    related_paper_ids: list[int] = Field(default_factory=list)
    basis_citations: list[SynthesisCitation] = Field(default_factory=list)
    is_ai_interpretation: Literal[True] = True

    @field_validator("statement")
    @classmethod
    def check_statement(cls, value: str) -> str:
        return _strip_required_str(value, "AI-interpreted limitation")


class LimitationAnalysisSection(BaseModel):
    """Explicit separation between author-reported paper limitations and AI interpretations."""

    model_config = ConfigDict(extra="forbid")

    author_reported_limitations: list[GroundedStatement] = Field(default_factory=list)
    ai_interpretations: list[AIInterpretedLimitation] = Field(default_factory=list)
    corpus_and_evidence_limitations: list[str] = Field(default_factory=list)


class ResearchGapItem(BaseModel):
    """Candidate research gap hypothesis strictly prevented from claiming empirical verification."""

    model_config = ConfigDict(extra="forbid")

    gap_id: str = Field(..., min_length=1, max_length=60)
    title: str = Field(..., min_length=1, max_length=300)
    description: str = Field(..., min_length=1, max_length=1500)
    rationale: str = Field(..., min_length=1, max_length=1500)
    related_paper_ids: list[int] = Field(default_factory=list)
    supporting_citations: list[SynthesisCitation] = Field(..., min_length=1)
    is_verified_finding: Literal[False] = False
    verification_note: str = Field(
        default="Candidate research gap inferred from retrieved evidence; requires empirical validation.",
        min_length=1,
        max_length=400,
    )

    @field_validator("gap_id", "title", "description", "rationale", "verification_note")
    @classmethod
    def check_gap_strings(cls, value: str) -> str:
        return _strip_required_str(value)

    @field_validator("is_verified_finding")
    @classmethod
    def enforce_unverified_gap(cls, value: bool) -> Literal[False]:
        if value is not False:
            raise ValueError("Potential research gaps must always have is_verified_finding=False.")
        return False


class ThematicReviewBlock(BaseModel):
    """Structured thematic paragraph inside the Literature Review section."""

    model_config = ConfigDict(extra="forbid")

    heading: str = Field(..., min_length=1, max_length=300)
    narrative: str = Field(..., min_length=1, max_length=2500)
    citations: list[SynthesisCitation] = Field(..., min_length=1)

    @field_validator("heading", "narrative")
    @classmethod
    def check_block_text(cls, value: str) -> str:
        return _strip_required_str(value)


class LiteratureReviewSection(BaseModel):
    """Structured narrative literature review grounded in cited sources."""

    model_config = ConfigDict(extra="forbid")

    introduction_and_scope: str = Field(..., min_length=1, max_length=2000)
    thematic_sections: list[ThematicReviewBlock] = Field(default_factory=list)
    cross_paper_synthesis: str = Field(..., min_length=1, max_length=2500)
    conclusion: str = Field(..., min_length=1, max_length=1500)

    @field_validator("introduction_and_scope", "cross_paper_synthesis", "conclusion")
    @classmethod
    def check_review_text(cls, value: str) -> str:
        return _strip_required_str(value)


class LLMSynthesisDraft(BaseModel):
    """Seven-section structured JSON contract expected from the single-call LLM synthesis."""

    model_config = ConfigDict(extra="forbid")

    executive_summary: str = Field(..., min_length=1, max_length=2500)
    paper_analyses: list[LLMPaperAnalysisDraft] = Field(default_factory=list)
    methodology_comparison: LLMMethodologyComparisonDraft
    findings_comparison: LLMFindingsComparisonDraft
    limitations: LimitationAnalysisSection
    potential_research_gaps: list[ResearchGapItem] = Field(default_factory=list)
    literature_review: LiteratureReviewSection

    @field_validator("executive_summary")
    @classmethod
    def check_summary(cls, value: str) -> str:
        return _strip_required_str(value, "Executive summary")


# ---------------------------------------------------------------------------
# Final DB-hydrated 7-section ResearchSynthesisOutput & API Response Contracts
# ---------------------------------------------------------------------------


class PaperSynthesisItem(BaseModel):
    """Individual Paper Analysis hydrated with trusted database bibliographic metadata."""

    model_config = ConfigDict(extra="forbid")

    paper_id: int = Field(..., ge=1)
    title: str = Field(..., min_length=1, max_length=500)
    authors: list[str] = Field(default_factory=list)
    doi: str | None = None
    publication_year: int | None = Field(default=None, ge=1500, le=2100)
    venue: str | None = None
    url: str | None = None
    evidence_coverage: EvidenceCoverage
    is_abstract_only: bool = False
    evidence_source_ids: list[str] = Field(default_factory=list)
    objective_or_focus: str = Field(..., min_length=1, max_length=1200)
    methodology_summary: str = Field(..., min_length=1, max_length=1600)
    datasets_and_domain: str | None = Field(default=None, max_length=800)
    key_findings: list[GroundedStatement] = Field(default_factory=list)
    author_reported_limitations: list[GroundedStatement] = Field(default_factory=list)

    @field_validator("evidence_source_ids")
    @classmethod
    def check_source_ids(cls, value: list[str]) -> list[str]:
        return [validate_synthesis_source_id(item) for item in value]

    @model_validator(mode="after")
    def sync_abstract_coverage_flag(self) -> "PaperSynthesisItem":
        if self.evidence_coverage == "abstract_only":
            self.is_abstract_only = True
        elif self.is_abstract_only and self.evidence_coverage == "full_text":
            raise ValueError("evidence_coverage='full_text' conflicts with is_abstract_only=True.")
        return self


class MethodologyComparisonRow(BaseModel):
    """Table-ready methodology comparison row hydrated with trusted DB paper metadata."""

    model_config = ConfigDict(extra="forbid")

    paper_id: int = Field(..., ge=1)
    paper_title: str = Field(..., min_length=1, max_length=500)
    paper_authors: list[str] = Field(default_factory=list)
    publication_year: int | None = Field(default=None, ge=1500, le=2100)
    venue: str | None = None
    evidence_coverage: EvidenceCoverage
    is_abstract_only: bool = False
    approach_or_method: str = Field(..., min_length=1, max_length=800)
    datasets_or_domain: str | None = Field(default=None, max_length=600)
    evaluation_metrics: str | None = Field(default=None, max_length=600)
    key_strengths: str = Field(..., min_length=1, max_length=800)
    methodological_limitations: str = Field(..., min_length=1, max_length=800)
    citations: list[SynthesisCitation] = Field(..., min_length=1)

    @model_validator(mode="after")
    def sync_abstract_flag(self) -> "MethodologyComparisonRow":
        if self.evidence_coverage == "abstract_only":
            self.is_abstract_only = True
        return self


class MethodologyComparisonSection(BaseModel):
    """Structured Methodology Comparison supporting both frontend tables and key takeaways."""

    model_config = ConfigDict(extra="forbid")

    overview: str = Field(..., min_length=1, max_length=2000)
    comparison_rows: list[MethodologyComparisonRow] = Field(default_factory=list)
    key_differences: list[GroundedStatement] = Field(default_factory=list)


class FindingsPaperCell(BaseModel):
    """Per-paper cell inside a Findings comparison table row hydrated with trusted metadata."""

    model_config = ConfigDict(extra="forbid")

    paper_id: int = Field(..., ge=1)
    paper_title: str = Field(..., min_length=1, max_length=500)
    publication_year: int | None = Field(default=None, ge=1500, le=2100)
    evidence_coverage: EvidenceCoverage
    is_abstract_only: bool = False
    reported_outcome: str = Field(..., min_length=1, max_length=800)
    reported_metrics: str | None = Field(default=None, max_length=400)
    citations: list[SynthesisCitation] = Field(..., min_length=1)

    @model_validator(mode="after")
    def sync_abstract_flag(self) -> "FindingsPaperCell":
        if self.evidence_coverage == "abstract_only":
            self.is_abstract_only = True
        return self


class FindingsComparisonRow(BaseModel):
    """Structured comparison table row contrasting findings and metrics across papers."""

    model_config = ConfigDict(extra="forbid")

    theme: str = Field(..., min_length=1, max_length=300)
    agreement_level: FindingAgreementLevel
    synthesis_summary: str = Field(..., min_length=1, max_length=1200)
    paper_results: list[FindingsPaperCell] = Field(default_factory=list)
    citations: list[SynthesisCitation] = Field(..., min_length=1)


class FindingsComparisonSection(BaseModel):
    """Structured Findings & Results Comparison supporting table rendering and agreements/conflicts."""

    model_config = ConfigDict(extra="forbid")

    overview: str = Field(..., min_length=1, max_length=2000)
    comparison_rows: list[FindingsComparisonRow] = Field(default_factory=list)
    key_agreements: list[GroundedStatement] = Field(default_factory=list)
    key_disagreements: list[GroundedStatement] = Field(default_factory=list)


class ResearchSynthesisOutput(BaseModel):
    """Complete seven-section V1.0 Research Synthesis Output with trusted provenance."""

    model_config = ConfigDict(extra="forbid")

    research_goal: str = Field(..., min_length=3, max_length=2000)
    executive_summary: str = Field(..., min_length=1, max_length=2500)
    paper_analyses: list[PaperSynthesisItem] = Field(default_factory=list)
    methodology_comparison: MethodologyComparisonSection
    findings_comparison: FindingsComparisonSection
    limitations: LimitationAnalysisSection
    potential_research_gaps: list[ResearchGapItem] = Field(default_factory=list)
    literature_review: LiteratureReviewSection


class SynthesisCitationAudit(BaseModel):
    """Deterministic provenance audit verifying cited source IDs and tracking abstract-only reliance."""

    model_config = ConfigDict(extra="forbid")

    cited_source_ids: list[str] = Field(default_factory=list)
    unknown_source_ids: list[str] = Field(default_factory=list)
    paper_mismatched_source_ids: list[str] = Field(default_factory=list)
    abstract_only_source_ids: list[str] = Field(default_factory=list)
    abstract_only_paper_ids: list[int] = Field(default_factory=list)
    all_citations_valid: bool = True
    citations_grounded: bool = False
    verified_claims: Literal[False] = False


class SynthesisRetrievalStats(BaseModel):
    """Balanced hybrid-retrieval and context-packing telemetry."""

    model_config = ConfigDict(extra="forbid")

    selected_paper_count: int = Field(default=0, ge=0)
    chunked_paper_count: int = Field(default=0, ge=0)
    abstract_fallback_paper_count: int = Field(default=0, ge=0)
    insufficient_paper_count: int = Field(default=0, ge=0)
    total_retrieved_sources: int = Field(default=0, ge=0)
    per_paper_source_counts: dict[int, int] = Field(default_factory=dict)
    deduplicated_chunks_removed: int = Field(default=0, ge=0)
    truncated_source_count: int = Field(default=0, ge=0)
    context_char_count: int = Field(default=0, ge=0)


class SynthesisDiagnostics(BaseModel):
    """Execution telemetry and provider provenance for one research synthesis run."""

    model_config = ConfigDict(extra="forbid")

    provider: str = Field(..., min_length=1, max_length=60)
    model: str = Field(..., min_length=1, max_length=200)
    routed_model: str | None = Field(default=None, max_length=200)
    is_mock: bool = True
    prompt_version: str = Field(..., min_length=1, max_length=50)
    max_tokens_budget: int = Field(..., ge=1, le=32768)
    temperature: float | None = Field(default=None, ge=0.0, le=2.0)
    http_attempts: int = Field(default=0, ge=0)
    attempts: list[LLMAttemptDiagnostic] = Field(default_factory=list)
    finish_reason: str | None = Field(default=None, max_length=80)
    repair_attempts_used: int = Field(default=0, ge=0)
    usage: LLMUsage | None = None
    duration_ms: float = Field(default=0.0, ge=0.0)
    failed_stage: str | None = Field(default=None, max_length=60)
    error_detail: str | None = Field(default=None, max_length=600)
    retrieval: SynthesisRetrievalStats = Field(default_factory=SynthesisRetrievalStats)

    @field_validator("duration_ms")
    @classmethod
    def check_finite_duration(cls, value: float) -> float:
        if not math.isfinite(value):
            raise ValueError("duration_ms must be finite.")
        return value


class ResearchAnalysisRequest(BaseModel):
    """Request contract for POST /api/v1/projects/{project_id}/research-analysis."""

    model_config = ConfigDict(
        extra="forbid",
        json_schema_extra={
            "examples": [
                {
                    "research_goal": "Compare hybrid retrieval methodologies, reported benchmarks, and open gaps.",
                    "include_abstract_fallback": True,
                }
            ]
        },
    )

    research_goal: str = Field(..., min_length=3, max_length=2000)
    paper_ids: list[int] | None = Field(
        default=None,
        description="Optional subset of selected paper IDs within the project.",
    )
    include_abstract_fallback: bool = Field(
        default=False,
        description="Explicitly allow paper abstracts when full-text PDF chunks are unavailable.",
    )
    max_papers: int | None = Field(default=None, ge=1, le=50)
    max_sources: int | None = Field(default=None, ge=1, le=60)
    max_context_chars: int | None = Field(default=None, ge=500, le=100_000)

    @field_validator("research_goal")
    @classmethod
    def check_non_blank_goal(cls, value: str) -> str:
        cleaned = value.strip()
        if len(cleaned) < 3:
            raise ValueError("research_goal must contain at least 3 non-whitespace characters.")
        return cleaned

    @field_validator("max_papers", "max_sources", "max_context_chars", mode="before")
    @classmethod
    def reject_bool_ints(cls, value: object) -> object:
        if value is None:
            return None
        if isinstance(value, bool):
            raise ValueError("Integer parameter must not be a boolean.")
        return value

    @field_validator("paper_ids")
    @classmethod
    def check_positive_paper_ids(cls, value: list[int] | None) -> list[int] | None:
        if value is None:
            return None
        cleaned: list[int] = []
        for pid in value:
            if isinstance(pid, bool) or not isinstance(pid, int) or pid < 1:
                raise ValueError("All paper_ids must be positive integers.")
            if pid not in cleaned:
                cleaned.append(pid)
        return cleaned


class ResearchAnalysisResult(BaseModel):
    """Complete Version 1.0 synthesis payload persisted in ResearchAnalysisRun.result_json."""

    model_config = ConfigDict(extra="forbid")

    project_id: int = Field(..., ge=1)
    research_goal: str = Field(..., min_length=3, max_length=2000)
    status: SynthesisRunStatus
    include_abstract_fallback: bool = False
    selected_paper_ids: list[int] = Field(default_factory=list)
    synthesis: ResearchSynthesisOutput | None = None
    referenced_sources: list[SynthesisSourceReference] = Field(default_factory=list)
    citation_audit: SynthesisCitationAudit = Field(default_factory=SynthesisCitationAudit)
    warnings: list[str] = Field(default_factory=list)
    diagnostics: SynthesisDiagnostics


class ResearchAnalysisErrorResponse(BaseModel):
    """Standardized sanitized error payload for research-analysis endpoints."""

    detail: str


class ResearchAnalysisSummaryResponse(BaseModel):
    """Lightweight persisted ResearchAnalysisRun metadata for history and list views."""

    model_config = ConfigDict(extra="forbid")

    id: int
    project_id: int
    status: PersistedAnalysisStatus
    research_goal: str
    provider: str
    model: str
    is_mock: bool
    selected_paper_count: int
    analyzed_paper_count: int
    include_abstract_fallback: bool
    warnings: list[str] = Field(default_factory=list)
    diagnostics: SynthesisDiagnostics | None = None
    error_message: str | None = None
    created_at: datetime
    updated_at: datetime

    @classmethod
    def from_orm_record(cls, record: Any) -> "ResearchAnalysisSummaryResponse":
        """Map a SQLAlchemy ResearchAnalysisRun ORM instance into a summary DTO."""
        diag = (
            SynthesisDiagnostics.model_validate(record.diagnostics_json)
            if record.diagnostics_json is not None
            else None
        )
        return cls(
            id=record.id,
            project_id=record.project_id,
            status=record.status,
            research_goal=record.research_goal,
            provider=record.provider,
            model=record.model,
            is_mock=record.is_mock,
            selected_paper_count=record.selected_paper_count,
            analyzed_paper_count=record.analyzed_paper_count,
            include_abstract_fallback=record.include_abstract_fallback,
            warnings=list(record.warnings_json or []),
            diagnostics=diag,
            error_message=record.error_message,
            created_at=record.created_at,
            updated_at=record.updated_at,
        )


class ResearchAnalysisDetailResponse(ResearchAnalysisSummaryResponse):
    """Detailed persisted ResearchAnalysisRun including complete 7-section result payload."""

    result: ResearchAnalysisResult | None = None

    @classmethod
    def from_orm_record(cls, record: Any) -> "ResearchAnalysisDetailResponse":
        """Map a SQLAlchemy ResearchAnalysisRun ORM instance into a full detail DTO."""
        summary = ResearchAnalysisSummaryResponse.from_orm_record(record)
        parsed_result = (
            ResearchAnalysisResult.model_validate(record.result_json)
            if record.result_json is not None
            else None
        )
        return cls(
            **summary.model_dump(),
            result=parsed_result,
        )


class ResearchAnalysisExecuteResponse(BaseModel):
    """Response returned by POST /api/v1/projects/{project_id}/research-analysis."""

    model_config = ConfigDict(extra="forbid")

    analysis_id: int = Field(..., ge=1)
    project_id: int = Field(..., ge=1)
    status: SynthesisRunStatus
    created_at: datetime
    result: ResearchAnalysisResult


class ResearchAnalysisListResponse(BaseModel):
    """Paginated list of persisted ResearchAnalysisRun summaries for a project."""

    model_config = ConfigDict(extra="forbid")

    project_id: int = Field(..., ge=1)
    total: int = Field(..., ge=0)
    skip: int = Field(..., ge=0)
    limit: int = Field(..., ge=1)
    items: list[ResearchAnalysisSummaryResponse] = Field(default_factory=list)
