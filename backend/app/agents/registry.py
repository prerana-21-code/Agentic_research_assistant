"""Append-only, workflow-scoped TrustedEvidenceRegistry with lifecycle freeze and provenance verification."""

from collections.abc import Sequence
import re

from app.agents.schemas import (
    CandidateEvidence,
    CitationValidityStatus,
    EvidenceRef,
    RegisteredEvidence,
    extract_paper_id_from_source_id,
)
from app.core.exceptions import EvidenceRegistryError

_UNTRUSTED_TAG_RE = re.compile(
    r"<(/?)(EVIDENCE_TEXT|RETRIEVED_EVIDENCE|RESEARCH_QUESTION|PAPER_EVIDENCE|AGENT_INPUT)>",
    re.IGNORECASE,
)


def sanitize_untrusted_text(text: str) -> str:
    """Neutralize XML-style prompt boundary tags inside untrusted academic text."""
    return _UNTRUSTED_TAG_RE.sub(lambda match: f"[{match.group(1)}{match.group(2).upper()}]", text)


def _format_page_label(page_start: int | None, page_end: int | None) -> str:
    """Format human-readable page span metadata consistently."""
    if page_start is None and page_end is None:
        return "N/A"
    if page_start is not None and page_end is not None:
        if page_start == page_end:
            return f"p.{page_start}"
        return f"pp.{page_start}-{page_end}"
    single = page_start if page_start is not None else page_end
    return f"p.{single}"


def _canonical_sort_key(item: CandidateEvidence) -> tuple[int, int, int, str]:
    """Canonical ordering: chunks first (0) before abstract fallback (1), by paper_id, chunk_index, chunk_id."""
    kind_order = 0 if item.evidence_kind == "chunk" else 1
    return (item.paper_id, kind_order, item.chunk_index, item.chunk_id)


def _canonical_dedup_key(item: CandidateEvidence) -> tuple[int, str, str]:
    """Deduplication key preventing duplicate registration for the same chunk or paper abstract."""
    if item.evidence_kind == "abstract":
        return (item.paper_id, "abstract", "__abstract__")
    return (item.paper_id, "chunk", item.chunk_id)


class TrustedEvidenceRegistry:
    """Workflow-scoped, append-only registry mapping canonical paper chunks to deterministic source IDs.

    Lifecycle:
      1. Initial registration: `register_batch(..., batch_name="initial")`
      2. Planner-guided retrieval: `register_batch(..., batch_name="planner_query_...")`
         (append-only; existing source IDs never change or reassign; duplicate chunks resolve
         to their already-registered source_id)
      3. `freeze()`: locks registration permanently before PaperAnalysisAgent and downstream stages run.
    """

    def __init__(self) -> None:
        self._frozen: bool = False
        self._by_source_id: dict[str, RegisteredEvidence] = {}
        self._by_canonical_key: dict[tuple[int, str, str], str] = {}
        self._paper_next_seq: dict[int, int] = {}

    @property
    def is_frozen(self) -> bool:
        """Return True once freeze() has locked the registry against further writes."""
        return self._frozen

    def __len__(self) -> int:
        return len(self._by_source_id)

    def freeze(self) -> None:
        """Freeze the registry permanently before downstream PaperAnalysisAgent execution."""
        self._frozen = True

    @classmethod
    def from_snapshot(
        cls,
        records: Sequence[RegisteredEvidence],
        *,
        freeze: bool = True,
    ) -> "TrustedEvidenceRegistry":
        """Reconstruct a TrustedEvidenceRegistry view preserving existing workflow source IDs."""
        registry = cls()
        for rec in records:
            if rec.source_id in registry._by_source_id:
                existing = registry._by_source_id[rec.source_id]
                if existing != rec:
                    raise EvidenceRegistryError(
                        f"Conflicting duplicate snapshot entry for source_id '{rec.source_id}'.",
                        status_code=409,
                    )
                continue

            kind_key = "__abstract__" if rec.evidence_kind == "abstract" else rec.chunk_id
            dedup_key = (rec.paper_id, rec.evidence_kind, kind_key)
            if dedup_key in registry._by_canonical_key:
                raise EvidenceRegistryError(
                    f"Duplicate canonical evidence key in snapshot for {dedup_key}.",
                    status_code=409,
                )

            registry._by_source_id[rec.source_id] = rec
            registry._by_canonical_key[dedup_key] = rec.source_id
            if rec.evidence_kind == "chunk":
                try:
                    num = int(rec.source_id.rsplit("-S", 1)[1])
                    registry._paper_next_seq[rec.paper_id] = max(
                        registry._paper_next_seq.get(rec.paper_id, 1),
                        num + 1,
                    )
                except (IndexError, ValueError):
                    pass

        if freeze:
            registry.freeze()
        return registry

    def register(
        self,
        candidate: CandidateEvidence,
        *,
        batch_name: str = "initial",
    ) -> RegisteredEvidence:
        """Register one CandidateEvidence item deterministically (delegates to register_batch)."""
        return self.register_batch([candidate], batch_name=batch_name)[0]

    def register_batch(
        self,
        candidates: Sequence[CandidateEvidence],
        *,
        batch_name: str = "initial",
    ) -> list[RegisteredEvidence]:
        """Register a batch of evidence deterministically in canonical order while unfrozen.

        Ordering uses `(paper_id, evidence_kind_order, chunk_index, chunk_id)` rather than
        retrieval rank so repeated runs over the same chunk set always mint identical IDs.
        Existing registrations keep their original `source_id` unchanged (append-only).
        """
        if self._frozen:
            raise EvidenceRegistryError(
                "TrustedEvidenceRegistry is frozen; cannot register additional evidence after freeze().",
                status_code=409,
            )

        cleaned_batch = (batch_name or "").strip() or "initial"
        sorted_candidates = sorted(candidates, key=_canonical_sort_key)

        results: list[RegisteredEvidence] = []
        for item in sorted_candidates:
            dedup_key = _canonical_dedup_key(item)
            existing_id = self._by_canonical_key.get(dedup_key)
            if existing_id is not None:
                existing_record = self._by_source_id[existing_id]
                self._assert_consistent_duplicate(existing_record, item)
                results.append(existing_record)
                continue

            if item.evidence_kind == "abstract":
                source_id = f"PAPER-{item.paper_id}-ABS-1"
            else:
                seq = self._paper_next_seq.get(item.paper_id, 1)
                source_id = f"PAPER-{item.paper_id}-S{seq}"
                self._paper_next_seq[item.paper_id] = seq + 1

            if source_id in self._by_source_id:
                raise EvidenceRegistryError(
                    f"Collision detected while assigning source_id '{source_id}'.",
                    status_code=409,
                )

            record = RegisteredEvidence(
                source_id=source_id,
                paper_id=item.paper_id,
                chunk_id=item.chunk_id,
                chunk_index=item.chunk_index,
                evidence_kind=item.evidence_kind,
                text=item.text,
                page_start=item.page_start,
                page_end=item.page_end,
                title=item.title,
                doi=item.doi,
                publication_year=item.publication_year,
                source=item.source,
                registration_batch=cleaned_batch,
            )
            self._by_source_id[source_id] = record
            self._by_canonical_key[dedup_key] = source_id
            results.append(record)

        return results

    @staticmethod
    def _assert_consistent_duplicate(
        existing: RegisteredEvidence,
        incoming: CandidateEvidence,
    ) -> None:
        """Fail closed if a duplicate canonical key arrives with conflicting provenance or text."""
        if existing.chunk_index != incoming.chunk_index:
            raise EvidenceRegistryError(
                f"Conflicting chunk_index for already-registered {existing.source_id} "
                f"(paper_id={existing.paper_id}, chunk_id='{existing.chunk_id}'): "
                f"expected {existing.chunk_index}, got {incoming.chunk_index}.",
                status_code=409,
            )
        if existing.text != incoming.text:
            raise EvidenceRegistryError(
                f"Conflicting chunk text for already-registered {existing.source_id} "
                f"(paper_id={existing.paper_id}, chunk_id='{existing.chunk_id}').",
                status_code=409,
            )
        if existing.page_start != incoming.page_start or existing.page_end != incoming.page_end:
            raise EvidenceRegistryError(
                f"Conflicting page span for already-registered {existing.source_id} "
                f"(paper_id={existing.paper_id}, chunk_id='{existing.chunk_id}').",
                status_code=409,
            )

    def has_source(self, source_id: str) -> bool:
        """Return True if `source_id` exists in this registry."""
        return source_id in self._by_source_id

    def get(self, source_id: str) -> RegisteredEvidence | None:
        """Return RegisteredEvidence for `source_id`, or None if unregistered."""
        return self._by_source_id.get(source_id)

    def require(self, source_id: str) -> RegisteredEvidence:
        """Return RegisteredEvidence for `source_id`, raising EvidenceRegistryError if missing."""
        record = self._by_source_id.get(source_id)
        if record is None:
            raise EvidenceRegistryError(
                f"Unknown workflow source_id '{source_id}' in TrustedEvidenceRegistry.",
                status_code=400,
            )
        return record

    def resolve_source_id(
        self,
        paper_id: int,
        chunk_id: str,
        *,
        evidence_kind: str = "chunk",
    ) -> str | None:
        """Look up an existing workflow source_id by canonical paper/chunk identity."""
        key_id = "__abstract__" if evidence_kind == "abstract" else chunk_id.strip()
        kind = "abstract" if evidence_kind == "abstract" else "chunk"
        return self._by_canonical_key.get((paper_id, kind, key_id))

    def paper_ids(self) -> tuple[int, ...]:
        """Return sorted tuple of distinct paper IDs present in the registry."""
        return tuple(sorted({record.paper_id for record in self._by_source_id.values()}))

    def list_all(self) -> tuple[RegisteredEvidence, ...]:
        """Return an immutable snapshot of all registered evidence sorted canonically."""
        records = sorted(
            self._by_source_id.values(),
            key=lambda rec: (
                rec.paper_id,
                0 if rec.evidence_kind == "chunk" else 1,
                rec.chunk_index,
                rec.chunk_id,
            ),
        )
        return tuple(records)

    def list_by_paper(self, paper_id: int) -> tuple[RegisteredEvidence, ...]:
        """Return an immutable snapshot of registered evidence belonging to `paper_id`."""
        return tuple(rec for rec in self.list_all() if rec.paper_id == paper_id)

    def to_evidence_ref(self, source_id: str) -> EvidenceRef:
        """Build a verified EvidenceRef populated from trusted registry metadata."""
        record = self.require(source_id)
        return EvidenceRef(
            source_id=record.source_id,
            paper_id=record.paper_id,
            chunk_id=record.chunk_id,
            doi=record.doi,
            page_start=record.page_start,
            page_end=record.page_end,
        )

    def verify_evidence_ref(
        self,
        ref: EvidenceRef,
    ) -> tuple[CitationValidityStatus, list[str]]:
        """Deterministically verify citation existence and provenance against trusted records.

        Note: Returning `valid_provenance` proves only that the source ID and attached
        provenance metadata match TrustedEvidenceRegistry—NOT semantic claim entailment.
        """
        issues: list[str] = []

        embedded_paper_id = extract_paper_id_from_source_id(ref.source_id)
        if ref.paper_id != embedded_paper_id:
            issues.append(
                f"Citation {ref.source_id} declares paper_id={ref.paper_id}, "
                f"which disagrees with source_id paper {embedded_paper_id}."
            )

        record = self._by_source_id.get(ref.source_id)
        if record is None:
            issues.append(
                f"Source ID '{ref.source_id}' does not exist in TrustedEvidenceRegistry."
            )
            return "unknown_source_id", issues

        if ref.paper_id != record.paper_id:
            issues.append(
                f"Paper ID mismatch for {ref.source_id}: expected {record.paper_id}, got {ref.paper_id}."
            )
        if ref.chunk_id is not None and ref.chunk_id != record.chunk_id:
            issues.append(
                f"Chunk ID mismatch for {ref.source_id}: expected '{record.chunk_id}', got '{ref.chunk_id}'."
            )
        if ref.doi is not None and ref.doi != record.doi:
            issues.append(
                f"DOI mismatch for {ref.source_id}: expected '{record.doi}', got '{ref.doi}'."
            )
        if ref.page_start is not None and ref.page_start != record.page_start:
            issues.append(
                f"page_start mismatch for {ref.source_id}: expected {record.page_start}, got {ref.page_start}."
            )
        if ref.page_end is not None and ref.page_end != record.page_end:
            issues.append(
                f"page_end mismatch for {ref.source_id}: expected {record.page_end}, got {ref.page_end}."
            )

        if issues:
            return "provenance_mismatch", issues
        return "valid_provenance", []

    def format_evidence_block(
        self,
        source_ids: Sequence[str] | None = None,
        *,
        escape_untrusted: bool = True,
    ) -> str:
        """Render registered evidence blocks with immutable `[PAPER-{id}-S{n}]` headers and untrusted markers."""
        if source_ids is None:
            records = self.list_all()
        else:
            seen: set[str] = set()
            ordered_records: list[RegisteredEvidence] = []
            for sid in source_ids:
                if sid not in seen:
                    seen.add(sid)
                    ordered_records.append(self.require(sid))
            records = tuple(ordered_records)

        if not records:
            return ""

        blocks: list[str] = []
        for rec in records:
            title_str = rec.title.strip() if rec.title and rec.title.strip() else "Untitled Paper"
            year_str = str(rec.publication_year) if rec.publication_year is not None else "N/A"
            doi_str = rec.doi.strip() if rec.doi and rec.doi.strip() else "N/A"
            page_str = _format_page_label(rec.page_start, rec.page_end)
            header = (
                f"[{rec.source_id}] Title: {title_str} | Paper ID: {rec.paper_id} | "
                f"Kind: {rec.evidence_kind} | Chunk ID: {rec.chunk_id} | "
                f"Chunk Index: {rec.chunk_index} | Pages: {page_str} | Year: {year_str} | DOI: {doi_str}"
            )
            body = sanitize_untrusted_text(rec.text) if escape_untrusted else rec.text
            blocks.append(f"{header}\n<EVIDENCE_TEXT>\n{body}\n</EVIDENCE_TEXT>")

        return "\n\n".join(blocks)
