"""Academic paper collectors and deduplication components."""

from app.collectors.base import (
    AsyncRateLimiter,
    BaseCollector,
    CollectorPageResult,
    CollectorSearchParams,
    NormalizedPaper,
    SourceMetadataRecord,
)
from app.collectors.deduplicator import (
    DeduplicatedPaper,
    DeduplicationResult,
    PaperDeduplicator,
)
from app.collectors.openalex import OpenAlexCollector, reconstruct_abstract
from app.collectors.semantic_scholar import SemanticScholarCollector
from app.collectors.service import PaperCollectionService

__all__ = [
    "AsyncRateLimiter",
    "BaseCollector",
    "CollectorPageResult",
    "CollectorSearchParams",
    "DeduplicatedPaper",
    "DeduplicationResult",
    "NormalizedPaper",
    "OpenAlexCollector",
    "PaperCollectionService",
    "PaperDeduplicator",
    "SemanticScholarCollector",
    "SourceMetadataRecord",
    "reconstruct_abstract",
]
