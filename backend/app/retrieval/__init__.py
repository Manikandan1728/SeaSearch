"""SeaSearch information retrieval subsystem."""

from backend.app.retrieval.bm25 import BM25RetrievalAdapter, build_fts5_query
from backend.app.retrieval.deduplication import collapse_duplicate_results
from backend.app.retrieval.fusion import DEFAULT_RRF_K, reciprocal_rank_fusion
from backend.app.retrieval.hybrid import HybridSearchService, ServiceUnavailableError
from backend.app.retrieval.quality import apply_quality_adjustments, compute_quality_adjustment
from backend.app.retrieval.schemas import (
    HybridSearchResponse,
    HybridSearchResult,
    RetrievalCandidate,
    ScoredDocument,
    SearchMode,
)
from backend.app.retrieval.semantic import (
    SemanticRetrievalAdapter,
    SemanticSearchResult,
    SemanticSearchService,
)

__all__ = [
    "DEFAULT_RRF_K",
    "BM25RetrievalAdapter",
    "HybridSearchResponse",
    "HybridSearchResult",
    "HybridSearchService",
    "RetrievalCandidate",
    "ScoredDocument",
    "SearchMode",
    "SemanticRetrievalAdapter",
    "SemanticSearchResult",
    "SemanticSearchService",
    "ServiceUnavailableError",
    "apply_quality_adjustments",
    "build_fts5_query",
    "collapse_duplicate_results",
    "compute_quality_adjustment",
    "reciprocal_rank_fusion",
]
