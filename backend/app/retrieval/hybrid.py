"""
SeaSearch — Hybrid Search Service and Orchestration.

Coordinates lexical BM25 retrieval, dense semantic vector search, Reciprocal
Rank Fusion (RRF), duplicate collapsing, quality adjustment, and SQLite hydration.
Implements explicit failure and degradation policies.
"""

from __future__ import annotations

import logging
import time
from typing import Any

from backend.app.retrieval.bm25 import BM25RetrievalAdapter
from backend.app.retrieval.deduplication import collapse_duplicate_results
from backend.app.retrieval.fusion import DEFAULT_RRF_K, reciprocal_rank_fusion
from backend.app.retrieval.quality import apply_quality_adjustments
from backend.app.retrieval.schemas import (
    HybridSearchResponse,
    HybridSearchResult,
    RetrievalCandidate,
    ScoredDocument,
    SearchMode,
)
from backend.app.retrieval.semantic import SemanticSearchService
from backend.app.storage.repository import MessageRepository

if False:  # TYPE_CHECKING
    from backend.app.retrieval.reranking.service import CrossEncoderReranker

logger = logging.getLogger(__name__)


class ServiceUnavailableError(Exception):
    """Raised when an essential retrieval branch is unavailable and degradation is not permitted."""


class HybridSearchService:
    """
    Main entry point for SeaSearch information retrieval.
    """

    def __init__(
        self,
        bm25_adapter: BM25RetrievalAdapter,
        semantic_service: SemanticSearchService,
        message_repo: MessageRepository,
        reranker: CrossEncoderReranker | None = None,
    ) -> None:
        self.bm25_adapter = bm25_adapter
        self.semantic_service = semantic_service
        self.message_repo = message_repo
        self.reranker = reranker

    def search(
        self,
        query: str,
        mode: SearchMode | str = SearchMode.HYBRID,
        top_k: int = 10,
        candidate_depth: int | None = None,
        rrf_k: int = DEFAULT_RRF_K,
        channel_id: str | None = None,
        collapse_duplicates: bool = True,
        quality_adjustment: bool = False,
        allow_degraded: bool = False,
        rerank: bool | None = None,
        rerank_pool_size: int | None = None,
    ) -> HybridSearchResponse:
        """
        Execute search across configured retrieval branches.
        """
        start_time = time.perf_counter()

        # 1. Query validation
        if not query or not query.strip():
            raise ValueError("Query string cannot be empty or pure whitespace.")
        cleaned_query = query.strip()

        # 2. Mode validation
        try:
            target_mode = SearchMode(mode)
        except ValueError as exc:
            raise ValueError(f"Invalid search mode '{mode}'. Choose from: bm25, semantic, hybrid.") from exc

        # 3. Candidate depth
        is_rerank_active = bool(rerank)
        actual_pool_size = rerank_pool_size or 50
        base_depth = candidate_depth or max(top_k * 5, 50)
        depth = max(base_depth, actual_pool_size) if is_rerank_active else base_depth

        # 4. Execute retrieval branches
        bm25_candidates: list[RetrievalCandidate] = []
        semantic_candidates: list[RetrievalCandidate] = []
        bm25_error: Exception | None = None
        semantic_error: Exception | None = None

        if target_mode in (SearchMode.BM25, SearchMode.HYBRID):
            try:
                bm25_candidates = self.bm25_adapter.retrieve(
                    query=cleaned_query,
                    limit=depth,
                    channel_id=channel_id,
                )
            except Exception as exc:
                logger.error("BM25 retrieval branch failed: %s", exc)
                bm25_error = exc

        if target_mode in (SearchMode.SEMANTIC, SearchMode.HYBRID):
            try:
                semantic_candidates = self.semantic_service.retrieve_candidates(
                    query=cleaned_query,
                    limit=depth,
                    channel_id=channel_id,
                )
            except Exception as exc:
                logger.error("Semantic retrieval branch failed: %s", exc)
                semantic_error = exc

        # 5. Handle failures & degradation policies
        mode_executed = target_mode.value
        degraded = False

        if target_mode == SearchMode.BM25 and bm25_error:
            raise ServiceUnavailableError(f"BM25 retrieval failed: {bm25_error}") from bm25_error

        if target_mode == SearchMode.SEMANTIC and semantic_error:
            raise ServiceUnavailableError(f"Semantic retrieval failed: {semantic_error}") from semantic_error

        if target_mode == SearchMode.HYBRID:
            if bm25_error and semantic_error:
                raise ServiceUnavailableError("Both BM25 and Semantic retrieval branches failed.")
            if semantic_error:
                if not allow_degraded:
                    raise ServiceUnavailableError(
                        f"Semantic branch unavailable: {semantic_error}. Set allow_degraded=True to fallback to BM25."
                    )
                mode_executed = "bm25"
                degraded = True
            elif bm25_error:
                if not allow_degraded:
                    raise ServiceUnavailableError(
                        f"BM25 branch unavailable: {bm25_error}. Set allow_degraded=True to fallback to Semantic."
                    )
                mode_executed = "semantic"
                degraded = True

        # 6. Rank Fusion or Single-branch score mapping
        scored_docs: list[ScoredDocument] = []
        if mode_executed == SearchMode.HYBRID.value:
            scored_docs = reciprocal_rank_fusion(
                candidate_lists=[bm25_candidates, semantic_candidates],
                k=rrf_k,
            )
        elif mode_executed == SearchMode.BM25.value:
            scored_docs = reciprocal_rank_fusion(
                candidate_lists=[bm25_candidates],
                k=rrf_k,
            )
        else:  # semantic
            scored_docs = reciprocal_rank_fusion(
                candidate_lists=[semantic_candidates],
                k=rrf_k,
            )

        total_candidates = len(scored_docs)

        # 7. Hydrate canonical messages from SQLite
        hydrated_results: list[HybridSearchResult] = []
        content_hash_map: dict[str, str] = {}
        text_map: dict[str, str] = {}

        for rank, scored in enumerate(scored_docs, start=1):
            msg = self.message_repo.get_by_document_id(scored.document_id)
            if msg is None:
                continue

            content_hash_map[msg.document_id] = msg.content_hash
            text_map[msg.document_id] = msg.normalized_text

            hydrated_results.append(
                HybridSearchResult(
                    document_id=msg.document_id,
                    rank=rank,
                    fusion_score=scored.fusion_score,
                    bm25_rank=scored.bm25_rank,
                    semantic_rank=scored.semantic_rank,
                    bm25_raw_score=scored.bm25_raw_score,
                    semantic_distance=scored.semantic_distance,
                    semantic_similarity=scored.semantic_similarity,
                    quality_adjustment=0.0,
                    final_score=scored.fusion_score,
                    duplicate_group_size=1,
                    original_text=msg.original_text,
                    channel_title=msg.channel_title,
                    channel_username=msg.channel_username,
                    published_at=msg.published_at,
                    source_type=msg.source_type.value,
                    source_dataset=msg.source_dataset,
                    message_url=msg.message_url,
                    metadata=msg.metadata,
                )
            )

        # 8. Apply quality adjustment if requested
        if quality_adjustment:
            scored_with_quality = apply_quality_adjustments(
                documents=scored_docs,
                text_map=text_map,
                enabled=True,
            )
            # Reorder hydrated results to match adjusted order
            doc_map = {res.document_id: res for res in hydrated_results}
            reordered: list[HybridSearchResult] = []
            for rank, s_doc in enumerate(scored_with_quality, start=1):
                if s_doc.document_id in doc_map:
                    item = doc_map[s_doc.document_id]
                    item.quality_adjustment = s_doc.quality_adjustment
                    item.final_score = s_doc.adjusted_score
                    item.rank = rank
                    reordered.append(item)
            hydrated_results = reordered

        # 9. Apply duplicate collapse
        if collapse_duplicates:
            hydrated_results = collapse_duplicate_results(
                results=hydrated_results,
                content_hash_map=content_hash_map,
                enabled=True,
            )

        # 10. Apply cross-encoder reranking if requested
        reranked = False
        rerank_diagnostics: dict[str, Any] | None = None

        if is_rerank_active:
            try:
                reranker_instance = self.reranker
                if reranker_instance is None:
                    from backend.app.retrieval.reranking.service import CrossEncoderReranker
                    reranker_instance = CrossEncoderReranker()
                    self.reranker = reranker_instance

                hydrated_results, r_diag = reranker_instance.rerank(
                    query=cleaned_query,
                    candidates=hydrated_results,
                    pool_size=actual_pool_size,
                )
                reranked = r_diag.reranked
                rerank_diagnostics = r_diag.model_dump()
            except Exception as exc:
                logger.error("Reranking execution failed in hybrid service: %s", exc)
                reranked = False
                rerank_diagnostics = {
                    "rerank_enabled": True,
                    "reranked": False,
                    "fallback_used": True,
                    "fallback_reason": str(exc),
                }

        # 11. Truncate to top_k
        final_results = hydrated_results[:top_k]

        elapsed_ms = round((time.perf_counter() - start_time) * 1000, 2)

        # 12. Determine index coverage and status
        index_coverage_ratio = 1.0
        index_status = "complete"
        degradation_reason: str | None = None
        surviving_branch: str | None = None

        if degraded:
            index_status = "degraded"
            surviving_branch = mode_executed
            degradation_reason = str(semantic_error) if semantic_error else str(bm25_error)
        elif target_mode in (SearchMode.SEMANTIC, SearchMode.HYBRID):
            try:
                chroma_count = getattr(self.semantic_service, "count_vectors", lambda: None)()
                total_messages = self.message_repo.count_messages()
                if chroma_count is not None and total_messages > 0:
                    index_coverage_ratio = round(chroma_count / total_messages, 4)
                    if index_coverage_ratio < 0.999:
                        index_status = "partial"
            except Exception:
                pass

        return HybridSearchResponse(
            query=cleaned_query,
            mode=target_mode.value,
            mode_executed=mode_executed,
            total_candidates=total_candidates,
            returned_count=len(final_results),
            results=final_results,
            latency_ms=elapsed_ms,
            index_coverage_status=index_status,
            index_coverage_ratio=index_coverage_ratio,
            index_status=index_status,
            reranked=reranked,
            rerank_diagnostics=rerank_diagnostics,
            degraded=degraded,
            degradation_reason=degradation_reason,
            surviving_branch=surviving_branch,
        )
