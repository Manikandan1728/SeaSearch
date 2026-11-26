"""
SeaSearch — Cross-Encoder Reranking Service.

Scores (query, candidate_document) pairs using a cross-encoder model,
applies deterministic tie-breaking, handles invalid/infinite scores,
and preserves original retrieval provenance and diagnostic metadata.
"""

from __future__ import annotations

import logging
import math
import time

from backend.app.core.config import Settings, get_settings
from backend.app.retrieval.reranking.model import CrossEncoderModelManager
from backend.app.retrieval.reranking.schemas import RerankDiagnostics
from backend.app.retrieval.schemas import HybridSearchResult

logger = logging.getLogger(__name__)


class CrossEncoderReranker:
    """
    Production Cross-Encoder reranking service.

    Accepts candidates from first-stage retrieval (e.g. RRF hybrid results),
    scores query-document pairs, and deterministically sorts candidates by rerank score.
    """

    def __init__(
        self,
        settings: Settings | None = None,
        model_manager: CrossEncoderModelManager | None = None,
    ) -> None:
        self._settings = settings or get_settings()
        self._manager = model_manager or CrossEncoderModelManager.get_instance()

    def rerank(
        self,
        query: str,
        candidates: list[HybridSearchResult],
        pool_size: int | None = None,
        batch_size: int | None = None,
    ) -> tuple[list[HybridSearchResult], RerankDiagnostics]:
        """
        Rerank the top `pool_size` candidates using the cross-encoder.

        Preserves un-reranked candidates beyond `pool_size` at the tail in their
        original relative order.

        Args:
            query: The search query string.
            candidates: Hydrated results from first-stage retrieval.
            pool_size: Maximum candidates to re-score (default from settings).
            batch_size: Cross-encoder inference batch size.

        Returns:
            A tuple of (reordered_candidates, diagnostics).
        """
        start_time = time.perf_counter()
        target_model = getattr(self._settings, "rerank_model", "cross-encoder/ms-marco-MiniLM-L-6-v2")
        actual_pool_size = pool_size or getattr(self._settings, "rerank_pool_size", 50)
        actual_batch_size = batch_size or getattr(self._settings, "rerank_batch_size", 16)
        max_length = getattr(self._settings, "rerank_max_length", 512)

        # 1. Edge case: empty query or empty candidates
        if not candidates:
            return [], RerankDiagnostics(
                rerank_enabled=True,
                reranked=False,
                model_name=target_model,
                pool_size=0,
                scored_count=0,
                latency_ms=0.0,
            )

        cleaned_query = query.strip()
        if not cleaned_query:
            # Query is empty/whitespace; return candidates in original order
            return candidates, RerankDiagnostics(
                rerank_enabled=True,
                reranked=False,
                model_name=target_model,
                pool_size=len(candidates),
                scored_count=0,
                latency_ms=0.0,
                fallback_used=True,
                fallback_reason="Query string is empty or whitespace only.",
            )

        # 2. Slice candidate pool to rerank
        pool = candidates[:actual_pool_size]
        tail = candidates[actual_pool_size:]

        try:
            model = self._manager.get_model(
                model_name_or_path=target_model,
                device=getattr(self._settings, "embedding_device", "cpu"),
                max_length=max_length,
            )

            # Build query-document pairs
            # Prefer normalized_text; fallback to original_text if empty
            pairs = []
            for item in pool:
                doc_text = item.original_text or ""
                # Cross-encoder expects string pairs
                pairs.append((cleaned_query, doc_text.strip()))

            # Compute cross-encoder scores (raw logits)
            raw_scores = model.predict(
                pairs,
                batch_size=actual_batch_size,
                show_progress_bar=False,
            )

            # Map scores back and sanitize NaN/Inf
            scored_items: list[tuple[float, float, str, HybridSearchResult]] = []
            for item, raw_score in zip(pool, raw_scores, strict=True):
                score_val = float(raw_score)
                if math.isnan(score_val) or math.isinf(score_val):
                    logger.warning("Sanitizing invalid rerank score %s for %s", score_val, item.document_id)
                    score_val = -1e9  # Push to bottom

                item.rerank_score = score_val
                # Deterministic sorting key: (-rerank_score, -fusion_score, document_id)
                scored_items.append((-score_val, -item.fusion_score, item.document_id, item))

            # Deterministic sort
            scored_items.sort(key=lambda t: (t[0], t[1], t[2]))
            reranked_pool = [t[3] for t in scored_items]

            # Reassign ranks 1..N
            for rank, item in enumerate(reranked_pool, start=1):
                item.rank = rank
                item.rerank_rank = rank

            # Reassign ranks for tail items if any
            for rank, item in enumerate(tail, start=len(reranked_pool) + 1):
                item.rank = rank
                item.rerank_rank = None
                item.rerank_score = None

            final_candidates = reranked_pool + tail
            elapsed_ms = round((time.perf_counter() - start_time) * 1000, 2)

            diagnostics = RerankDiagnostics(
                rerank_enabled=True,
                reranked=True,
                model_name=target_model,
                pool_size=len(pool),
                scored_count=len(pool),
                latency_ms=elapsed_ms,
                fallback_used=False,
            )
            return final_candidates, diagnostics

        except Exception as exc:
            logger.error("Reranking failed: %s. Falling back to first-stage hybrid ranking.", exc)
            elapsed_ms = round((time.perf_counter() - start_time) * 1000, 2)
            diagnostics = RerankDiagnostics(
                rerank_enabled=True,
                reranked=False,
                model_name=target_model,
                pool_size=len(pool),
                scored_count=0,
                latency_ms=elapsed_ms,
                fallback_used=True,
                fallback_reason=str(exc),
            )
            return candidates, diagnostics
