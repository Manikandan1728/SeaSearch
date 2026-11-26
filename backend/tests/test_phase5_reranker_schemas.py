"""
Tests for Phase 5 Cross-Encoder Reranker Schemas.

Validates Pydantic v2 data models for candidate representations, diagnostics,
and search result field extensions.
"""

from __future__ import annotations

import math
from datetime import UTC, datetime

from backend.app.retrieval.reranking.schemas import (
    RerankCandidate,
    RerankDiagnostics,
    RerankResult,
)
from backend.app.retrieval.schemas import HybridSearchResponse, HybridSearchResult


def test_rerank_candidate_model() -> None:
    candidate = RerankCandidate(
        document_id="doc_123",
        text="Sample candidate text for cross-encoder reranking.",
        original_rank=1,
        fusion_score=0.033,
    )
    assert candidate.document_id == "doc_123"
    assert candidate.text == "Sample candidate text for cross-encoder reranking."
    assert candidate.original_rank == 1
    assert candidate.fusion_score == 0.033


def test_rerank_result_model() -> None:
    res = RerankResult(
        document_id="doc_123",
        rerank_score=2.45,
        rerank_rank=1,
        original_rank=3,
    )
    assert res.document_id == "doc_123"
    assert math.isclose(res.rerank_score, 2.45)
    assert res.rerank_rank == 1
    assert res.original_rank == 3


def test_rerank_diagnostics_defaults() -> None:
    diag = RerankDiagnostics(
        rerank_enabled=True,
        reranked=True,
        model_name="cross-encoder/ms-marco-MiniLM-L-6-v2",
        pool_size=50,
        scored_count=50,
        latency_ms=120.5,
    )
    assert diag.rerank_enabled is True
    assert diag.reranked is True
    assert diag.fallback_used is False
    assert diag.fallback_reason is None
    assert diag.latency_ms == 120.5


def test_hybrid_search_result_rerank_fields() -> None:
    result = HybridSearchResult(
        document_id="doc_abc",
        rank=1,
        fusion_score=0.033,
        final_score=0.033,
        rerank_score=1.82,
        rerank_rank=1,
        original_text="Python async coroutines tutorial",
        published_at=datetime.now(UTC),
        source_type="synthetic",
        source_dataset="test",
    )
    assert result.rerank_score == 1.82
    assert result.rerank_rank == 1


def test_hybrid_search_response_rerank_fields() -> None:
    resp = HybridSearchResponse(
        query="test query",
        mode="hybrid",
        mode_executed="hybrid",
        reranked=True,
        rerank_diagnostics={"pool_size": 10, "latency_ms": 15.2},
    )
    assert resp.reranked is True
    assert resp.rerank_diagnostics is not None
    assert resp.rerank_diagnostics["pool_size"] == 10
