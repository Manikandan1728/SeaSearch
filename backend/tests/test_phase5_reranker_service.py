"""
Tests for Phase 5 CrossEncoderReranker Service.

Validates candidate scoring, deterministic tie-breaking, invalid score sanitization,
candidate pool slicing, and safe fallback on exceptions.
"""

from __future__ import annotations

from datetime import UTC, datetime
from unittest.mock import MagicMock

import numpy as np

from backend.app.retrieval.reranking.service import CrossEncoderReranker
from backend.app.retrieval.schemas import HybridSearchResult


def _create_candidate(doc_id: str, text: str, fusion_score: float, rank: int) -> HybridSearchResult:
    return HybridSearchResult(
        document_id=doc_id,
        rank=rank,
        fusion_score=fusion_score,
        final_score=fusion_score,
        original_text=text,
        published_at=datetime.now(UTC),
        source_type="synthetic",
        source_dataset="test",
    )


def test_reranker_empty_candidates() -> None:
    reranker = CrossEncoderReranker()
    reordered, diag = reranker.rerank(query="test", candidates=[])
    assert reordered == []
    assert diag.reranked is False
    assert diag.pool_size == 0


def test_reranker_empty_query() -> None:
    candidates = [_create_candidate("doc_1", "text 1", 0.03, 1)]
    reranker = CrossEncoderReranker()
    reordered, diag = reranker.rerank(query="   ", candidates=candidates)
    assert reordered == candidates
    assert diag.reranked is False
    assert diag.fallback_used is True


def test_reranker_scoring_and_reordering() -> None:
    mock_model = MagicMock()
    # Predict returns logits where doc_2 gets higher score than doc_1
    mock_model.predict.return_value = np.array([1.2, 4.5])

    mock_manager = MagicMock()
    mock_manager.get_model.return_value = mock_model

    reranker = CrossEncoderReranker(model_manager=mock_manager)
    c1 = _create_candidate("doc_1", "Low relevance doc", 0.033, 1)
    c2 = _create_candidate("doc_2", "High relevance doc", 0.016, 2)

    results, diag = reranker.rerank(query="query", candidates=[c1, c2], pool_size=10)

    assert diag.reranked is True
    assert diag.fallback_used is False
    assert len(results) == 2
    # doc_2 should be ranked #1 because its score is 4.5 > 1.2
    assert results[0].document_id == "doc_2"
    assert results[0].rank == 1
    assert results[0].rerank_rank == 1
    assert results[0].rerank_score == 4.5

    assert results[1].document_id == "doc_1"
    assert results[1].rank == 2
    assert results[1].rerank_rank == 2
    assert results[1].rerank_score == 1.2


def test_reranker_deterministic_tie_breaking() -> None:
    mock_model = MagicMock()
    # Identical cross-encoder scores (2.0)
    mock_model.predict.return_value = np.array([2.0, 2.0, 2.0])

    mock_manager = MagicMock()
    mock_manager.get_model.return_value = mock_model

    reranker = CrossEncoderReranker(model_manager=mock_manager)
    # c_b and c_c have same fusion score 0.02, but different doc_id
    # c_a has higher fusion score 0.03
    c_b = _create_candidate("doc_b", "text b", 0.02, 2)
    c_a = _create_candidate("doc_a", "text a", 0.03, 1)
    c_c = _create_candidate("doc_c", "text c", 0.02, 3)

    results, _ = reranker.rerank(query="query", candidates=[c_b, c_a, c_c])
    # Tie-break order: (-rerank_score, -fusion_score, document_id)
    # 1st: doc_a (highest fusion_score 0.03)
    # 2nd: doc_b (fusion_score 0.02, lexicographical 'doc_b' < 'doc_c')
    # 3rd: doc_c (fusion_score 0.02, 'doc_c')
    assert [r.document_id for r in results] == ["doc_a", "doc_b", "doc_c"]


def test_reranker_nan_inf_sanitization() -> None:
    mock_model = MagicMock()
    # One valid, one NaN, one Inf
    mock_model.predict.return_value = np.array([1.5, float("nan"), float("inf")])

    mock_manager = MagicMock()
    mock_manager.get_model.return_value = mock_model

    reranker = CrossEncoderReranker(model_manager=mock_manager)
    c1 = _create_candidate("doc_valid", "text", 0.03, 1)
    c2 = _create_candidate("doc_nan", "text", 0.02, 2)
    c3 = _create_candidate("doc_inf", "text", 0.01, 3)

    results, _ = reranker.rerank(query="query", candidates=[c1, c2, c3])
    # doc_valid (1.5) should be first; doc_nan and doc_inf sanitized to -1e9
    assert results[0].document_id == "doc_valid"
    assert results[0].rerank_score == 1.5
    assert results[1].rerank_score == -1e9
    assert results[2].rerank_score == -1e9


def test_reranker_pool_slicing_preserves_tail() -> None:
    mock_model = MagicMock()
    mock_model.predict.return_value = np.array([0.5, 3.0])  # only 2 candidates scored

    mock_manager = MagicMock()
    mock_manager.get_model.return_value = mock_model

    reranker = CrossEncoderReranker(model_manager=mock_manager)
    c1 = _create_candidate("doc_1", "text", 0.05, 1)
    c2 = _create_candidate("doc_2", "text", 0.04, 2)
    c3 = _create_candidate("doc_3", "text", 0.03, 3)
    c4 = _create_candidate("doc_4", "text", 0.02, 4)

    # Pool size = 2
    results, diag = reranker.rerank(query="query", candidates=[c1, c2, c3, c4], pool_size=2)
    assert diag.pool_size == 2
    assert diag.scored_count == 2
    assert len(results) == 4

    # Reranked pool: doc_2 (3.0), then doc_1 (0.5)
    assert results[0].document_id == "doc_2"
    assert results[0].rank == 1
    assert results[1].document_id == "doc_1"
    assert results[1].rank == 2

    # Tail preserved in original relative order: doc_3, then doc_4
    assert results[2].document_id == "doc_3"
    assert results[2].rank == 3
    assert results[2].rerank_score is None

    assert results[3].document_id == "doc_4"
    assert results[3].rank == 4
    assert results[3].rerank_score is None


def test_reranker_safe_fallback_on_exception() -> None:
    mock_model = MagicMock()
    mock_model.predict.side_effect = RuntimeError("GPU out of memory or inference crash")

    mock_manager = MagicMock()
    mock_manager.get_model.return_value = mock_model

    reranker = CrossEncoderReranker(model_manager=mock_manager)
    c1 = _create_candidate("doc_1", "text", 0.05, 1)
    c2 = _create_candidate("doc_2", "text", 0.04, 2)

    results, diag = reranker.rerank(query="query", candidates=[c1, c2])
    # Returns original candidates on exception
    assert results == [c1, c2]
    assert diag.reranked is False
    assert diag.fallback_used is True
    assert "GPU out of memory" in str(diag.fallback_reason)
