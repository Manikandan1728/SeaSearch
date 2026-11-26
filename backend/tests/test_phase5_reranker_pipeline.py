"""
Tests for Phase 5 HybridSearchService Reranker Pipeline Integration.

Validates that reranking is disabled by default, executes when requested,
and cleanly falls back to pure hybrid on errors.
"""

from __future__ import annotations

from datetime import UTC, datetime
from unittest.mock import MagicMock

from backend.app.ingestion.schemas import CanonicalMessage, SourceType
from backend.app.retrieval.hybrid import HybridSearchService
from backend.app.retrieval.reranking.schemas import RerankDiagnostics
from backend.app.retrieval.schemas import RetrievalCandidate, SearchMode


def _make_msg(doc_id: str, text: str) -> CanonicalMessage:
    h = (f"hash_{doc_id}" + "0" * 64)[:64]
    return CanonicalMessage(
        document_id=doc_id,
        channel_id="chan",
        channel_title="Test Channel",
        channel_username="test_channel",
        message_id=doc_id,
        message_url=f"https://t.me/test_channel/{doc_id}",
        original_text=text,
        normalized_text=text.lower(),
        published_at=datetime.now(UTC),
        source_type=SourceType.SYNTHETIC,
        source_dataset="test",
        content_hash=h,
    )


def test_hybrid_service_reranking_disabled_by_default() -> None:
    doc_id = "synthetic:test:chan:msg1"
    bm25 = MagicMock()
    bm25.retrieve.return_value = [
        RetrievalCandidate(
            document_id=doc_id,
            retrieval_source="bm25",
            rank=1,
            raw_score=10.0,
            score_semantics="bm25_ascending_best",
        )
    ]
    semantic = MagicMock()
    semantic.retrieve_candidates.return_value = []
    repo = MagicMock()
    repo.get_by_document_id.return_value = _make_msg("msg1", "sample text")

    mock_reranker = MagicMock()
    service = HybridSearchService(
        bm25_adapter=bm25,
        semantic_service=semantic,
        message_repo=repo,
        reranker=mock_reranker,
    )

    resp = service.search(query="test query", mode=SearchMode.HYBRID)
    # Reranker should not be called when rerank is False/default
    mock_reranker.rerank.assert_not_called()
    assert resp.reranked is False
    assert resp.rerank_diagnostics is None


def test_hybrid_service_reranking_enabled() -> None:
    doc1 = "synthetic:test:chan:msg1"
    doc2 = "synthetic:test:chan:msg2"
    bm25 = MagicMock()
    bm25.retrieve.return_value = [
        RetrievalCandidate(
            document_id=doc1,
            retrieval_source="bm25",
            rank=1,
            raw_score=10.0,
            score_semantics="bm25_ascending_best",
        ),
        RetrievalCandidate(
            document_id=doc2,
            retrieval_source="bm25",
            rank=2,
            raw_score=5.0,
            score_semantics="bm25_ascending_best",
        ),
    ]
    semantic = MagicMock()
    semantic.retrieve_candidates.return_value = []
    repo = MagicMock()
    repo.get_by_document_id.side_effect = lambda did: _make_msg(did.split(":")[-1], f"sample text for {did}")

    mock_reranker = MagicMock()
    # Mock rerank returning reordered list
    def mock_rerank_fn(query, candidates, pool_size):
        reordered = list(reversed(candidates))
        for r, item in enumerate(reordered, start=1):
            item.rank = r
            item.rerank_score = float(10 - r)
            item.rerank_rank = r
        diag = RerankDiagnostics(
            rerank_enabled=True,
            reranked=True,
            model_name="mock-reranker",
            pool_size=len(candidates),
            scored_count=len(candidates),
            latency_ms=10.0,
        )
        return reordered, diag

    mock_reranker.rerank.side_effect = mock_rerank_fn

    service = HybridSearchService(
        bm25_adapter=bm25,
        semantic_service=semantic,
        message_repo=repo,
        reranker=mock_reranker,
    )

    resp = service.search(
        query="test query",
        mode=SearchMode.HYBRID,
        rerank=True,
        rerank_pool_size=20,
    )

    mock_reranker.rerank.assert_called_once()
    assert resp.reranked is True
    assert resp.rerank_diagnostics is not None
    assert resp.results[0].document_id == doc2
    assert resp.results[0].rerank_score == 9.0


def test_hybrid_service_rerank_fallback_on_error() -> None:
    doc1 = "synthetic:test:chan:msg1"
    bm25 = MagicMock()
    bm25.retrieve.return_value = [
        RetrievalCandidate(
            document_id=doc1,
            retrieval_source="bm25",
            rank=1,
            raw_score=10.0,
            score_semantics="bm25_ascending_best",
        )
    ]
    semantic = MagicMock()
    semantic.retrieve_candidates.return_value = []
    repo = MagicMock()
    repo.get_by_document_id.return_value = _make_msg("msg1", "sample text")

    mock_reranker = MagicMock()
    mock_reranker.rerank.side_effect = RuntimeError("Catastrophic reranking failure")

    service = HybridSearchService(
        bm25_adapter=bm25,
        semantic_service=semantic,
        message_repo=repo,
        reranker=mock_reranker,
    )

    # Search should NOT fail; it should gracefully fallback
    resp = service.search(query="test query", rerank=True)
    assert resp.reranked is False
    assert resp.rerank_diagnostics is not None
    assert resp.rerank_diagnostics["fallback_used"] is True
    assert len(resp.results) == 1
    assert resp.results[0].document_id == doc1
