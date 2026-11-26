"""
Tests for Phase 4.5 Degradation and Partial Index Coverage Contracts.
"""

from __future__ import annotations

import hashlib
from datetime import UTC, datetime
from unittest.mock import MagicMock

import pytest

from backend.app.ingestion.schemas import CanonicalMessage, SourceType
from backend.app.retrieval.hybrid import HybridSearchService, ServiceUnavailableError
from backend.app.retrieval.schemas import RetrievalCandidate, SearchMode


def _doc_id(key: str) -> str:
    return f"synthetic:test_dataset:chan1:{key}"


def _mock_canonical_message(key: str, text: str) -> CanonicalMessage:
    h = hashlib.sha256(key.encode()).hexdigest()
    return CanonicalMessage(
        document_id=_doc_id(key),
        source_type=SourceType.SYNTHETIC,
        source_dataset="test_dataset",
        channel_id="chan1",
        message_id=key,
        original_text=text,
        normalized_text=text,
        content_hash=h,
        published_at=datetime.now(UTC),
    )


class TestDegradedContract:
    @pytest.fixture
    def mock_components(self) -> tuple[MagicMock, MagicMock, MagicMock]:
        bm25_adapter = MagicMock()
        semantic_service = MagicMock()
        message_repo = MagicMock()
        return bm25_adapter, semantic_service, message_repo

    def test_partial_coverage_contract(
        self,
        mock_components: tuple[MagicMock, MagicMock, MagicMock],
    ) -> None:
        """
        When Chroma has fewer vectors than SQLite messages (<99.9%),
        search succeeds without error, but reports index_status='partial',
        degraded=False, and accurate index_coverage_ratio.
        """
        bm25_adapter, semantic_service, message_repo = mock_components
        service = HybridSearchService(
            bm25_adapter=bm25_adapter,
            semantic_service=semantic_service,
            message_repo=message_repo,
        )

        # 10 vectors in Chroma, 1000 in SQLite -> 1.0% coverage
        semantic_service.count_vectors.return_value = 10
        message_repo.count_messages.return_value = 1000

        bm25_adapter.retrieve.return_value = [
            RetrievalCandidate(document_id=_doc_id("doc1"), rank=1, retrieval_source="bm25", raw_score=-1.0, score_semantics="bm25")
        ]
        semantic_service.retrieve_candidates.return_value = [
            RetrievalCandidate(document_id=_doc_id("doc1"), rank=1, retrieval_source="semantic", raw_score=0.9, score_semantics="cosine")
        ]
        message_repo.get_by_document_id.return_value = _mock_canonical_message("doc1", "Sample text")

        resp = service.search(query="sample", mode=SearchMode.HYBRID, top_k=5)

        assert resp.index_status == "partial"
        assert resp.index_coverage_ratio == 0.01
        assert resp.degraded is False
        assert resp.degradation_reason is None
        assert resp.surviving_branch is None

    def test_complete_coverage_contract(
        self,
        mock_components: tuple[MagicMock, MagicMock, MagicMock],
    ) -> None:
        """
        When Chroma vector count matches SQLite total,
        index_status is 'complete' and index_coverage_ratio is 1.0.
        """
        bm25_adapter, semantic_service, message_repo = mock_components
        service = HybridSearchService(
            bm25_adapter=bm25_adapter,
            semantic_service=semantic_service,
            message_repo=message_repo,
        )

        semantic_service.count_vectors.return_value = 1000
        message_repo.count_messages.return_value = 1000

        bm25_adapter.retrieve.return_value = []
        semantic_service.retrieve_candidates.return_value = []

        resp = service.search(query="sample", mode=SearchMode.HYBRID, top_k=5)

        assert resp.index_status == "complete"
        assert resp.index_coverage_ratio == 1.0
        assert resp.degraded is False

    def test_outage_degradation_allowed(
        self,
        mock_components: tuple[MagicMock, MagicMock, MagicMock],
    ) -> None:
        """
        When semantic search throws an exception and allow_degraded=True,
        search degrades gracefully to BM25 with index_status='degraded'.
        """
        bm25_adapter, semantic_service, message_repo = mock_components
        service = HybridSearchService(
            bm25_adapter=bm25_adapter,
            semantic_service=semantic_service,
            message_repo=message_repo,
        )

        semantic_service.retrieve_candidates.side_effect = RuntimeError("Chroma connection refused")
        bm25_adapter.retrieve.return_value = [
            RetrievalCandidate(document_id=_doc_id("doc1"), rank=1, retrieval_source="bm25", raw_score=-1.0, score_semantics="bm25")
        ]
        message_repo.get_by_document_id.return_value = _mock_canonical_message("doc1", "Fallback BM25 result")

        resp = service.search(query="fallback test", mode=SearchMode.HYBRID, allow_degraded=True)

        assert resp.degraded is True
        assert resp.index_status == "degraded"
        assert resp.mode_executed == "bm25"
        assert resp.surviving_branch == "bm25"
        assert "Chroma connection refused" in (resp.degradation_reason or "")
        assert len(resp.results) == 1

    def test_outage_degradation_disallowed_raises_error(
        self,
        mock_components: tuple[MagicMock, MagicMock, MagicMock],
    ) -> None:
        """
        When semantic search throws an exception and allow_degraded=False,
        ServiceUnavailableError must be raised.
        """
        bm25_adapter, semantic_service, message_repo = mock_components
        service = HybridSearchService(
            bm25_adapter=bm25_adapter,
            semantic_service=semantic_service,
            message_repo=message_repo,
        )

        semantic_service.retrieve_candidates.side_effect = RuntimeError("Chroma connection refused")
        bm25_adapter.retrieve.return_value = []

        with pytest.raises(ServiceUnavailableError, match="Semantic branch unavailable"):
            service.search(query="strict test", mode=SearchMode.HYBRID, allow_degraded=False)

    def test_single_branch_failure_always_raises_error(
        self,
        mock_components: tuple[MagicMock, MagicMock, MagicMock],
    ) -> None:
        """
        When single-branch search is requested (e.g. SearchMode.SEMANTIC) and it fails,
        ServiceUnavailableError is raised regardless of allow_degraded.
        """
        bm25_adapter, semantic_service, message_repo = mock_components
        service = HybridSearchService(
            bm25_adapter=bm25_adapter,
            semantic_service=semantic_service,
            message_repo=message_repo,
        )

        semantic_service.retrieve_candidates.side_effect = RuntimeError("Index corrupt")

        with pytest.raises(ServiceUnavailableError, match="Semantic retrieval failed"):
            service.search(query="test", mode=SearchMode.SEMANTIC, allow_degraded=True)
