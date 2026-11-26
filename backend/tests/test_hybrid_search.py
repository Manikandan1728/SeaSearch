"""
Tests for Hybrid Search Service Orchestrator and Degradation Policy.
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


class TestHybridSearchService:
    @pytest.fixture
    def mock_components(self) -> tuple[MagicMock, MagicMock, MagicMock]:
        bm25_adapter = MagicMock()
        semantic_service = MagicMock()
        message_repo = MagicMock()
        return bm25_adapter, semantic_service, message_repo

    def test_search_mode_bm25_only(
        self,
        mock_components: tuple[MagicMock, MagicMock, MagicMock],
    ) -> None:
        bm25_adapter, semantic_service, message_repo = mock_components
        service = HybridSearchService(
            bm25_adapter=bm25_adapter,
            semantic_service=semantic_service,
            message_repo=message_repo,
        )

        bm25_adapter.retrieve.return_value = [
            RetrievalCandidate(document_id=_doc_id("doc1"), rank=1, retrieval_source="bm25", raw_score=-1.5, score_semantics="bm25")
        ]
        message_repo.get_by_document_id.return_value = _mock_canonical_message("doc1", "Python code sample")

        response = service.search(query="python", mode=SearchMode.BM25, top_k=5)

        assert response.mode == SearchMode.BM25.value
        assert len(response.results) == 1
        assert response.results[0].document_id == _doc_id("doc1")
        assert response.results[0].bm25_rank == 1
        assert response.results[0].semantic_rank is None
        bm25_adapter.retrieve.assert_called_once()
        semantic_service.retrieve_candidates.assert_not_called()

    def test_search_mode_semantic_only(
        self,
        mock_components: tuple[MagicMock, MagicMock, MagicMock],
    ) -> None:
        bm25_adapter, semantic_service, message_repo = mock_components
        service = HybridSearchService(
            bm25_adapter=bm25_adapter,
            semantic_service=semantic_service,
            message_repo=message_repo,
        )

        semantic_service.retrieve_candidates.return_value = [
            RetrievalCandidate(document_id=_doc_id("doc2"), rank=1, retrieval_source="semantic", raw_score=0.88, score_semantics="cosine")
        ]
        message_repo.get_by_document_id.return_value = _mock_canonical_message("doc2", "Machine learning overview")

        response = service.search(query="neural networks", mode=SearchMode.SEMANTIC, top_k=5)

        assert response.mode == SearchMode.SEMANTIC.value
        assert len(response.results) == 1
        assert response.results[0].document_id == _doc_id("doc2")
        assert response.results[0].semantic_rank == 1
        assert response.results[0].bm25_rank is None
        semantic_service.retrieve_candidates.assert_called_once()
        bm25_adapter.retrieve.assert_not_called()

    def test_hybrid_search_fusion(
        self,
        mock_components: tuple[MagicMock, MagicMock, MagicMock],
    ) -> None:
        bm25_adapter, semantic_service, message_repo = mock_components
        service = HybridSearchService(
            bm25_adapter=bm25_adapter,
            semantic_service=semantic_service,
            message_repo=message_repo,
        )

        bm25_adapter.retrieve.return_value = [
            RetrievalCandidate(document_id=_doc_id("doc_both"), rank=1, retrieval_source="bm25", raw_score=-2.0, score_semantics="bm25"),
            RetrievalCandidate(document_id=_doc_id("doc_bm25_only"), rank=2, retrieval_source="bm25", raw_score=-1.0, score_semantics="bm25"),
        ]
        semantic_service.retrieve_candidates.return_value = [
            RetrievalCandidate(document_id=_doc_id("doc_both"), rank=1, retrieval_source="semantic", raw_score=0.9, score_semantics="cosine"),
            RetrievalCandidate(document_id=_doc_id("doc_sem_only"), rank=2, retrieval_source="semantic", raw_score=0.8, score_semantics="cosine"),
        ]

        def get_by_id(doc_id: str) -> CanonicalMessage:
            # extract key from synthetic:test_dataset:chan1:{key}
            key = doc_id.split(":")[-1]
            return _mock_canonical_message(key, f"Text for {key}")

        message_repo.get_by_document_id.side_effect = get_by_id

        response = service.search(query="test", mode=SearchMode.HYBRID, top_k=5)

        assert response.mode == SearchMode.HYBRID.value
        assert len(response.results) == 3
        # doc_both appeared #1 in both branches -> highest RRF score
        assert response.results[0].document_id == _doc_id("doc_both")
        assert response.results[0].bm25_rank == 1
        assert response.results[0].semantic_rank == 1

    def test_degraded_search_fails_when_disallowed(
        self,
        mock_components: tuple[MagicMock, MagicMock, MagicMock],
    ) -> None:
        bm25_adapter, semantic_service, message_repo = mock_components
        service = HybridSearchService(
            bm25_adapter=bm25_adapter,
            semantic_service=semantic_service,
            message_repo=message_repo,
        )

        bm25_adapter.retrieve.return_value = [
            RetrievalCandidate(document_id=_doc_id("doc1"), rank=1, retrieval_source="bm25", raw_score=-1.0, score_semantics="bm25")
        ]
        # Semantic service raises an exception (e.g. ChromaDB crash)
        semantic_service.retrieve_candidates.side_effect = RuntimeError("Chroma connection lost")

        with pytest.raises(ServiceUnavailableError, match="Semantic branch unavailable"):
            service.search(query="test", mode=SearchMode.HYBRID, allow_degraded=False)

    def test_degraded_search_succeeds_when_allowed(
        self,
        mock_components: tuple[MagicMock, MagicMock, MagicMock],
    ) -> None:
        bm25_adapter, semantic_service, message_repo = mock_components
        service = HybridSearchService(
            bm25_adapter=bm25_adapter,
            semantic_service=semantic_service,
            message_repo=message_repo,
        )

        bm25_adapter.retrieve.return_value = [
            RetrievalCandidate(document_id=_doc_id("doc1"), rank=1, retrieval_source="bm25", raw_score=-1.0, score_semantics="bm25")
        ]
        semantic_service.retrieve_candidates.side_effect = RuntimeError("Chroma connection lost")
        message_repo.get_by_document_id.return_value = _mock_canonical_message("doc1", "Recovered from BM25")

        response = service.search(query="test", mode=SearchMode.HYBRID, allow_degraded=True)

        assert response.degraded is True
        assert len(response.results) == 1
        assert response.results[0].document_id == _doc_id("doc1")
