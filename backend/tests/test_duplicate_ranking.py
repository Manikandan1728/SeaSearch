"""
Tests for Exact Duplicate Collapsing in Retrieval Results.
"""

from __future__ import annotations

from datetime import UTC, datetime

from backend.app.retrieval.deduplication import collapse_duplicate_results
from backend.app.retrieval.schemas import HybridSearchResult


def _dummy_result(doc_id: str, rank: int, score: float) -> HybridSearchResult:
    return HybridSearchResult(
        document_id=doc_id,
        rank=rank,
        fusion_score=score,
        final_score=score,
        original_text="text",
        published_at=datetime.now(UTC),
        source_type="test",
        source_dataset="test",
    )


class TestDuplicateCollapsing:
    def test_collapse_exact_duplicate_hashes(self) -> None:
        hash_a = "a" * 64
        hash_b = "b" * 64

        results = [
            _dummy_result("doc1", 1, 0.03),
            _dummy_result("doc2", 2, 0.02),
            _dummy_result("doc3", 3, 0.01),
            _dummy_result("doc4", 4, 0.005),
        ]

        hash_map = {"doc1": hash_a, "doc2": hash_a, "doc3": hash_b, "doc4": hash_a}
        collapsed = collapse_duplicate_results(results, content_hash_map=hash_map, enabled=True)

        assert len(collapsed) == 2
        # First representative: doc1
        assert collapsed[0].document_id == "doc1"
        assert collapsed[0].rank == 1
        assert collapsed[0].duplicate_group_size == 3  # doc1, doc2, doc4

        # Second representative: doc3
        assert collapsed[1].document_id == "doc3"
        assert collapsed[1].rank == 2
        assert collapsed[1].duplicate_group_size == 1

    def test_collapse_disabled_returns_all(self) -> None:
        hash_a = "a" * 64
        results = [
            _dummy_result("doc1", 1, 0.03),
            _dummy_result("doc2", 2, 0.02),
        ]
        hash_map = {"doc1": hash_a, "doc2": hash_a}
        collapsed = collapse_duplicate_results(results, content_hash_map=hash_map, enabled=False)

        assert len(collapsed) == 2
        assert collapsed[0].rank == 1
        assert collapsed[1].rank == 2

    def test_empty_results_returns_empty(self) -> None:
        assert collapse_duplicate_results([], content_hash_map={}) == []
