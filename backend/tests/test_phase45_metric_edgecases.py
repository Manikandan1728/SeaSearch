"""
Tests for Evaluation Metric Edge Cases in Phase 4.5.
"""

from __future__ import annotations

import pytest

from backend.app.evaluation.metrics import (
    average_precision_at_k,
    compute_all_metrics_at_k,
    hit_rate_at_k,
    ndcg_at_k,
    precision_at_k,
    recall_at_k,
    reciprocal_rank_at_k,
)


class TestMetricEdgeCases:
    def test_unjudged_query_zero_qrels(self) -> None:
        """
        Queries with zero qrels (e.g. unjudged queries q21-q30) must return 0.0
        across all metrics without raising ZeroDivisionError or NaN.
        """
        retrieved = ["doc1", "doc2", "doc3"]
        empty_qrels: dict[str, int] = {}

        assert precision_at_k(retrieved, empty_qrels, k=10) == 0.0
        assert recall_at_k(retrieved, empty_qrels, k=10) == 0.0
        assert hit_rate_at_k(retrieved, empty_qrels, k=10) == 0.0
        assert reciprocal_rank_at_k(retrieved, empty_qrels, k=10) == 0.0
        assert average_precision_at_k(retrieved, empty_qrels, k=10) == 0.0
        assert ndcg_at_k(retrieved, empty_qrels, k=10) == 0.0

        all_metrics = compute_all_metrics_at_k(retrieved, empty_qrels, k_cutoffs=[5, 10])
        for metric, val in all_metrics.items():
            assert val == 0.0, f"Expected 0.0 for {metric}, got {val}"

    def test_unjudged_documents_in_retrieval(self) -> None:
        """
        Retrieved documents not present in qrels must be treated as non-relevant (relevance=0)
        and must not cause KeyErrors.
        """
        retrieved = ["unjudged_doc_a", "known_rel_doc", "unjudged_doc_b"]
        qrels = {"known_rel_doc": 1}

        # K=1: only unjudged_doc_a -> precision 0.0
        assert precision_at_k(retrieved, qrels, k=1) == 0.0
        # K=2: 1 relevant out of 2 -> precision 0.5
        assert precision_at_k(retrieved, qrels, k=2) == 0.5
        # Recall@2: 1/1 = 1.0
        assert recall_at_k(retrieved, qrels, k=2) == 1.0
        # HitRate@2 = 1.0
        assert hit_rate_at_k(retrieved, qrels, k=2) == 1.0
        # MRR: first relevant is at rank 2 -> 1/2 = 0.5
        assert reciprocal_rank_at_k(retrieved, qrels, k=2) == 0.5

    def test_fewer_results_than_k(self) -> None:
        """
        When fewer results are returned than the cutoff K (e.g. 2 docs returned for K=10),
        Precision divides by K (2/10 = 0.2 if both relevant), while Recall divides by total relevant.
        """
        retrieved = ["doc1", "doc2"]
        qrels = {"doc1": 1, "doc2": 1, "doc3": 1}  # 3 total relevant

        # Precision@10 divides by K=10: 2 / 10 = 0.2
        assert precision_at_k(retrieved, qrels, k=10) == 0.2
        # Recall@10 divides by total relevant (3): 2 / 3 = 0.6667
        assert pytest.approx(recall_at_k(retrieved, qrels, k=10), rel=1e-3) == 2 / 3
        # HitRate@10 is 1.0
        assert hit_rate_at_k(retrieved, qrels, k=10) == 1.0
        # MRR@10 is 1.0 (doc1 at rank 1)
        assert reciprocal_rank_at_k(retrieved, qrels, k=10) == 1.0

    def test_duplicate_documents_in_retrieved_list(self) -> None:
        """
        If duplicate document IDs exist in the retrieved list (e.g. uncollapsed candidates),
        they are processed in order without crashing.
        """
        retrieved = ["doc1", "doc1", "doc2"]
        qrels = {"doc1": 1, "doc2": 1}

        # Precision counts relevant hits in top-K
        # Here both positions 0 and 1 match doc1, so sum is 2
        p2 = precision_at_k(retrieved, qrels, k=2)
        assert p2 == 1.0
        # Reciprocal rank is 1/1 = 1.0
        assert reciprocal_rank_at_k(retrieved, qrels, k=3) == 1.0

    def test_k_zero_or_negative(self) -> None:
        """
        Passing k <= 0 returns 0.0 safely.
        """
        retrieved = ["doc1"]
        qrels = {"doc1": 1}

        assert precision_at_k(retrieved, qrels, k=0) == 0.0
        assert recall_at_k(retrieved, qrels, k=-1) == 0.0
        assert hit_rate_at_k(retrieved, qrels, k=0) == 0.0
        assert reciprocal_rank_at_k(retrieved, qrels, k=0) == 0.0
        assert average_precision_at_k(retrieved, qrels, k=0) == 0.0
        assert ndcg_at_k(retrieved, qrels, k=0) == 0.0
