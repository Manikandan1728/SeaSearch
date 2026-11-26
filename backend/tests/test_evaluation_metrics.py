"""
Tests for Information Retrieval Evaluation Metrics.
"""

from __future__ import annotations

import math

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


class TestPrecisionAtK:
    def test_precision_calculation(self) -> None:
        retrieved = ["d1", "d2", "d3", "d4", "d5"]
        qrels = {"d1": 1, "d3": 2, "d5": 1}  # 3 relevant in top 5
        assert precision_at_k(retrieved, qrels, k=5) == 3 / 5
        assert precision_at_k(retrieved, qrels, k=2) == 1 / 2
        assert precision_at_k(retrieved, qrels, k=1) == 1 / 1

    def test_precision_edge_cases(self) -> None:
        assert precision_at_k([], {"d1": 1}, k=5) == 0.0
        assert precision_at_k(["d1"], {}, k=5) == 0.0
        assert precision_at_k(["d1"], {"d1": 1}, k=0) == 0.0


class TestRecallAtK:
    def test_recall_calculation(self) -> None:
        retrieved = ["d1", "d2", "d3", "d4", "d5"]
        # Total relevant in qrels = 4 (d1, d3, d5, d6)
        qrels = {"d1": 1, "d3": 1, "d5": 1, "d6": 1}
        # In top 5, retrieved d1, d3, d5 -> 3 out of 4
        assert recall_at_k(retrieved, qrels, k=5) == 3 / 4
        # In top 2, retrieved d1 -> 1 out of 4
        assert recall_at_k(retrieved, qrels, k=2) == 1 / 4

    def test_recall_zero_total_relevant(self) -> None:
        assert recall_at_k(["d1", "d2"], {}, k=5) == 0.0
        assert recall_at_k([], {}, k=5) == 0.0


class TestHitRateAtK:
    def test_hit_rate(self) -> None:
        retrieved = ["d1", "d2", "d3"]
        qrels = {"d3": 1}
        assert hit_rate_at_k(retrieved, qrels, k=2) == 0.0
        assert hit_rate_at_k(retrieved, qrels, k=3) == 1.0


class TestReciprocalRankAtK:
    def test_mrr_first_rank(self) -> None:
        assert reciprocal_rank_at_k(["d1", "d2"], {"d1": 1}, k=5) == 1.0

    def test_mrr_second_rank(self) -> None:
        assert reciprocal_rank_at_k(["d0", "d1", "d2"], {"d1": 1}, k=5) == 0.5

    def test_mrr_not_found(self) -> None:
        assert reciprocal_rank_at_k(["d0", "d1"], {"d2": 1}, k=2) == 0.0


class TestAveragePrecisionAtK:
    def test_map_calculation(self) -> None:
        # retrieved: d1 (rel), d2 (not), d3 (rel)
        # Total relevant: 2
        # P@1 = 1/1 = 1.0
        # P@2 = 1/2
        # P@3 = 2/3
        # AP@3 = (1.0 + 2/3) / 2 = 5/6
        retrieved = ["d1", "d2", "d3"]
        qrels = {"d1": 1, "d3": 1}
        expected = (1.0 + (2.0 / 3.0)) / 2.0
        assert pytest.approx(average_precision_at_k(retrieved, qrels, k=3), abs=1e-5) == expected


class TestNDCGAtK:
    def test_ndcg_hand_calculated(self) -> None:
        retrieved = ["d1", "d2", "d3"]
        qrels = {"d1": 3, "d2": 0, "d3": 2}

        # DCG@3:
        # rank 1 (d1): (2^3 - 1) / log2(2) = 7.0
        # rank 2 (d2): (2^0 - 1) / log2(3) = 0.0
        # rank 3 (d3): (2^2 - 1) / log2(4) = 3.0 / 2.0 = 1.5
        # DCG@3 = 8.5
        dcg = 7.0 + 1.5

        # IDCG@3 (ideal order: 3, 2):
        # rank 1: (2^3 - 1) / log2(2) = 7.0
        # rank 2: (2^2 - 1) / log2(3) = 3.0 / math.log2(3)
        idcg = 7.0 + (3.0 / math.log2(3))

        expected_ndcg = dcg / idcg
        score = ndcg_at_k(retrieved, qrels, k=3)
        assert pytest.approx(score, abs=1e-5) == expected_ndcg

    def test_ndcg_perfect_ranking(self) -> None:
        retrieved = ["d1", "d2"]
        qrels = {"d1": 3, "d2": 2}
        assert pytest.approx(ndcg_at_k(retrieved, qrels, k=2), abs=1e-5) == 1.0

    def test_ndcg_empty_qrels(self) -> None:
        assert ndcg_at_k(["d1", "d2"], {}, k=5) == 0.0


class TestComputeAllMetrics:
    def test_compute_all_metrics(self) -> None:
        retrieved = ["d1", "d2", "d3"]
        qrels = {"d1": 1, "d2": 2}
        metrics = compute_all_metrics_at_k(retrieved, qrels, k_cutoffs=(5, 10))
        assert "P@5" in metrics
        assert "R@5" in metrics
        assert "MRR@5" in metrics
        assert "nDCG@5" in metrics
        assert "P@10" in metrics
