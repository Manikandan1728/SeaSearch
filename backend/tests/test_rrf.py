"""
Tests for Reciprocal Rank Fusion (RRF) Implementation.
"""

from __future__ import annotations

import pytest

from backend.app.retrieval.fusion import reciprocal_rank_fusion
from backend.app.retrieval.schemas import RetrievalCandidate


class TestReciprocalRankFusion:
    def test_exact_mathematical_calculation(self) -> None:
        """Verify the exact formula RRF = sum(1 / (k + rank))."""
        bm25_cands = [
            RetrievalCandidate(document_id="doc_a", rank=1, retrieval_source="bm25", raw_score=-5.0, score_semantics="bm25"),
            RetrievalCandidate(document_id="doc_b", rank=2, retrieval_source="bm25", raw_score=-4.0, score_semantics="bm25"),
        ]
        semantic_cands = [
            RetrievalCandidate(document_id="doc_c", rank=1, retrieval_source="semantic", raw_score=0.9, score_semantics="cosine"),
            RetrievalCandidate(document_id="doc_a", rank=2, retrieval_source="semantic", raw_score=0.85, score_semantics="cosine"),
        ]

        # With k=60:
        # doc_a: 1/(60+1) + 1/(60+2) = 1/61 + 1/62 = 0.03252247487440402
        # doc_b: 1/(60+2) = 1/62 = 0.016129032258064516
        # doc_c: 1/(60+1) = 1/61 = 0.01639344262295082
        fused = reciprocal_rank_fusion([bm25_cands, semantic_cands], k=60)

        assert len(fused) == 3
        # doc_a should be #1
        assert fused[0].document_id == "doc_a"
        expected_a = (1.0 / 61.0) + (1.0 / 62.0)
        assert pytest.approx(fused[0].fusion_score, abs=1e-7) == expected_a
        assert fused[0].bm25_rank == 1
        assert fused[0].semantic_rank == 2

        # doc_c should be #2 (1/61 > 1/62)
        assert fused[1].document_id == "doc_c"
        expected_c = 1.0 / 61.0
        assert pytest.approx(fused[1].fusion_score, abs=1e-7) == expected_c
        assert fused[1].bm25_rank is None
        assert fused[1].semantic_rank == 1

        # doc_b should be #3
        assert fused[2].document_id == "doc_b"
        expected_b = 1.0 / 62.0
        assert pytest.approx(fused[2].fusion_score, abs=1e-7) == expected_b
        assert fused[2].bm25_rank == 2
        assert fused[2].semantic_rank is None

    def test_weighted_rrf(self) -> None:
        """Verify weighted RRF handles different branch weights."""
        bm25_cands = [
            RetrievalCandidate(document_id="doc_1", rank=1, retrieval_source="bm25", raw_score=1.0, score_semantics=""),
        ]
        semantic_cands = [
            RetrievalCandidate(document_id="doc_2", rank=1, retrieval_source="semantic", raw_score=1.0, score_semantics=""),
        ]

        # Weights: bm25=2.0, semantic=1.0, k=10
        # doc_1: 2.0 / (10+1) = 2/11 = 0.181818
        # doc_2: 1.0 / (10+1) = 1/11 = 0.090909
        fused = reciprocal_rank_fusion([bm25_cands, semantic_cands], k=10, weights=[2.0, 1.0])

        assert len(fused) == 2
        assert fused[0].document_id == "doc_1"
        assert pytest.approx(fused[0].fusion_score, abs=1e-5) == 2.0 / 11.0
        assert fused[1].document_id == "doc_2"
        assert pytest.approx(fused[1].fusion_score, abs=1e-5) == 1.0 / 11.0

    def test_duplicate_candidate_in_same_branch_deduplicated(self) -> None:
        """Verify duplicate occurrences of a document within the same list keep the best rank."""
        cands = [
            RetrievalCandidate(document_id="doc_x", rank=3, retrieval_source="bm25", raw_score=1.0, score_semantics=""),
            RetrievalCandidate(document_id="doc_x", rank=1, retrieval_source="bm25", raw_score=1.0, score_semantics=""),
        ]
        fused = reciprocal_rank_fusion([cands], k=60)
        assert len(fused) == 1
        assert fused[0].document_id == "doc_x"
        assert fused[0].bm25_rank == 1
        assert pytest.approx(fused[0].fusion_score, abs=1e-7) == 1.0 / 61.0

    def test_deterministic_tie_breaking(self) -> None:
        """Verify tie breaking: identical score broken by best rank, then document_id."""
        list_1 = [
            RetrievalCandidate(document_id="doc_beta", rank=1, retrieval_source="bm25", raw_score=1.0, score_semantics=""),
            RetrievalCandidate(document_id="doc_alpha", rank=1, retrieval_source="semantic", raw_score=1.0, score_semantics=""),
        ]
        # Both have rank 1 in their single appearance -> both have score 1/61
        fused = reciprocal_rank_fusion([list_1], k=60)
        assert len(fused) == 2
        # alphabetical tie-break: doc_alpha before doc_beta
        assert fused[0].document_id == "doc_alpha"
        assert fused[1].document_id == "doc_beta"

    def test_empty_lists_return_empty(self) -> None:
        assert reciprocal_rank_fusion([], k=60) == []
        assert reciprocal_rank_fusion([[], []], k=60) == []

    def test_invalid_k_raises(self) -> None:
        with pytest.raises(ValueError, match="k must be positive"):
            reciprocal_rank_fusion([], k=0)
