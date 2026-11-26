"""
Tests for Conservative Quality Adjustment and Technical Whitelisting.
"""

from __future__ import annotations

from backend.app.retrieval.quality import apply_quality_adjustments, compute_quality_adjustment
from backend.app.retrieval.schemas import ScoredDocument


class TestQualityAdjustment:
    def test_short_non_technical_message_penalized(self) -> None:
        """A 1-word generic message should receive a bounded penalty when enabled."""
        adj = compute_quality_adjustment("ok", enabled=True)
        assert adj < 0.0
        assert adj >= -0.010

    def test_disabled_by_default(self) -> None:
        """When enabled=False, adjustment is strictly 0.0."""
        adj = compute_quality_adjustment("ok", enabled=False)
        assert adj == 0.0

    def test_technical_keyword_whitelisted(self) -> None:
        """A concise message containing whitelisted technical tokens should NOT be penalized for length."""
        adj = compute_quality_adjustment("Python 3.11 release notes", enabled=True)
        assert adj == 0.0

    def test_c_plus_plus_whitelisted(self) -> None:
        """C++ token preserved and whitelisted."""
        adj = compute_quality_adjustment("C++20 modules explained", enabled=True)
        assert adj == 0.0

    def test_bge_m3_whitelisted(self) -> None:
        """bge-m3 embedding token whitelisted."""
        adj = compute_quality_adjustment("BGE-M3 dense embeddings", enabled=True)
        assert adj == 0.0

    def test_adjustment_bounded_range(self) -> None:
        """Ensure penalty never exceeds [-0.010, 0.0]."""
        for text in ["", "x", "a b c", "hello world", "just chatting", "!!!"]:
            adj = compute_quality_adjustment(text, enabled=True)
            assert -0.010 <= adj <= 0.0

    def test_apply_adjustments_disabled_by_default(self) -> None:
        """When enabled=False, scores are not modified."""
        doc = ScoredDocument(
            document_id="doc1",
            fusion_score=0.03,
            adjusted_score=0.03,
        )
        adjusted = apply_quality_adjustments([doc], text_map={"doc1": "hi"}, enabled=False)
        assert adjusted[0].adjusted_score == 0.03

    def test_apply_adjustments_enabled(self) -> None:
        """When enabled=True, score is adjusted and reranked."""
        doc1 = ScoredDocument(
            document_id="doc1",
            fusion_score=0.01639,
            adjusted_score=0.01639,
        )
        doc2 = ScoredDocument(
            document_id="doc2",
            fusion_score=0.01638,
            adjusted_score=0.01638,
        )
        text_map = {
            "doc1": "hi",  # penalized
            "doc2": "Python asyncio event loop architecture",  # whitelisted
        }
        # doc1 has slightly higher score, but will be penalized by ~0.005
        # doc2 has no penalty -> doc2 will overtake doc1
        adjusted = apply_quality_adjustments([doc1, doc2], text_map=text_map, enabled=True)
        assert adjusted[0].document_id == "doc2"
        assert adjusted[1].document_id == "doc1"
