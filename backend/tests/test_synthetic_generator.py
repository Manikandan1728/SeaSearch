"""
backend/tests/test_synthetic_generator.py — Tests for deterministic synthetic dataset generation.
"""

from __future__ import annotations

from scripts.generate_sample_dataset import generate_synthetic_corpus


class TestSyntheticGenerator:
    def test_deterministic_generation(self) -> None:
        """Generating twice with the same seed must produce identical records."""
        corpus1 = generate_synthetic_corpus(total_records=50)
        corpus2 = generate_synthetic_corpus(total_records=50)
        assert len(corpus1) == 50
        assert len(corpus2) == 50
        assert corpus1 == corpus2

    def test_record_structure(self) -> None:
        records = generate_synthetic_corpus(total_records=20)
        for r in records:
            assert r["source_type"] == "synthetic"
            assert "channel_id" in r
            assert "message_id" in r
            assert "text" in r
            assert "published_at" in r
            assert r["message_url"] is None  # Never fake Telegram links

    def test_known_duplicate_groups_present(self) -> None:
        records = generate_synthetic_corpus(total_records=100)
        texts = [r["text"] for r in records]
        # At least one duplicate text should appear multiple times
        unique_texts = set(texts)
        assert len(unique_texts) < len(texts)
