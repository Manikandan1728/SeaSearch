"""
backend/tests/test_schemas.py — Tests for CanonicalMessage and IngestionStats models.
"""

from __future__ import annotations

from datetime import UTC, datetime

import pytest
from pydantic import ValidationError

from backend.app.ingestion.schemas import (
    CanonicalMessage,
    IngestionStats,
    SourceType,
)


class TestCanonicalMessageSchema:
    def test_valid_canonical_message(self) -> None:
        msg = CanonicalMessage(
            document_id="synthetic:test_ds:chan_1:100",
            source_type=SourceType.SYNTHETIC,
            source_dataset="test_ds",
            channel_id="chan_1",
            message_id="100",
            original_text="Raw text",
            normalized_text="Raw text",
            content_hash="a" * 64,
            published_at="2024-01-01T12:00:00Z",
            channel_title="Test Channel",
            channel_username="@test_chan",
            message_url="https://t.me/test_chan/100",
        )
        assert msg.channel_id == "chan_1"
        assert msg.channel_username == "test_chan"  # @ stripped
        assert msg.published_at.tzinfo == UTC

    def test_document_id_auto_aligned(self) -> None:
        """If document_id does not match the constituent coordinates, it is auto-aligned."""
        msg = CanonicalMessage(
            document_id="mismatched_id",
            source_type=SourceType.SYNTHETIC,
            source_dataset="test_ds",
            channel_id="chan_1",
            message_id="100",
            original_text="Raw text",
            normalized_text="Raw text",
            content_hash="b" * 64,
            published_at=datetime.now(UTC),
        )
        assert msg.document_id == "synthetic:test_ds:chan_1:100"

    def test_missing_required_fields_raises_validation_error(self) -> None:
        with pytest.raises(ValidationError):
            CanonicalMessage(
                document_id="id",
                source_type=SourceType.SYNTHETIC,
                # Missing source_dataset, channel_id, message_id, etc.
            )

    def test_invalid_content_hash_length(self) -> None:
        """SHA-256 hash must be exactly 64 hexadecimal characters."""
        with pytest.raises(ValidationError):
            CanonicalMessage(
                document_id="synthetic:ds:c:1",
                source_type=SourceType.SYNTHETIC,
                source_dataset="ds",
                channel_id="c",
                message_id="1",
                original_text="text",
                normalized_text="text",
                content_hash="too_short",
                published_at=datetime.now(UTC),
            )

    def test_naive_datetime_converted_to_utc(self) -> None:
        naive = datetime(2024, 6, 1, 15, 30)
        msg = CanonicalMessage(
            document_id="synthetic:ds:c:1",
            source_type=SourceType.SYNTHETIC,
            source_dataset="ds",
            channel_id="c",
            message_id="1",
            original_text="text",
            normalized_text="text",
            content_hash="c" * 64,
            published_at=naive,
        )
        assert msg.published_at.tzinfo == UTC


class TestIngestionStats:
    def test_stats_timing_and_throughput(self) -> None:
        stats = IngestionStats(run_id="run_1", source_dataset="dataset_1")
        stats.records_seen = 1000
        stats.records_inserted = 900
        stats.records_skipped = 100
        stats.mark_completed()
        assert stats.status == "completed"
        assert stats.duration_seconds >= 0.0
        assert stats.records_per_second >= 0.0
