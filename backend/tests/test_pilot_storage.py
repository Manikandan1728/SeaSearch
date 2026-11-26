"""
backend/tests/test_pilot_storage.py — Hardened Offline Unit Tests for PilotStorageManager.

Covers:
  - Task 1 Checkpoint Hardening:
    - Dual-track checkpoint semantics (backfill vs. forward sync).
    - Atomic transaction progression (checkpoint advances only after DB commit).
    - Rollback safety (failed inserts do not advance checkpoints).
    - Tracking seen vs. inserted messages (filtered messages do not distort inserted counts).
    - Resumability without skipping messages in backfill windows.
    - Idempotent deduplication across repeated runs.
  - Task 2 Path Isolation Hardening:
    - Case-insensitive Windows paths.
    - Relative paths and path traversal (..).
    - Production directory containment collisions.
    - Production filename protection.
    - Mandatory pilot directory enforcement.
"""

from __future__ import annotations

import os
import sqlite3
from datetime import UTC, datetime
from pathlib import Path
from uuid import uuid4

import pytest

from backend.app.core.config import Settings
from backend.app.ingestion.normalization import compute_content_hash
from backend.app.ingestion.pilot_storage import (
    ChannelCheckpoint,
    PilotStorageManager,
    validate_pilot_db_path,
)
from backend.app.ingestion.schemas import CanonicalMessage, IngestionStats, SourceType


def make_test_message(
    channel_id: str = "1001",
    message_id: str = "1",
    text: str = "Hello Telegram Pilot",
    source_dataset: str = "telegram_pilot_v1",
) -> CanonicalMessage:
    return CanonicalMessage(
        document_id=f"doc_{source_dataset}_{channel_id}_{message_id}",
        source_type=SourceType.TELEGRAM_EXPORT,
        source_dataset=source_dataset,
        channel_id=channel_id,
        message_id=message_id,
        original_text=text,
        normalized_text=text,
        content_hash=compute_content_hash(text),
        published_at=datetime.now(UTC),
        ingested_at=datetime.now(UTC),
        channel_title="Pilot News",
        channel_username="pilot_news",
        message_url=f"https://t.me/pilot_news/{message_id}",
        language="en",
        forward_source=None,
        metadata={"pilot": True},
    )


class TestPilotPathValidationHardening:
    """Rigorous tests ensuring pilot storage can never access or collide with production."""

    def test_reject_exact_production_path(self) -> None:
        settings = Settings(sqlite_db_path=r"C:\Dev\seasearch-data\sqlite\seasearch.db")
        with pytest.raises(ValueError, match="matches the production database path"):
            validate_pilot_db_path(r"C:\Dev\seasearch-data\sqlite\seasearch.db", settings=settings)

    def test_reject_windows_case_insensitive_production_path(self) -> None:
        settings = Settings(sqlite_db_path=r"C:\Dev\seasearch-data\sqlite\seasearch.db")
        # Lowercase / uppercase variations on Windows
        with pytest.raises(ValueError, match="matches the production database path"):
            validate_pilot_db_path(r"c:\dev\seasearch-data\sqlite\seasearch.db", settings=settings)
        with pytest.raises(ValueError, match="matches the production database path"):
            validate_pilot_db_path(r"C:\DEV\SEASEARCH-DATA\SQLITE\SEASEARCH.DB", settings=settings)

    def test_reject_path_traversal_to_production_path(self) -> None:
        settings = Settings(sqlite_db_path=r"C:\Dev\seasearch-data\sqlite\seasearch.db")
        traversal_path = r"C:\Dev\seasearch-data\pilot\..\sqlite\seasearch.db"
        with pytest.raises(ValueError, match="matches the production database path"):
            validate_pilot_db_path(traversal_path, settings=settings)

    def test_reject_production_directory_containment(self) -> None:
        settings = Settings(sqlite_db_path=r"C:\Dev\seasearch-data\sqlite\seasearch.db")
        inside_prod_dir = r"C:\Dev\seasearch-data\sqlite\pilot_test.db"
        with pytest.raises(ValueError, match="cannot reside inside the production database directory"):
            validate_pilot_db_path(inside_prod_dir, settings=settings)

    def test_reject_production_relative_path(self, tmp_path: Path) -> None:
        prod_file = tmp_path / "data" / "sqlite" / "seasearch.db"
        prod_file.parent.mkdir(parents=True, exist_ok=True)
        settings = Settings(sqlite_db_path=str(prod_file))

        with pytest.raises(ValueError, match="matches the production database path"):
            validate_pilot_db_path(str(prod_file), settings=settings)

    def test_reject_bare_seasearch_db_filename(self) -> None:
        settings = Settings(sqlite_db_path=r"C:\Dev\seasearch-data\sqlite\seasearch.db")
        with pytest.raises(ValueError, match="cannot use production filename 'seasearch.db'"):
            validate_pilot_db_path(r"C:\Dev\seasearch-data\pilot\sqlite\seasearch.db", settings=settings)

    def test_reject_arbitrary_non_pilot_directory(self) -> None:
        settings = Settings(sqlite_db_path=r"C:\Dev\seasearch-data\sqlite\seasearch.db")
        with pytest.raises(ValueError, match="must reside under the explicit pilot storage directory"):
            validate_pilot_db_path(r"C:\MyData\database.db", settings=settings)

    def test_accept_canonical_pilot_path(self) -> None:
        settings = Settings(sqlite_db_path=r"C:\Dev\seasearch-data\sqlite\seasearch.db")
        valid_pilot = r"C:\Dev\seasearch-data\pilot\sqlite\seasearch_pilot.db"
        resolved = validate_pilot_db_path(valid_pilot, settings=settings)
        assert "pilot" in str(resolved).lower()
        assert str(resolved).endswith("seasearch_pilot.db")

    def test_accept_isolated_test_pilot_path(self, tmp_path: Path) -> None:
        pilot_file = tmp_path / "pilot" / "sqlite" / "seasearch_pilot.db"
        settings = Settings(sqlite_db_path=r"C:\Dev\seasearch-data\sqlite\seasearch.db")

        validated = validate_pilot_db_path(str(pilot_file), settings=settings)
        assert validated == Path(os.path.realpath(str(pilot_file)))


class TestPilotCheckpointHardening:
    """Tests verifying atomic checkpoint progression, dual-track semantics, and restart safety."""

    def test_schema_includes_channel_checkpoints_table(self) -> None:
        with PilotStorageManager(":memory:") as storage:
            tables = [
                r[0]
                for r in storage.conn.execute(
                    "SELECT name FROM sqlite_master WHERE type='table';"
                ).fetchall()
            ]
            assert "messages" in tables
            assert "messages_fts" in tables
            assert "ingestion_runs" in tables
            assert "channel_checkpoints" in tables

    def test_atomic_checkpoint_advancement_on_success(self) -> None:
        with PilotStorageManager(":memory:") as storage:
            msgs = [
                make_test_message(channel_id="1001", message_id="50", text="Post 50"),
                make_test_message(channel_id="1001", message_id="49", text="Post 49"),
            ]

            inserted, skipped = storage.insert_pilot_batch(
                msgs,
                channel_id="1001",
                source_dataset="telegram_pilot_v1",
                newest_seen=50,
                oldest_seen=49,
                seen_count=2,
                crawl_mode="backfill",
            )
            assert inserted == 2
            assert skipped == 0

            ckpt = storage.get_channel_checkpoint("1001", "telegram_pilot_v1")
            assert ckpt is not None
            assert isinstance(ckpt, ChannelCheckpoint)
            assert ckpt.newest_message_id == 50
            assert ckpt.oldest_message_id == 49
            assert ckpt.messages_inserted == 2
            assert ckpt.messages_seen == 2

    def test_checkpoint_rolls_back_if_message_insert_fails(self) -> None:
        with PilotStorageManager(":memory:") as storage:
            # Drop the messages table to simulate a database failure during transaction
            storage.conn.execute("DROP TABLE messages;")

            msgs = [make_test_message(channel_id="1001", message_id="50")]
            with pytest.raises(sqlite3.OperationalError):
                storage.insert_pilot_batch(
                    msgs,
                    channel_id="1001",
                    source_dataset="telegram_pilot_v1",
                    newest_seen=50,
                    oldest_seen=50,
                    seen_count=1,
                )

            # Checkpoint table must NOT have recorded any progression
            ckpt = storage.get_channel_checkpoint("1001", "telegram_pilot_v1")
            assert ckpt is None

    def test_filtered_messages_advance_seen_without_advancing_inserted(self) -> None:
        with PilotStorageManager(":memory:") as storage:
            # Suppose messages 100 and 99 are text posts, but message 98 is a photo with NO caption
            msgs = [
                make_test_message(channel_id="1001", message_id="100"),
                make_test_message(channel_id="1001", message_id="99"),
                # Message 98 was filtered by adapter, so only 2 messages in list
            ]

            inserted, skipped = storage.insert_pilot_batch(
                msgs,
                channel_id="1001",
                source_dataset="telegram_pilot_v1",
                newest_seen=100,
                oldest_seen=98,  # Tracks that message 98 was seen in the stream
                seen_count=3,    # 3 total seen
                crawl_mode="backfill",
            )
            assert inserted == 2
            assert skipped == 0

            ckpt = storage.get_channel_checkpoint("1001", "telegram_pilot_v1")
            assert ckpt is not None
            assert ckpt.newest_message_id == 100
            assert ckpt.oldest_message_id == 98
            assert ckpt.messages_inserted == 2  # Exactly 2 inserted
            assert ckpt.messages_seen == 3      # Exactly 3 seen

    def test_dual_track_historical_backfill_resumption(self) -> None:
        with PilotStorageManager(":memory:") as storage:
            # Batch 1: Ingests 100 down to 80 (21 messages)
            msgs_batch1 = [
                make_test_message(channel_id="1001", message_id=str(mid))
                for mid in range(100, 79, -1)
            ]
            storage.insert_pilot_batch(
                msgs_batch1,
                channel_id="1001",
                source_dataset="telegram_pilot_v1",
                newest_seen=100,
                oldest_seen=80,
                seen_count=21,
                crawl_mode="backfill",
            )

            ckpt1 = storage.get_channel_checkpoint("1001", "telegram_pilot_v1")
            assert ckpt1 is not None
            assert ckpt1.newest_message_id == 100
            assert ckpt1.oldest_message_id == 80

            # Batch 2 (Resumed Backfill): Continues from oldest_seen (79 down to 60)
            # Notice: The crawler uses max_id = ckpt1.oldest_message_id (80)
            msgs_batch2 = [
                make_test_message(channel_id="1001", message_id=str(mid))
                for mid in range(79, 59, -1)
            ]
            storage.insert_pilot_batch(
                msgs_batch2,
                channel_id="1001",
                source_dataset="telegram_pilot_v1",
                newest_seen=79,
                oldest_seen=60,
                seen_count=20,
                crawl_mode="backfill",
            )

            ckpt2 = storage.get_channel_checkpoint("1001", "telegram_pilot_v1")
            assert ckpt2 is not None
            # Highest remains 100, lowest expanded to 60
            assert ckpt2.newest_message_id == 100
            assert ckpt2.oldest_message_id == 60
            assert ckpt2.messages_inserted == 41
            assert ckpt2.messages_seen == 41

            # Verify no gaps: Total stored messages in database must be exactly 41
            assert storage.count_messages() == 41

    def test_repeated_runs_are_strictly_idempotent(self) -> None:
        with PilotStorageManager(":memory:") as storage:
            msgs = [
                make_test_message(channel_id="1001", message_id="10", text="Post 10"),
                make_test_message(channel_id="1001", message_id="9", text="Post 9"),
            ]

            # First run
            ins1, skip1 = storage.insert_pilot_batch(
                msgs,
                channel_id="1001",
                source_dataset="telegram_pilot_v1",
                newest_seen=10,
                oldest_seen=9,
                seen_count=2,
            )
            assert ins1 == 2
            assert skip1 == 0

            # Re-running identical messages
            ins2, skip2 = storage.insert_pilot_batch(
                msgs,
                channel_id="1001",
                source_dataset="telegram_pilot_v1",
                newest_seen=10,
                oldest_seen=9,
                seen_count=2,
            )
            assert ins2 == 0
            assert skip2 == 2
            # Total in SQLite is still 2
            assert storage.count_messages() == 2

    def test_fts5_synchronization_and_search(self) -> None:
        with PilotStorageManager(":memory:") as storage:
            msg = make_test_message(
                message_id="42",
                text="Artificial Intelligence and Hybrid Search Systems for Telegram channels.",
            )
            storage.insert_pilot_batch(
                [msg],
                channel_id="1001",
                source_dataset="telegram_pilot_v1",
                newest_seen=42,
                oldest_seen=42,
                seen_count=1,
            )

            results = storage.search_fts("hybrid search")
            assert len(results) == 1
            result_msg, score = results[0]
            assert result_msg.message_id == "42"
            assert score < 0.0

    def test_record_ingestion_run_telemetry(self) -> None:
        with PilotStorageManager(":memory:") as storage:
            run_id = f"test_run_{uuid4().hex[:8]}"
            stats = IngestionStats(
                run_id=run_id,
                source_dataset="telegram_pilot_v1",
                source_file="telegram:@news",
                started_at=datetime.now(UTC),
                completed_at=datetime.now(UTC),
                duration_seconds=1.25,
                status="COMPLETED",
                records_seen=50,
                records_inserted=48,
                records_updated=0,
                records_skipped=2,
                records_rejected=0,
                exact_duplicates_seen=2,
                errors=[],
            )
            storage.record_run(stats)

            row = storage.conn.execute(
                "SELECT records_inserted, records_skipped, status FROM ingestion_runs WHERE run_id = ?;",
                (run_id,),
            ).fetchone()
            assert row is not None
            assert row["records_inserted"] == 48
            assert row["records_skipped"] == 2
            assert row["status"] == "COMPLETED"
