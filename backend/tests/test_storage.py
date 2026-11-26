"""
backend/tests/test_storage.py — Tests for SQLite database, migrations, FTS5 sync, and repository.
"""

from __future__ import annotations

import sqlite3
from datetime import UTC, datetime

import pytest

from backend.app.ingestion.schemas import CanonicalMessage, IngestionStats, SourceType
from backend.app.storage.database import configure_connection
from backend.app.storage.repository import MessageRepository
from backend.app.storage.schema import apply_migrations, verify_database_integrity


@pytest.fixture
def memory_db():
    """Create an in-memory database with migrations applied."""
    conn = sqlite3.connect(":memory:")
    configure_connection(conn)
    apply_migrations(conn)
    yield conn
    conn.close()


def _make_msg(
    msg_id: str = "1",
    text: str = "Sample message text",
    channel_id: str = "chan_1",
    dataset: str = "test_ds",
) -> CanonicalMessage:
    return CanonicalMessage(
        document_id=f"synthetic:{dataset}:{channel_id}:{msg_id}",
        source_type=SourceType.SYNTHETIC,
        source_dataset=dataset,
        channel_id=channel_id,
        message_id=msg_id,
        original_text=text,
        normalized_text=text,
        content_hash="d" * 64,
        published_at=datetime.now(UTC),
    )


class TestDatabaseSchemaAndMigrations:
    def test_migrations_applied_once(self, memory_db) -> None:
        """Applying migrations a second time should return 0 new migrations."""
        second_apply = apply_migrations(memory_db)
        assert second_apply == 0

    def test_database_integrity_clean_db(self, memory_db) -> None:
        status = verify_database_integrity(memory_db)
        assert status["all_healthy"] is True
        assert status["message_count"] == 0
        assert status["fts_indexed_count"] == 0


class TestMessageRepository:
    def test_insert_and_get_message(self, memory_db) -> None:
        repo = MessageRepository(memory_db)
        msg = _make_msg(msg_id="101", text="Learn FastAPI with Python")
        inserted = repo.insert_message(msg)
        assert inserted is True

        fetched = repo.get_by_document_id(msg.document_id)
        assert fetched is not None
        assert fetched.message_id == "101"
        assert fetched.normalized_text == "Learn FastAPI with Python"

    def test_insert_duplicate_coordinates_is_ignored(self, memory_db) -> None:
        """Inserting identical (source_type, dataset, channel, message_id) is skipped."""
        repo = MessageRepository(memory_db)
        msg1 = _make_msg(msg_id="102", text="Original text")
        msg2 = _make_msg(msg_id="102", text="Conflicting text")

        assert repo.insert_message(msg1) is True
        assert repo.insert_message(msg2) is False  # Ignored by ON CONFLICT
        assert repo.count_messages() == 1

    def test_fts5_synchronization_on_insert(self, memory_db) -> None:
        repo = MessageRepository(memory_db)
        msg = _make_msg(msg_id="103", text="FastAPI backend engineer vacancy in Pune")
        repo.insert_message(msg)

        results = repo.search_fts("FastAPI backend")
        assert len(results) == 1
        found_msg, bm25_score = results[0]
        assert found_msg.message_id == "103"
        assert bm25_score < 0  # SQLite FTS5 convention: negative score

    def test_fts5_synchronization_on_delete(self, memory_db) -> None:
        repo = MessageRepository(memory_db)
        msg = _make_msg(msg_id="104", text="Temporary announcement to delete")
        repo.insert_message(msg)

        assert len(repo.search_fts("announcement")) == 1
        deleted = repo.delete_by_document_id(msg.document_id)
        assert deleted is True

        # FTS5 index should no longer return it
        assert len(repo.search_fts("announcement")) == 0
        status = verify_database_integrity(memory_db)
        assert status["counts_synchronized"] is True

    def test_exact_duplicates_query(self, memory_db) -> None:
        repo = MessageRepository(memory_db)
        # Two messages in different channels with the exact same content
        msg1 = _make_msg(msg_id="1", text="Cross posted alert", channel_id="chan_A")
        msg2 = _make_msg(msg_id="1", text="Cross posted alert", channel_id="chan_B")

        repo.insert_message(msg1)
        repo.insert_message(msg2)

        dups = repo.get_exact_duplicates("d" * 64)
        assert len(dups) == 2
        assert repo.count_exact_duplicate_groups() == 1

    def test_ingestion_run_telemetry(self, memory_db) -> None:
        repo = MessageRepository(memory_db)
        stats = IngestionStats(run_id="run_test_1", source_dataset="test_ds")
        stats.records_seen = 50
        stats.records_inserted = 45
        stats.records_skipped = 5
        stats.mark_completed("completed")

        repo.record_ingestion_run(stats)
        row = memory_db.execute(
            "SELECT status, records_inserted FROM ingestion_runs WHERE run_id = 'run_test_1'"
        ).fetchone()
        assert row is not None
        assert row[0] == "completed"
        assert row[1] == 45
