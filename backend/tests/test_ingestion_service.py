"""
backend/tests/test_ingestion_service.py — Tests for IngestionService batching and idempotency.
"""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path

import pytest

from backend.app.ingestion.schemas import SourceType
from backend.app.ingestion.service import IngestionService
from backend.app.storage.database import configure_connection
from backend.app.storage.repository import MessageRepository
from backend.app.storage.schema import apply_migrations


@pytest.fixture
def clean_db():
    conn = sqlite3.connect(":memory:")
    configure_connection(conn)
    apply_migrations(conn)
    yield conn
    conn.close()


class TestIngestionService:
    def test_idempotent_ingestion(self, clean_db, tmp_path: Path) -> None:
        file_path = tmp_path / "test_corpus.jsonl"
        records = [
            {
                "id": f"msg_{i}",
                "channel": "chan_dev",
                "text": f"Engineering tip number {i} for Python developers.",
                "date": "2024-04-01T10:00:00Z",
            }
            for i in range(100)
        ]
        with open(file_path, "w", encoding="utf-8") as f:
            for r in records:
                f.write(json.dumps(r) + "\n")

        service = IngestionService(clean_db, batch_size=25)

        # 1. First ingestion
        stats1 = service.ingest_file(file_path, source_type=SourceType.SYNTHETIC, source_dataset="test_run")
        assert stats1.records_seen == 100
        assert stats1.records_inserted == 100
        assert stats1.records_skipped == 0

        repo = MessageRepository(clean_db)
        assert repo.count_messages() == 100

        # 2. Second ingestion of identical file — must be idempotent
        stats2 = service.ingest_file(file_path, source_type=SourceType.SYNTHETIC, source_dataset="test_run")
        assert stats2.records_seen == 100
        assert stats2.records_inserted == 0
        assert stats2.records_skipped == 100

        # Total count must remain exactly 100
        assert repo.count_messages() == 100

    def test_duplicate_hash_tracking(self, clean_db, tmp_path: Path) -> None:
        file_path = tmp_path / "duplicates.jsonl"
        # Two messages in different channels with identical text
        records = [
            {"id": "1", "channel": "chan_a", "text": "Same announcement text", "date": "2024-04-01T10:00:00Z"},
            {"id": "2", "channel": "chan_b", "text": "Same announcement text", "date": "2024-04-01T10:05:00Z"},
        ]
        with open(file_path, "w", encoding="utf-8") as f:
            for r in records:
                f.write(json.dumps(r) + "\n")

        service = IngestionService(clean_db, batch_size=10)
        stats = service.ingest_file(file_path, source_type=SourceType.SYNTHETIC)

        assert stats.records_seen == 2
        assert stats.records_inserted == 2  # Both inserted because distinct (channel, message_id)
        assert stats.exact_duplicates_seen == 1  # 1 duplicate detected during run

        repo = MessageRepository(clean_db)
        assert repo.count_exact_duplicate_groups() == 1
