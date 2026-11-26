"""
Tests for Checkpoint Recovery and Keyset Pagination Edge Cases.
"""

from __future__ import annotations

import sqlite3
from datetime import UTC, datetime
from unittest.mock import MagicMock

from backend.app.embeddings.indexer import VectorIndexer
from backend.app.embeddings.reader import MessageReader
from backend.app.storage.checkpoint_repo import CheckpointRepository
from backend.app.storage.schema import apply_migrations


def _create_test_db() -> sqlite3.Connection:
    conn = sqlite3.connect(":memory:")
    conn.row_factory = sqlite3.Row
    apply_migrations(conn)
    return conn


def _insert_msg(conn: sqlite3.Connection, key: str, text: str, content_hash: str) -> None:
    now = datetime.now(UTC).isoformat()
    sql = """
    INSERT INTO messages (
        document_id, source_type, source_dataset, channel_id, message_id,
        original_text, normalized_text, content_hash, published_at, ingested_at
    ) VALUES (?, 'synthetic', 'test_ds', 'chan1', ?, ?, ?, ?, ?, ?);
    """
    doc_id = f"synthetic:test_ds:chan1:{key}"
    with conn:
        conn.execute(sql, (doc_id, key, text, text, content_hash, now, now))


class TestCheckpointRecovery:
    def test_crash_after_upsert_before_checkpoint_commit(self) -> None:
        """
        Scenario 2: Vectors are upserted into ChromaDB, but a crash occurs
        before the SQLite checkpoint is updated.
        On the next run, the indexer resumes from the old rowid, detects
        the existing vectors in ChromaDB, and skips re-embedding them.
        """
        conn = _create_test_db()
        _insert_msg(conn, "msg1", "Text 1", "h" * 64)
        _insert_msg(conn, "msg2", "Text 2", "i" * 64)

        reader = MessageReader(conn)
        checkpoint_repo = CheckpointRepository(conn)

        # Mock vector store that already has msg1 and msg2 indexed (simulating pre-crash upsert)
        vector_store = MagicMock()
        vector_store.collection_name = "test_col"
        vector_store.get_all_id_and_hash_map.return_value = {
            "synthetic:test_ds:chan1:msg1": "h" * 64,
            "synthetic:test_ds:chan1:msg2": "i" * 64,
        }

        # Mock embedding service
        embedding_service = MagicMock()
        embedding_service.fingerprint = "fp_test"

        # Checkpoint is at rowid 0 (simulating missed checkpoint commit)
        indexer = VectorIndexer(
            reader=reader,
            embedding_service=embedding_service,
            vector_store=vector_store,
            checkpoint_repo=checkpoint_repo,
        )

        res = indexer.run_indexing(resume=True, dry_run=False)

        # Both records should be seen and skipped without re-embedding
        assert res.records_seen == 2
        assert res.records_skipped == 2
        assert res.records_inserted == 0
        embedding_service.encode_documents.assert_not_called()

    def test_changed_content_hash_triggers_update(self) -> None:
        """
        Scenario 3: An existing document_id has a modified content_hash in SQLite.
        The indexer detects the hash difference, re-embeds, and updates the vector.
        """
        conn = _create_test_db()
        _insert_msg(conn, "msg1", "Updated Text", "new_hash_" + "x" * 55)

        reader = MessageReader(conn)
        checkpoint_repo = CheckpointRepository(conn)

        vector_store = MagicMock()
        vector_store.collection_name = "test_col"
        vector_store.get_all_id_and_hash_map.return_value = {
            "synthetic:test_ds:chan1:msg1": "old_hash_" + "x" * 55,
        }

        embedding_service = MagicMock()
        embedding_service.fingerprint = "fp_test"
        embedding_service.encode_documents.return_value = [[0.1] * 1024]

        indexer = VectorIndexer(
            reader=reader,
            embedding_service=embedding_service,
            vector_store=vector_store,
            checkpoint_repo=checkpoint_repo,
        )

        res = indexer.run_indexing(resume=False, dry_run=False)

        assert res.records_seen == 1
        assert res.records_updated == 1
        assert res.records_skipped == 0
        embedding_service.encode_documents.assert_called_once()
        vector_store.upsert_vectors.assert_called_once()

    def test_rerun_unchanged_index_zero_redundant_work(self) -> None:
        """
        Scenario 5: When running over already-indexed records, zero embeddings are computed.
        """
        conn = _create_test_db()
        _insert_msg(conn, "msg1", "Text 1", "h" * 64)

        reader = MessageReader(conn)
        checkpoint_repo = CheckpointRepository(conn)

        vector_store = MagicMock()
        vector_store.collection_name = "test_col"
        vector_store.get_all_id_and_hash_map.return_value = {
            "synthetic:test_ds:chan1:msg1": "h" * 64,
        }

        embedding_service = MagicMock()
        embedding_service.fingerprint = "fp_test"

        indexer = VectorIndexer(
            reader=reader,
            embedding_service=embedding_service,
            vector_store=vector_store,
            checkpoint_repo=checkpoint_repo,
        )

        res = indexer.run_indexing(resume=False)

        assert res.records_seen == 1
        assert res.records_skipped == 1
        assert res.records_inserted == 0
        embedding_service.encode_documents.assert_not_called()
