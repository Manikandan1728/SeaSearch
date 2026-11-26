"""
Tests for Reconciliation Edge Cases in Phase 4.5.
"""

from __future__ import annotations

import hashlib
import sqlite3
from datetime import UTC, datetime
from unittest.mock import MagicMock

import pytest

from backend.app.core.config import Settings
from backend.app.embeddings.reconciliation import ReconciliationReport, ReconciliationService
from backend.app.embeddings.vector_store import ChromaVectorStore
from backend.app.ingestion.schemas import CanonicalMessage, SourceType
from backend.app.storage.database import configure_connection
from backend.app.storage.repository import MessageRepository
from backend.app.storage.schema import apply_migrations


def _insert_message(repo: MessageRepository, key: str, text: str, content_hash: str) -> str:
    doc_id = f"synthetic:reconcile_test:chan1:{key}"
    now = datetime.now(UTC)
    msg = CanonicalMessage(
        document_id=doc_id,
        source_type=SourceType.SYNTHETIC,
        source_dataset="reconcile_test",
        channel_id="chan1",
        message_id=key,
        original_text=text,
        normalized_text=text,
        content_hash=content_hash,
        published_at=now,
    )
    repo.insert_message(msg)
    return doc_id


class TestReconciliationEdgeCases:
    @pytest.fixture
    def test_env(self, tmp_path):
        conn = sqlite3.connect(":memory:")
        conn = configure_connection(conn)
        apply_migrations(conn)

        repo = MessageRepository(conn)
        chroma_dir = tmp_path / "chroma"
        settings = Settings(chroma_persist_dir=str(chroma_dir), chroma_collection="reconcile_edgecases")
        store = ChromaVectorStore(settings=settings)

        embedding_service = MagicMock()
        embedding_service.dimension = 1024
        embedding_service.fingerprint = "test_fp_1024"
        embedding_service.encode_documents.side_effect = lambda texts: [[0.05] * 1024 for _ in texts]

        service = ReconciliationService(
            message_repo=repo,
            vector_store=store,
            embedding_service=embedding_service,
        )
        return conn, repo, store, embedding_service, service

    def test_audit_does_not_mutate_vector_store(self, test_env) -> None:
        """
        audit() produces a detailed discrepancy report without mutating ChromaDB.
        """
        conn, repo, store, embedding_service, service = test_env

        h1 = hashlib.sha256(b"text1").hexdigest()
        did1 = _insert_message(repo, "doc1", "text 1", h1)

        orphan_id = "synthetic:orphan:chan1:orphan1"
        store.upsert_vectors(
            [orphan_id],
            [[0.1] * 1024],
            [{"content_hash": "orphan_hash", "fingerprint": "test_fp_1024"}],
        )

        report: ReconciliationReport = service.audit()

        assert report.sqlite_total == 1
        assert report.chroma_total == 1
        assert report.is_synchronized is False
        assert report.missing_in_chroma == [did1]
        assert report.orphan_in_chroma == [orphan_id]

        # Verify nothing mutated
        store_map = store.get_all_id_and_hash_map()
        assert len(store_map) == 1
        assert orphan_id in store_map
        assert did1 not in store_map
        embedding_service.encode_documents.assert_not_called()

    def test_identical_content_hash_across_distinct_documents(self, test_env) -> None:
        """
        Duplicate messages in SQLite share the same content_hash but have distinct document_ids.
        Reconciliation must index each distinct document_id into ChromaDB without colliding.
        """
        conn, repo, store, embedding_service, service = test_env

        shared_hash = hashlib.sha256(b"duplicate text content").hexdigest()
        did1 = _insert_message(repo, "copy1", "duplicate text content", shared_hash)
        did2 = _insert_message(repo, "copy2", "duplicate text content", shared_hash)

        report = service.audit()
        assert report.sqlite_total == 2
        assert len(report.missing_in_chroma) == 2

        summary = service.reconcile(report)
        assert summary.missing_indexed == 2
        assert summary.final_is_synchronized is True

        store_map = store.get_all_id_and_hash_map()
        assert did1 in store_map
        assert did2 in store_map
        assert store_map[did1] == shared_hash
        assert store_map[did2] == shared_hash

    def test_purge_orphans_in_reconcile(self, test_env) -> None:
        """
        reconcile() deletes orphan vectors from ChromaDB.
        """
        conn, repo, store, embedding_service, service = test_env

        orphan_id = "synthetic:orphan:chan1:orphan999"
        store.upsert_vectors(
            [orphan_id],
            [[0.1] * 1024],
            [{"content_hash": "orphan_hash", "fingerprint": "test_fp_1024"}],
        )

        assert len(store.get_all_id_and_hash_map()) == 1

        summary = service.reconcile(delete_orphans=True)

        assert summary.orphans_deleted == 1
        assert len(store.get_all_id_and_hash_map()) == 0
