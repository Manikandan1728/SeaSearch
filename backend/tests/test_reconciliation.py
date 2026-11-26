"""
Tests for ReconciliationService.
"""

from __future__ import annotations

import hashlib
import sqlite3
from datetime import UTC, datetime

import numpy as np
import pytest

from backend.app.core.config import Settings
from backend.app.embeddings.reconciliation import ReconciliationService
from backend.app.embeddings.vector_store import ChromaVectorStore
from backend.app.ingestion.schemas import CanonicalMessage, SourceType
from backend.app.storage.database import configure_connection
from backend.app.storage.repository import MessageRepository
from backend.app.storage.schema import apply_migrations


class MockEmbeddingService:
    def __init__(self, dimension: int = 1024, fingerprint: str = "test_fp"):
        self.dimension = dimension
        self.fingerprint = fingerprint

    def encode_documents(self, texts: list[str]) -> list[list[float]]:
        vecs = []
        for t in texts:
            rng = np.random.RandomState(abs(hash(t)) % 1000)
            v = rng.randn(self.dimension).astype(np.float32)
            v /= np.linalg.norm(v)
            vecs.append([float(x) for x in v])
        return vecs

    def encode_query(self, query: str) -> list[float]:
        return self.encode_documents([query])[0]


@pytest.fixture
def reconciliation_setup(tmp_path):
    conn = sqlite3.connect(":memory:")
    conn = configure_connection(conn)
    apply_migrations(conn)

    chroma_dir = tmp_path / "chroma"
    settings = Settings(chroma_persist_dir=str(chroma_dir), chroma_collection="reconcile_test")
    store = ChromaVectorStore(settings=settings)
    service = MockEmbeddingService()
    repo = MessageRepository(conn)

    return conn, repo, store, service


def test_reconciliation_audit_and_fix(reconciliation_setup):
    conn, repo, store, service = reconciliation_setup
    now = datetime.now(UTC)

    # Insert 3 messages in SQLite
    saved_messages = []
    for i in range(1, 4):
        doc_id = f"telegram_export:test:c1:{i}"
        msg = CanonicalMessage(
            document_id=doc_id,
            source_type=SourceType.TELEGRAM_EXPORT,
            source_dataset="test",
            channel_id="c1",
            message_id=str(i),
            original_text=f"text {i}",
            normalized_text=f"text {i}",
            content_hash=hashlib.sha256(f"hash_{i}".encode()).hexdigest(),
            published_at=now,
            ingested_at=now,
        )
        repo.insert_message(msg)
        saved_messages.append(msg)

    id_1 = saved_messages[0].document_id
    id_2 = saved_messages[1].document_id
    id_3 = saved_messages[2].document_id
    id_orphan = "telegram_export:test:c1:999"

    # In ChromaDB:
    # doc_1: fully matching
    # doc_2: stale (hash mismatch)
    # doc_orphan: orphan in Chroma (not in SQLite)
    # doc_3: missing from Chroma
    v1 = service.encode_documents(["text 1"])[0]
    v2 = service.encode_documents(["text 2"])[0]
    v_orphan = service.encode_documents(["orphan"])[0]

    h1 = hashlib.sha256(b"hash_1").hexdigest()
    h_stale = hashlib.sha256(b"stale_hash").hexdigest()
    h_orphan = hashlib.sha256(b"orphan_hash").hexdigest()

    store.upsert_vectors(
        [id_1, id_2, id_orphan],
        [v1, v2, v_orphan],
        [
            {"content_hash": h1, "fingerprint": "test_fp"},
            {"content_hash": h_stale, "fingerprint": "test_fp"},
            {"content_hash": h_orphan, "fingerprint": "test_fp"},
        ],
    )

    reconciler = ReconciliationService(
        message_repo=repo,
        vector_store=store,
        embedding_service=service,
    )

    report = reconciler.audit()
    assert report.is_synchronized is False
    assert report.missing_in_chroma == [id_3]
    assert report.stale_in_chroma == [id_2]
    assert report.orphan_in_chroma == [id_orphan]
    assert report.matched_count == 1

    # Apply reconciliation
    summary = reconciler.reconcile(report=report)
    assert summary.orphans_deleted == 1
    assert summary.missing_indexed == 1
    assert summary.stale_reindexed == 1
    assert summary.final_is_synchronized is True

    # Audit again to confirm 100% sync
    final_audit = reconciler.audit()
    assert final_audit.is_synchronized is True
    assert final_audit.matched_count == 3
    assert store.count_vectors() == 3
