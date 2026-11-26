"""
Tests for VectorIndexer: incremental sync, change detection, checkpointing, and dry-run.
"""

from __future__ import annotations

import hashlib
import sqlite3
from datetime import UTC, datetime

import numpy as np
import pytest

from backend.app.core.config import Settings
from backend.app.embeddings.indexer import VectorIndexer
from backend.app.embeddings.reader import MessageReader
from backend.app.embeddings.vector_store import ChromaVectorStore
from backend.app.ingestion.schemas import CanonicalMessage, SourceType
from backend.app.storage.checkpoint_repo import CheckpointRepository
from backend.app.storage.database import configure_connection
from backend.app.storage.repository import MessageRepository
from backend.app.storage.schema import apply_migrations


class MockEmbeddingService:
    def __init__(self, dimension: int = 1024, fingerprint: str = "mock_fp_123456"):
        self._dim = dimension
        self._fp = fingerprint
        self.call_count = 0

    @property
    def dimension(self) -> int:
        return self._dim

    @property
    def fingerprint(self) -> str:
        return self._fp

    def encode_documents(self, texts: list[str]) -> list[list[float]]:
        self.call_count += len(texts)
        res = []
        for t in texts:
            rng = np.random.RandomState(abs(hash(t)) % 100000)
            v = rng.randn(self._dim).astype(np.float32)
            v /= np.linalg.norm(v)
            res.append([float(x) for x in v])
        return res

    def encode_query(self, query: str) -> list[float]:
        return self.encode_documents([query])[0]


@pytest.fixture
def sqlite_conn(tmp_path):
    db_file = tmp_path / "test.db"
    conn = sqlite3.connect(str(db_file))
    conn = configure_connection(conn)
    apply_migrations(conn)
    return conn


@pytest.fixture
def sample_messages():
    now = datetime.now(UTC)
    msgs = []
    for i in range(1, 6):
        msgs.append(
            CanonicalMessage(
                document_id=f"msg_{i}",
                source_type=SourceType.TELEGRAM_EXPORT,
                source_dataset="test_dataset",
                channel_id="channel_101",
                message_id=str(i),
                original_text=f"Original text for message {i}",
                normalized_text=f"normalized text message {i}",
                content_hash=hashlib.sha256(f"msg_{i}".encode()).hexdigest(),
                published_at=now,
                ingested_at=now,
                channel_title="Test Channel",
            )
        )
    return msgs


def test_indexer_initial_run(sqlite_conn, tmp_path, sample_messages):
    repo = MessageRepository(sqlite_conn)
    for m in sample_messages:
        repo.insert_message(m)

    chroma_dir = tmp_path / "chroma"
    settings = Settings(chroma_persist_dir=str(chroma_dir), chroma_collection="idx_test_1")
    store = ChromaVectorStore(settings=settings)
    service = MockEmbeddingService()
    reader = MessageReader(sqlite_conn)
    checkpoint_repo = CheckpointRepository(sqlite_conn)

    indexer = VectorIndexer(
        reader=reader,
        embedding_service=service,
        vector_store=store,
        checkpoint_repo=checkpoint_repo,
        settings=settings,
    )

    result = indexer.run_indexing()
    assert result.records_seen == 5
    assert result.records_inserted == 5
    assert result.records_updated == 0
    assert result.records_skipped == 0
    assert store.count_vectors() == 5

    # Verify checkpoint
    cp = checkpoint_repo.get_checkpoint("idx_test_1")
    assert cp is not None
    assert cp.last_rowid == 5
    assert cp.last_document_id == sample_messages[-1].document_id


def test_indexer_idempotency_second_run(sqlite_conn, tmp_path, sample_messages):
    repo = MessageRepository(sqlite_conn)
    for m in sample_messages:
        repo.insert_message(m)

    chroma_dir = tmp_path / "chroma"
    settings = Settings(chroma_persist_dir=str(chroma_dir), chroma_collection="idx_test_2")
    store = ChromaVectorStore(settings=settings)
    service = MockEmbeddingService()
    reader = MessageReader(sqlite_conn)
    checkpoint_repo = CheckpointRepository(sqlite_conn)

    indexer = VectorIndexer(
        reader=reader,
        embedding_service=service,
        vector_store=store,
        checkpoint_repo=checkpoint_repo,
        settings=settings,
    )

    # First run
    _ = indexer.run_indexing()

    # Second run without resume (full scan)
    service.call_count = 0
    res2 = indexer.run_indexing(resume=False)
    assert res2.records_seen == 5
    assert res2.records_inserted == 0
    assert res2.records_updated == 0
    assert res2.records_skipped == 5
    assert service.call_count == 0  # No embedding calls needed!


def test_indexer_content_hash_update(sqlite_conn, tmp_path, sample_messages):
    repo = MessageRepository(sqlite_conn)
    for m in sample_messages:
        repo.insert_message(m)

    chroma_dir = tmp_path / "chroma"
    settings = Settings(chroma_persist_dir=str(chroma_dir), chroma_collection="idx_test_3")
    store = ChromaVectorStore(settings=settings)
    service = MockEmbeddingService()
    reader = MessageReader(sqlite_conn)
    checkpoint_repo = CheckpointRepository(sqlite_conn)

    indexer = VectorIndexer(
        reader=reader,
        embedding_service=service,
        vector_store=store,
        checkpoint_repo=checkpoint_repo,
        settings=settings,
    )

    _ = indexer.run_indexing()

    # Modify message 3 in SQLite
    new_hash = hashlib.sha256(b"updated text").hexdigest()
    sqlite_conn.execute(
        "UPDATE messages SET normalized_text = 'updated text', content_hash = ? WHERE document_id = ?;",
        (new_hash, sample_messages[2].document_id),
    )
    sqlite_conn.commit()

    # Run indexing again
    res = indexer.run_indexing(resume=False)
    assert res.records_seen == 5
    assert res.records_inserted == 0
    assert res.records_updated == 1
    assert res.records_skipped == 4
    assert store.count_vectors() == 5


def test_indexer_dry_run(sqlite_conn, tmp_path, sample_messages):
    repo = MessageRepository(sqlite_conn)
    for m in sample_messages:
        repo.insert_message(m)

    chroma_dir = tmp_path / "chroma"
    settings = Settings(chroma_persist_dir=str(chroma_dir), chroma_collection="idx_test_4")
    store = ChromaVectorStore(settings=settings)
    service = MockEmbeddingService()
    reader = MessageReader(sqlite_conn)
    checkpoint_repo = CheckpointRepository(sqlite_conn)

    indexer = VectorIndexer(
        reader=reader,
        embedding_service=service,
        vector_store=store,
        checkpoint_repo=checkpoint_repo,
        settings=settings,
    )

    dry_res = indexer.run_indexing(dry_run=True)
    assert dry_res.dry_run is True
    assert dry_res.records_seen == 5
    assert dry_res.records_inserted == 5
    assert store.count_vectors() == 0  # untouched!
    assert checkpoint_repo.get_checkpoint("idx_test_4") is None  # untouched!
