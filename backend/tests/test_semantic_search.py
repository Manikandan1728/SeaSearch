"""
Tests for SemanticSearchService.
"""

from __future__ import annotations

import hashlib
import sqlite3
from datetime import UTC, datetime

import numpy as np
import pytest

from backend.app.core.config import Settings
from backend.app.embeddings.vector_store import ChromaVectorStore
from backend.app.ingestion.schemas import CanonicalMessage, SourceType
from backend.app.retrieval.semantic import SemanticSearchService
from backend.app.storage.database import configure_connection
from backend.app.storage.repository import MessageRepository
from backend.app.storage.schema import apply_migrations


class MockEmbeddingService:
    def __init__(self, dimension: int = 1024):
        self.dimension = dimension
        self.fingerprint = "test_fp"

    def encode_documents(self, texts: list[str]) -> list[list[float]]:
        vecs = []
        for t in texts:
            # Deterministic vector based on string content
            rng = np.random.RandomState(abs(hash(t)) % 10000)
            v = rng.randn(self.dimension).astype(np.float32)
            v /= np.linalg.norm(v)
            vecs.append([float(x) for x in v])
        return vecs

    def encode_query(self, query: str) -> list[float]:
        return self.encode_documents([query])[0]


@pytest.fixture
def search_setup(tmp_path):
    conn = sqlite3.connect(":memory:")
    conn = configure_connection(conn)
    apply_migrations(conn)

    chroma_dir = tmp_path / "chroma"
    settings = Settings(chroma_persist_dir=str(chroma_dir), chroma_collection="search_test")
    store = ChromaVectorStore(settings=settings)
    service = MockEmbeddingService()
    repo = MessageRepository(conn)

    # Populate 3 messages
    now = datetime.now(UTC)
    saved_msgs = []
    for i in range(1, 4):
        chan_id = f"chan_{i % 2}"
        doc_id = f"telegram_export:test:{chan_id}:{i}"
        msg = CanonicalMessage(
            document_id=doc_id,
            source_type=SourceType.TELEGRAM_EXPORT,
            source_dataset="test",
            channel_id=chan_id,
            message_id=str(i),
            original_text=f"Original message {i} content",
            normalized_text=f"normalized message {i} content",
            content_hash=hashlib.sha256(f"hash_{i}".encode()).hexdigest(),
            published_at=now,
            ingested_at=now,
            channel_title=f"Channel {i % 2}",
        )
        repo.insert_message(msg)
        saved_msgs.append(msg)

    # Upsert vectors
    texts = [m.normalized_text for m in saved_msgs]
    vecs = service.encode_documents(texts)
    metas = [
        {
            "document_id": m.document_id,
            "channel_id": m.channel_id,
            "content_hash": m.content_hash,
        }
        for m in saved_msgs
    ]
    store.upsert_vectors([m.document_id for m in saved_msgs], vecs, metas)

    searcher = SemanticSearchService(
        embedding_service=service,
        vector_store=store,
        message_repo=repo,
    )

    return searcher, repo, store, service, saved_msgs


def test_search_empty_query_rejected(search_setup):
    searcher, _, _, _, _ = search_setup
    with pytest.raises(ValueError, match="empty or pure whitespace"):
        searcher.search("")
    with pytest.raises(ValueError, match="empty or pure whitespace"):
        searcher.search("    ")


def test_search_returns_hydrated_messages(search_setup):
    searcher, _, _, _, saved_msgs = search_setup
    results = searcher.search("normalized message 1 content", top_k=3)

    assert len(results) == 3
    # Top result should be msg 1 since query is identical
    top_result = results[0]
    assert top_result.message.document_id == saved_msgs[0].document_id
    assert top_result.rank == 1
    assert abs(top_result.similarity - 1.0) < 1e-3
    assert isinstance(top_result.message, CanonicalMessage)
    assert top_result.message.original_text == "Original message 1 content"

    # Verify descending similarity ordering
    for i in range(len(results) - 1):
        assert results[i].similarity >= results[i + 1].similarity
        assert results[i].rank == i + 1


def test_search_with_channel_filter(search_setup):
    searcher, _, _, _, saved_msgs = search_setup
    results = searcher.search("normalized message", top_k=5, channel_id="chan_0")
    assert len(results) == 1
    assert results[0].message.channel_id == "chan_0"
    assert results[0].message.document_id == saved_msgs[1].document_id


def test_search_missing_sqlite_record_handled(search_setup):
    searcher, repo, _, _, saved_msgs = search_setup
    # Delete doc 1 from SQLite
    deleted_id = saved_msgs[0].document_id
    repo.delete_by_document_id(deleted_id)

    # Search should safely omit deleted message without crashing
    results = searcher.search("normalized message 1 content", top_k=3)
    doc_ids = [r.message.document_id for r in results]
    assert deleted_id not in doc_ids
    assert len(results) == 2
    assert results[0].rank == 1
    assert results[1].rank == 2
