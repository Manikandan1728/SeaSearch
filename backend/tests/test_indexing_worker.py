"""
backend/tests/test_indexing_worker.py — Tests for Indexing Worker & Reconciliation.

Verifies:
1. IndexingJobRunner claims outbox batches, generates embeddings, upserts vectors, and marks completed.
2. IndexingWorkerManager start/stop loop operations.
3. reconcile_tenant_indexing repairs missing FTS5 entries and enqueues missing outbox events.
"""

from __future__ import annotations

from datetime import UTC, datetime
import sqlite3
import pytest

from backend.app.embeddings.fake import DeterministicFakeEmbeddingProvider
from backend.app.indexing.reconciliation import reconcile_tenant_indexing
from backend.app.indexing.worker import IndexingJobRunner, IndexingWorkerManager
from backend.app.tenants.context import TenantContext
from backend.app.tenants.models import (
    ChatType,
    TelegramChat,
    TelegramMessage,
    Tenant,
    User,
)
from backend.app.tenants.repository import SQLiteTenantRepository
from backend.app.tenants.vector_store import InMemoryTenantVectorStore


@pytest.fixture
def repo() -> SQLiteTenantRepository:
    conn = sqlite3.connect(":memory:")
    return SQLiteTenantRepository(conn)


@pytest.fixture
def worker_fixtures(repo: SQLiteTenantRepository):
    user, tenant = repo.get_or_create_user_and_tenant(telegram_user_id=444555)
    ctx = TenantContext(tenant_id=tenant.id, user_id=user.id, telegram_user_id=user.telegram_user_id)

    chat = TelegramChat.create(
        tenant_id=tenant.id,
        telegram_chat_id=-100777,
        title="Worker Test Chat",
        chat_type=ChatType.CHANNEL,
        selected_for_sync=True,
    )
    repo.upsert_chat(ctx, chat)

    vector_store = InMemoryTenantVectorStore()
    embedding_provider = DeterministicFakeEmbeddingProvider(dimension=1024)
    runner = IndexingJobRunner(
        repository=repo,
        vector_store=vector_store,
        embedding_provider=embedding_provider,
        worker_id="test-worker-1",
    )

    return ctx, chat, runner, vector_store, embedding_provider


def test_indexing_job_runner_cycle(worker_fixtures):
    ctx, chat, runner, vector_store, embedding_provider = worker_fixtures
    now = datetime.now(UTC)

    # 1. Insert message into SQLite (this creates a pending outbox event)
    msg = TelegramMessage.create(
        tenant_id=ctx.tenant_id,
        chat_id=chat.id,
        telegram_message_id=1,
        text="Indexing worker cycle verification message",
        normalized_text="indexing worker cycle verification message",
        message_date=now,
        content_hash="h1",
    )
    runner._repo.upsert_messages(ctx, [msg])

    # Pre-check: outbox has 1 pending event, vector store has 0
    status_before = runner._repo.get_indexing_status(ctx)
    assert status_before.pending_outbox == 1
    assert status_before.semantic_indexed == 0

    # 2. Run runner cycle
    processed = runner.run_cycle(batch_size=10)
    assert processed == 1

    # Post-check: outbox is completed, vector store has the vector
    status_after = runner._repo.get_indexing_status(ctx)
    assert status_after.pending_outbox == 0
    assert status_after.semantic_indexed == 1

    # Query vector store to verify vector exists
    query_emb = embedding_provider.embed_query("Indexing worker cycle")
    query_results = vector_store.query_vectors(ctx, query_embedding=query_emb, limit=5)
    assert len(query_results) == 1
    assert query_results[0].message_id == msg.id


def test_indexing_worker_manager_lifecycle(worker_fixtures):
    _, _, runner, _, _ = worker_fixtures
    manager = IndexingWorkerManager(runner=runner, poll_interval_seconds=0.1)

    assert not manager.is_running
    manager.start()
    assert manager.is_running

    manager.wake()
    manager.stop(timeout_seconds=2.0)
    assert not manager.is_running


def test_reconcile_tenant_indexing(worker_fixtures):
    ctx, chat, runner, vector_store, embedding_provider = worker_fixtures
    repo = runner._repo
    now = datetime.now(UTC)

    # Manually insert message without outbox event or FTS5 (simulating legacy data)
    msg_id = "legacy-msg-123"
    repo._conn.execute(
        """
        INSERT INTO telegram_messages (
            id, tenant_id, chat_id, telegram_message_id,
            text, normalized_text, message_date, sender_id,
            original_link, content_hash, created_at, updated_at, message_revision
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 1)
        """,
        (
            msg_id,
            ctx.tenant_id,
            chat.id,
            999,
            "Legacy unindexed message content",
            "legacy unindexed message content",
            now.isoformat(),
            None,
            None,
            "leg_hash",
            now.isoformat(),
            now.isoformat(),
        ),
    )

    # Run reconciliation
    counts = reconcile_tenant_indexing(ctx, repo, vector_store)
    assert counts["reconciled_fts"] >= 1
    assert counts["enqueued_outbox"] >= 1

    # Verify outbox event was enqueued
    cursor = repo._conn.execute(
        "SELECT * FROM indexing_outbox WHERE tenant_id = ? AND message_id = ?",
        (ctx.tenant_id, msg_id),
    )
    events = cursor.fetchall()
    assert len(events) == 1
    assert events[0]["status"] == "pending"

    # Verify FTS5 entry was created
    cursor = repo._conn.execute(
        "SELECT * FROM telegram_messages_fts WHERE tenant_id = ? AND message_id = ?",
        (ctx.tenant_id, msg_id),
    )
    assert len(cursor.fetchall()) == 1
