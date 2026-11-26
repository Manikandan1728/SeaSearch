"""
backend/tests/test_indexing_outbox.py — Tests for Transactional Outbox & Lifecycle.

Verifies:
1. Messages committed under commit_authorized_batch create outbox events with target_revision.
2. Re-committing an updated message increments revision and supersedes old pending outbox events.
3. Outbox batch claiming, lease management, and heartbeat renewal.
4. Mark completed updates outbox and message_index_state atomically.
5. Mark failed handles retries with backoff and terminal failure.
6. Abandoned event lease recovery.
"""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
import sqlite3
import pytest

from backend.app.tenants.context import TenantContext
from backend.app.tenants.models import (
    ChatSyncStatus,
    ChatType,
    SyncJob,
    TelegramChat,
    TelegramMessage,
    Tenant,
    TenantStatus,
    User,
    UserStatus,
)
from backend.app.tenants.repository import SQLiteTenantRepository


@pytest.fixture
def repo() -> SQLiteTenantRepository:
    conn = sqlite3.connect(":memory:")
    return SQLiteTenantRepository(conn)


@pytest.fixture
def tenant_fixture(repo: SQLiteTenantRepository) -> tuple[TenantContext, TelegramChat]:
    user, tenant = repo.get_or_create_user_and_tenant(telegram_user_id=112233)
    ctx = TenantContext(tenant_id=tenant.id, user_id=user.id, telegram_user_id=user.telegram_user_id)

    chat = TelegramChat.create(
        tenant_id=tenant.id,
        telegram_chat_id=-100123456,
        title="Engineering Channel",
        chat_type=ChatType.CHANNEL,
        selected_for_sync=True,
    )
    repo.upsert_chat(ctx, chat)
    return ctx, chat


def test_outbox_event_creation_and_superseding(
    repo: SQLiteTenantRepository,
    tenant_fixture: tuple[TenantContext, TelegramChat],
):
    ctx, chat = tenant_fixture
    now = datetime.now(UTC)

    # 1. Start sync job
    job = repo.create_sync_job_with_chats(ctx, chat_ids=[chat.id])

    # Claim job
    repo.claim_next_eligible_job("worker-1", "token-1", now=now)

    # 2. Commit first batch of messages
    msg1 = TelegramMessage.create(
        tenant_id=ctx.tenant_id,
        chat_id=chat.id,
        telegram_message_id=101,
        text="First initial revision text",
        normalized_text="first initial revision text",
        message_date=now,
        content_hash="hash1",
    )
    ok, reason = repo.commit_authorized_batch(
        context=ctx,
        job_id=job.id,
        worker_claim_token="token-1",
        chat_id=chat.id,
        authorized_consent_version=chat.consent_version,
        messages=[msg1],
        next_message_id=101,
        next_message_date=now,
        is_chat_completed=False,
    )
    assert ok is True

    # Verify outbox event created
    cursor = repo._conn.execute(
        "SELECT * FROM indexing_outbox WHERE tenant_id = ? AND message_id = ?",
        (ctx.tenant_id, msg1.id),
    )
    events = cursor.fetchall()
    assert len(events) == 1
    assert events[0]["status"] == "pending"
    assert events[0]["target_revision"] == 1

    # 3. Commit update to same message (new revision)
    msg1_updated = TelegramMessage.create(
        tenant_id=ctx.tenant_id,
        chat_id=chat.id,
        telegram_message_id=101,
        text="Updated revision text with edits",
        normalized_text="updated revision text with edits",
        message_date=now,
        content_hash="hash2",
    )
    ok, _ = repo.commit_authorized_batch(
        context=ctx,
        job_id=job.id,
        worker_claim_token="token-1",
        chat_id=chat.id,
        authorized_consent_version=chat.consent_version,
        messages=[msg1_updated],
        next_message_id=101,
        next_message_date=now,
        is_chat_completed=True,
    )
    assert ok is True

    # Verify old event superseded and new event target_revision=2 created
    cursor = repo._conn.execute(
        "SELECT * FROM indexing_outbox WHERE tenant_id = ? AND message_id = ? ORDER BY target_revision ASC",
        (ctx.tenant_id, msg1.id),
    )
    all_events = cursor.fetchall()
    assert len(all_events) == 2
    assert all_events[0]["status"] == "superseded"
    assert all_events[0]["target_revision"] == 1
    assert all_events[1]["status"] == "pending"
    assert all_events[1]["target_revision"] == 2


def test_outbox_claiming_and_lifecycle(
    repo: SQLiteTenantRepository,
    tenant_fixture: tuple[TenantContext, TelegramChat],
):
    ctx, chat = tenant_fixture
    now = datetime.now(UTC)

    # Create message directly via upsert_messages
    msg = TelegramMessage.create(
        tenant_id=ctx.tenant_id,
        chat_id=chat.id,
        telegram_message_id=201,
        text="Search indexable message",
        normalized_text="search indexable message",
        message_date=now,
        content_hash="hash201",
    )
    repo.upsert_messages(ctx, [msg])

    # 1. Claim batch
    events = repo.claim_indexing_batch(
        worker_id="worker-indexer-1",
        claim_token="claim-tok-1",
        limit=10,
        lease_duration_seconds=30,
        embedding_profile="fake",
    )
    assert len(events) == 1
    ev = events[0]
    assert ev.status == "running"
    assert ev.worker_id == "worker-indexer-1"
    assert ev.claim_token == "claim-tok-1"
    assert ev.lease_expires_at is not None

    # 2. Renew lease
    renewed = repo.renew_indexing_lease(
        worker_id="worker-indexer-1",
        claim_token="claim-tok-1",
        event_ids=[ev.id],
        lease_duration_seconds=60,
    )
    assert renewed == 1

    # 3. Mark completed
    completed = repo.mark_indexing_completed(
        worker_id="worker-indexer-1",
        claim_token="claim-tok-1",
        completed_event_ids=[ev.id],
    )
    assert completed == 1

    # Verify message_index_state
    cursor = repo._conn.execute(
        "SELECT * FROM message_index_state WHERE tenant_id = ? AND message_id = ?",
        (ctx.tenant_id, msg.id),
    )
    state = cursor.fetchone()
    assert state is not None
    assert state["embedding_status"] == "indexed"
    assert state["keyword_index_status"] == "indexed"

    # Verify indexing status metrics
    metrics = repo.get_indexing_status(ctx)
    assert metrics.total_messages == 1
    assert metrics.keyword_indexed == 1
    assert metrics.semantic_indexed == 1
    assert metrics.pending_outbox == 0
    assert metrics.failed_outbox == 0


def test_outbox_failure_retries_and_recovery(
    repo: SQLiteTenantRepository,
    tenant_fixture: tuple[TenantContext, TelegramChat],
):
    ctx, chat = tenant_fixture
    now = datetime.now(UTC)

    msg = TelegramMessage.create(
        tenant_id=ctx.tenant_id,
        chat_id=chat.id,
        telegram_message_id=301,
        text="Retry test message",
        normalized_text="retry test message",
        message_date=now,
        content_hash="hash301",
    )
    repo.upsert_messages(ctx, [msg])

    events = repo.claim_indexing_batch("worker-1", "token-1", limit=1)
    ev = events[0]

    # Mark failed with attempts < max_attempts
    failed = repo.mark_indexing_failed(
        worker_id="worker-1",
        claim_token="token-1",
        failed_event_ids=[ev.id],
        error_message="Simulated error",
        retry_delay_seconds=5,
        max_attempts=3,
        now=now,
    )
    assert failed == 1

    # Outbox should be pending with next_retry_at in future
    cursor = repo._conn.execute("SELECT * FROM indexing_outbox WHERE id = ?", (ev.id,))
    row = cursor.fetchone()
    assert row["status"] == "pending"
    assert row["attempt_count"] == 1
    assert row["next_retry_at"] is not None

    # Simulate abandoned lease expiration
    # Update to running with expired lease
    expired_time = (now - timedelta(seconds=100)).isoformat()
    repo._conn.execute(
        "UPDATE indexing_outbox SET status = 'running', lease_expires_at = ? WHERE id = ?",
        (expired_time, ev.id),
    )

    recovered = repo.recover_abandoned_indexing_events(now=now, max_attempts=3)
    assert recovered == 1

    cursor = repo._conn.execute("SELECT * FROM indexing_outbox WHERE id = ?", (ev.id,))
    row = cursor.fetchone()
    assert row["status"] == "pending"
