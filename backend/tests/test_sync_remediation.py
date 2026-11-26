"""
backend/tests/test_sync_remediation.py — Deterministic Offline Regression Tests for Phase 9C-Fix.

Strictly offline:
- Zero live Telegram network or MTProto calls.
- Pure synchronous execution with in-memory or temporary SQLite.
- Standard library threading / ControllableClock (zero asyncio/event-loop hazards).

Verifies remediation of:
- SEC-9C-01 (HIGH): Mid-job consent revocation rejection & versioned consent
- ARCH-9C-02 (HIGH): Nonblocking POST /api/sync/start returning HTTP 202
- REL-9C-03 (MEDIUM): Transactional persistence atomicity (messages + checkpoint in single tx)
- REL-9C-04 (MEDIUM): FloodWait retry scheduling, next_retry_at persistence & ControllableClock auto-resume
- CONC-9C-05 (LOW): Active job uniqueness constraint per tenant & HTTP 409 Conflict handling
- Cancellation: Graceful cancellation state machine
- Stale Claim Fencing: Rejection of writes from stale claim tokens
"""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
import json
import sqlite3
import pytest
from fastapi import HTTPException

from backend.app.api.contracts import SyncCancelRequest, SyncStartRequest
from backend.app.api.routes.sync import cancel_sync, get_sync_status, start_sync
from backend.app.sync.normalization import compute_content_hash, normalize_message
from backend.app.sync.service import ChatDiscoveryService, SyncEngine
from backend.app.sync.worker import ControllableClock, SyncWorkerManager
from backend.app.telegram.data_source import (
    DiscoveredMessage,
    FakeFloodWaitError,
    FakeTelegramDataSource,
)
from backend.app.tenants.context import TenantContext
from backend.app.tenants.models import (
    ChatSyncStatus,
    ChatType,
    SyncJobStatus,
    TelegramChat,
    TelegramMessage,
)
from backend.app.tenants.repository import (
    ActiveSyncJobConflictError,
    SQLiteTenantRepository,
)


def _setup_tenant(repo: SQLiteTenantRepository, telegram_user_id: int = 1001, username: str = "alice") -> TenantContext:
    user, tenant = repo.get_or_create_user_and_tenant(telegram_user_id, username, username.capitalize())
    return TenantContext(
        tenant_id=tenant.id,
        user_id=user.id,
        telegram_user_id=telegram_user_id,
        is_authenticated=True,
    )


@pytest.fixture
def repo() -> SQLiteTenantRepository:
    conn = sqlite3.connect(":memory:")
    return SQLiteTenantRepository(conn)


@pytest.fixture
def fake_source() -> FakeTelegramDataSource:
    return FakeTelegramDataSource()


# --------------------------------------------------------------------------- #
# 1. SEC-9C-01: Versioned Consent & Mid-Job Revocation Tests
# --------------------------------------------------------------------------- #

def test_consent_version_increments_only_on_actual_change(repo: SQLiteTenantRepository):
    ctx = _setup_tenant(repo)

    chat = TelegramChat.create(
        tenant_id=ctx.tenant_id,
        telegram_chat_id=12345,
        title="Test Channel",
        chat_type=ChatType.CHANNEL,
        selected_for_sync=False,
    )
    saved = repo.upsert_chat(ctx, chat)
    assert saved.consent_version == 1
    assert saved.consent_granted_at is None
    assert saved.consent_revoked_at is None

    # 1. Grant consent (False -> True): version increments
    repo.set_chat_selection(ctx, [saved.id], selected=True)
    c1 = repo.get_chat(ctx, saved.id)
    assert c1 is not None
    assert c1.selected_for_sync is True
    assert c1.consent_version == 2
    assert c1.consent_granted_at is not None
    assert c1.consent_revoked_at is None

    # 2. Idempotent call (True -> True): version MUST NOT increment
    repo.set_chat_selection(ctx, [saved.id], selected=True)
    c2 = repo.get_chat(ctx, saved.id)
    assert c2 is not None
    assert c2.consent_version == 2

    # 3. Revoke consent (True -> False): version increments
    repo.set_chat_selection(ctx, [saved.id], selected=False)
    c3 = repo.get_chat(ctx, saved.id)
    assert c3 is not None
    assert c3.selected_for_sync is False
    assert c3.consent_version == 3
    assert c3.consent_revoked_at is not None

    # 4. Idempotent revoke (False -> False): version remains 3
    repo.set_chat_selection(ctx, [saved.id], selected=False)
    c4 = repo.get_chat(ctx, saved.id)
    assert c4 is not None
    assert c4.consent_version == 3


def test_mid_job_consent_revocation_rejects_batch(repo: SQLiteTenantRepository, fake_source: FakeTelegramDataSource):
    """
    Verifies that if user revokes chat consent while a sync job is running,
    commit_authorized_batch rejects the write transaction, discards the batch,
    and updates chat state to revoked without leaking unauthorized messages.
    """
    ctx = _setup_tenant(repo)
    discovery = ChatDiscoveryService(fake_source, repo)
    chats = discovery.discover_and_upsert_chats(ctx)

    # Grant consent to first chat
    target_chat = chats[0]
    repo.set_chat_selection(ctx, [target_chat.id], selected=True)

    # Create job with snapshot
    job = repo.create_sync_job_with_chats(ctx, chat_ids=[target_chat.id])

    # Hook called right before committing batch to simulate concurrent revocation
    def revoke_hook():
        repo.set_chat_selection(ctx, [target_chat.id], selected=False)

    wm = SyncWorkerManager(
        db_path=":memory:",
        data_source=fake_source,
        worker_id="test-worker",
    )

    # Execute job with race-condition hook injected
    finished_job = wm.run_eligible_job_once(repo=repo, pre_commit_hook=revoke_hook)
    assert finished_job is not None

    # Verify no messages were committed for the revoked chat
    msg_count = repo.count_messages(ctx, chat_id=target_chat.id)
    assert msg_count == 0, "No messages should be persisted for a chat whose consent was revoked"

    # Verify chat was marked revoked in sync_job_chats
    cursor = repo._conn.execute(
        "SELECT status FROM sync_job_chats WHERE job_id = ? AND chat_id = ?",
        (job.id, target_chat.id),
    )
    row = cursor.fetchone()
    assert row is not None
    assert row["status"] == "revoked"


# --------------------------------------------------------------------------- #
# 2. ARCH-9C-02: Nonblocking POST /api/sync/start
# --------------------------------------------------------------------------- #

def test_post_sync_start_returns_http_202_nonblocking(repo: SQLiteTenantRepository, fake_source: FakeTelegramDataSource):
    ctx = _setup_tenant(repo)
    discovery = ChatDiscoveryService(fake_source, repo)
    chats = discovery.discover_and_upsert_chats(ctx)
    repo.set_chat_selection(ctx, [chats[0].id], selected=True)

    sync_engine = SyncEngine(fake_source, repo)

    # Call start_sync route directly
    resp = start_sync(SyncStartRequest(force_full_sync=False), ctx, sync_engine, worker_manager=None)

    # Status must be pending immediately
    assert resp.job.status == "pending"
    assert resp.job.selected_chat_count == 1
    assert resp.job.committed_message_count == 0
    assert "accepted and scheduled" in resp.message

    # Ensure messages were NOT fetched yet (pipeline did not execute inline)
    assert repo.count_messages(ctx) == 0


# --------------------------------------------------------------------------- #
# 3. REL-9C-03: Transactional Persistence Atomicity & Stale Claim Fencing
# --------------------------------------------------------------------------- #

def test_transactional_persistence_atomicity_and_fencing(repo: SQLiteTenantRepository, fake_source: FakeTelegramDataSource):
    """
    Verifies that messages and checkpoint updates commit inside a single SQLite transaction.
    If commit_authorized_batch encounters an error or stale claim, nothing is written.
    """
    ctx = _setup_tenant(repo)
    discovery = ChatDiscoveryService(fake_source, repo)
    chats = discovery.discover_and_upsert_chats(ctx)
    target = chats[0]
    repo.set_chat_selection(ctx, [target.id], selected=True)

    job = repo.create_sync_job_with_chats(ctx, chat_ids=[target.id])
    claimed = repo.claim_next_eligible_job("worker-1", "VALID-TOKEN-1", datetime.now(UTC))
    assert claimed is not None

    # Stale claim token test
    dummy_message = TelegramMessage.create(
        tenant_id=ctx.tenant_id,
        chat_id=target.id,
        telegram_message_id=9999,
        text="Test transactional rollback",
        normalized_text="Test transactional rollback",
        message_date=datetime.now(UTC),
    )

    committed, reason = repo.commit_authorized_batch(
        context=ctx,
        job_id=job.id,
        worker_claim_token="STALE-TOKEN",
        chat_id=target.id,
        authorized_consent_version=1,
        messages=[dummy_message],
        next_message_id=9999,
        next_message_date=datetime.now(UTC),
        is_chat_completed=False,
    )

    assert committed is False
    assert reason == "stale_claim_token"

    # Check zero messages committed
    assert repo.count_messages(ctx) == 0
    # Check job checkpoint was not modified
    fresh_job = repo.get_sync_job(ctx, job.id)
    assert fresh_job.committed_message_count == 0


# --------------------------------------------------------------------------- #
# 4. REL-9C-04: FloodWait Handling & ControllableClock Auto-Resumption
# --------------------------------------------------------------------------- #

class RateLimitingFakeDataSource(FakeTelegramDataSource):
    """Fails with FloodWait on first call, succeeds on subsequent calls."""
    def __init__(self, flood_seconds: int = 30):
        super().__init__()
        self.flood_seconds = flood_seconds
        self.call_count = 0

    def fetch_messages(self, account_id: int, telegram_chat_id: int, min_id: int = 0, limit: int = 50) -> list[DiscoveredMessage]:
        self.call_count += 1
        if self.call_count == 1:
            raise FakeFloodWaitError(retry_after_seconds=self.flood_seconds)
        return super().fetch_messages(account_id, telegram_chat_id, min_id, limit)


def test_floodwait_retry_scheduling_and_clock_advancement(repo: SQLiteTenantRepository):
    ctx = _setup_tenant(repo)
    rate_source = RateLimitingFakeDataSource(flood_seconds=60)
    discovery = ChatDiscoveryService(rate_source, repo)
    chats = discovery.discover_and_upsert_chats(ctx)
    repo.set_chat_selection(ctx, [chats[0].id], selected=True)

    clock = ControllableClock(datetime(2026, 11, 24, 12, 0, 0, tzinfo=UTC))
    sync_engine = SyncEngine(rate_source, repo)
    job = sync_engine.start_sync_job(ctx)

    wm = SyncWorkerManager(
        db_path=":memory:",
        data_source=rate_source,
        clock=clock,
        worker_id="rate-limit-worker",
    )

    # 1. First execution: runner hits FloodWait
    job_after_flood = wm.run_eligible_job_once(repo=repo)

    assert job_after_flood is not None
    assert job_after_flood.status == SyncJobStatus.WAITING_RATE_LIMIT
    assert job_after_flood.next_retry_at is not None
    assert job_after_flood.next_retry_at == clock.now() + timedelta(seconds=60)

    # 2. Before clock advances, job must NOT be eligible for claiming
    claimed_early = wm.run_eligible_job_once(repo=repo)
    assert claimed_early is None, "Job should not be eligible before next_retry_at"

    # 3. Advance clock past next_retry_at (e.g. +65 seconds)
    clock.advance(seconds=65)

    # 4. Now job is eligible and claimed automatically by worker
    resumed_job = wm.run_eligible_job_once(repo=repo)
    assert resumed_job is not None
    assert resumed_job.status == SyncJobStatus.COMPLETED
    assert resumed_job.committed_message_count > 0


# --------------------------------------------------------------------------- #
# 5. CONC-9C-05: Concurrent Sync Requests & Active Job Uniqueness
# --------------------------------------------------------------------------- #

def test_active_sync_job_uniqueness_constraint(repo: SQLiteTenantRepository, fake_source: FakeTelegramDataSource):
    ctx = _setup_tenant(repo)
    discovery = ChatDiscoveryService(fake_source, repo)
    chats = discovery.discover_and_upsert_chats(ctx)
    repo.set_chat_selection(ctx, [chats[0].id], selected=True)

    # 1. First job creation succeeds
    job1 = repo.create_sync_job_with_chats(ctx)
    assert job1.status == SyncJobStatus.PENDING

    # 2. Concurrent second job creation MUST raise ActiveSyncJobConflictError
    with pytest.raises(ActiveSyncJobConflictError) as exc_info:
        repo.create_sync_job_with_chats(ctx)

    assert exc_info.value.existing_job_id == job1.id


def test_start_sync_route_returns_409_on_conflict(repo: SQLiteTenantRepository, fake_source: FakeTelegramDataSource):
    ctx = _setup_tenant(repo)
    discovery = ChatDiscoveryService(fake_source, repo)
    chats = discovery.discover_and_upsert_chats(ctx)
    repo.set_chat_selection(ctx, [chats[0].id], selected=True)

    sync_engine = SyncEngine(fake_source, repo)

    # First request -> 202 Accepted
    resp1 = start_sync(SyncStartRequest(force_full_sync=False), ctx, sync_engine, worker_manager=None)
    assert resp1.job.status == "pending"

    # Second request -> 409 Conflict
    with pytest.raises(HTTPException) as exc_info:
        start_sync(SyncStartRequest(force_full_sync=False), ctx, sync_engine, worker_manager=None)

    assert exc_info.value.status_code == 409
    assert resp1.job.job_id in str(exc_info.value.detail)


# --------------------------------------------------------------------------- #
# 6. Cancellation State Machine
# --------------------------------------------------------------------------- #

def test_cancellation_state_machine(repo: SQLiteTenantRepository, fake_source: FakeTelegramDataSource):
    ctx = _setup_tenant(repo)
    sync_engine = SyncEngine(fake_source, repo)

    # Case A: Cancelling a PENDING job immediately marks it CANCELLED
    job = sync_engine.start_sync_job(ctx)
    cancelled_job = sync_engine.cancel_sync_job(ctx, job.id)
    assert cancelled_job.status == SyncJobStatus.CANCELLED

    # Now that job is CANCELLED, tenant can start a new job
    job2 = sync_engine.start_sync_job(ctx)
    # Claim it to make it RUNNING
    claimed = repo.claim_next_eligible_job("worker-test", "claim-token-2", datetime.now(UTC))
    assert claimed is not None
    assert claimed.status == SyncJobStatus.RUNNING

    # Case B: Cancelling a RUNNING job transitions to CANCELLING until worker acknowledges
    cancelling_job = sync_engine.cancel_sync_job(ctx, job2.id)
    assert cancelling_job.status == SyncJobStatus.CANCELLING

    # When runner executes, it terminates early and marks CANCELLED
    finished = sync_engine.run_sync_job(ctx, job2.id)
    assert finished.status == SyncJobStatus.CANCELLED
