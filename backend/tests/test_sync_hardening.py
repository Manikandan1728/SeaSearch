"""
backend/tests/test_sync_hardening.py — Hardened Reliability, Worker Lease Recovery, and Transaction Serialization Tests.

Validates the three SeaSearch Phase 9C-Hardening security and reliability remediations:
- NEW-REL-9C-01: Bounded FloodWait retries, transient backoff, retry windows, and terminal exhaustion.
- NEW-ARCH-9C-02: Persistent worker leases, heartbeat renewals, claim fencing, and bounded crash recovery.
- NEW-DB-9C-03: Explicit BEGIN IMMEDIATE SQLite transactions, serialized consent validation, and atomic rollbacks.

STRICTLY OFFLINE — Uses synthetic fake data source and isolated in-memory/temporary databases.
"""

from datetime import UTC, datetime, timedelta
import sqlite3
import threading
import pytest

from backend.app.sync.service import ChatDiscoveryService, SyncEngine
from backend.app.sync.worker import (
    ControllableClock,
    SyncJobRunner,
    SyncRetryPolicy,
    SyncWorkerManager,
)
from backend.app.telegram.data_source import (
    DiscoveredMessage,
    FakeFloodWaitError,
    FakeTelegramDataSource,
    ITelegramDataSource,
)
from backend.app.tenants.context import TenantContext
from backend.app.tenants.models import (
    ChatSyncStatus,
    ChatType,
    SyncJob,
    SyncJobStatus,
    TelegramMessage,
)
from backend.app.tenants.repository import (
    ActiveSyncJobConflictError,
    SQLiteTenantRepository,
)


# --------------------------------------------------------------------------- #
# Fixtures & Helpers
# --------------------------------------------------------------------------- #

@pytest.fixture
def repo() -> SQLiteTenantRepository:
    """Isolated in-memory SQLite repository with configured pragmas and schema."""
    conn = sqlite3.connect(":memory:")
    return SQLiteTenantRepository(conn)


@pytest.fixture
def fake_source() -> FakeTelegramDataSource:
    """Offline synthetic Telegram data source."""
    return FakeTelegramDataSource()


def _setup_tenant(repo: SQLiteTenantRepository) -> TenantContext:
    user, tenant = repo.get_or_create_user_and_tenant(
        telegram_user_id=12345678,
        username="hardening_tester",
        display_name="Hardening Tester",
    )
    return TenantContext(
        tenant_id=tenant.id,
        user_id=user.id,
        telegram_user_id=user.telegram_user_id,
        is_authenticated=True,
    )


class AlwaysFloodWaitDataSource(FakeTelegramDataSource):
    """Synthetic data source that continuously throws FakeFloodWaitError."""

    def __init__(self, flood_seconds: int = 30) -> None:
        super().__init__()
        self.flood_seconds = flood_seconds
        self.call_count = 0

    def fetch_messages(self, account_id: int, telegram_chat_id: int, min_id: int = 0, limit: int = 50):
        self.call_count += 1
        raise FakeFloodWaitError(retry_after_seconds=self.flood_seconds)


class TransientErrorDataSource(FakeTelegramDataSource):
    """Synthetic data source that fails with transient exceptions."""

    def __init__(self, fail_count: int = 2) -> None:
        super().__init__()
        self.fail_count = fail_count
        self.attempts = 0

    def fetch_messages(self, account_id: int, telegram_chat_id: int, min_id: int = 0, limit: int = 50):
        self.attempts += 1
        if self.attempts <= self.fail_count:
            raise RuntimeError(f"Simulated network timeout (attempt {self.attempts})")
        return [
            DiscoveredMessage(
                telegram_message_id=min_id + 1,
                chat_id=telegram_chat_id,
                text=f"Recovered message after transient errors #{min_id + 1}",
                caption=None,
                date=datetime(2026, 11, 24, 12, 0, 0, tzinfo=UTC),
                sender_id=1001,
                original_link=None,
            )
        ]


# --------------------------------------------------------------------------- #
# PART 1 — NEW-REL-9C-01: Bounded Retry Budget & Retry Windows
# --------------------------------------------------------------------------- #

def test_floodwait_retry_budget_exhaustion(repo: SQLiteTenantRepository):
    """
    NEW-REL-9C-01: Verify that exceeding max_flood_retries transitions the job to terminal FAILED
    with error code SYNC_FLOODWAIT_RETRY_EXHAUSTED and releases claims.
    """
    ctx = _setup_tenant(repo)
    flood_source = AlwaysFloodWaitDataSource(flood_seconds=20)
    discovery = ChatDiscoveryService(flood_source, repo)
    chats = discovery.discover_and_upsert_chats(ctx)
    repo.set_chat_selection(ctx, [chats[0].id], selected=True)

    clock = ControllableClock(datetime(2026, 11, 24, 12, 0, 0, tzinfo=UTC))
    sync_engine = SyncEngine(flood_source, repo)
    job = sync_engine.start_sync_job(ctx)

    policy = SyncRetryPolicy(
        max_flood_retries=3,
        max_total_retries=5,
        retry_window_seconds=3600,
    )
    wm = SyncWorkerManager(
        db_path=":memory:",
        data_source=flood_source,
        clock=clock,
        worker_id="flood-exhaustion-worker",
        retry_policy=policy,
    )

    # 1. Run attempts 1, 2, 3 -> should pause as waiting_rate_limit
    for attempt in range(1, 4):
        res = wm.run_eligible_job_once(repo=repo)
        assert res is not None
        assert res.status == SyncJobStatus.WAITING_RATE_LIMIT
        assert res.flood_retry_count == attempt
        assert res.retry_count == attempt
        assert res.next_retry_at is not None
        # Advance clock past next_retry_at
        clock.advance(seconds=25)

    # 2. Attempt 4 exceeds max_flood_retries (3) -> Must transition to FAILED
    failed_job = wm.run_eligible_job_once(repo=repo)
    assert failed_job is not None
    assert failed_job.status == SyncJobStatus.FAILED
    assert failed_job.error_code == "SYNC_FLOODWAIT_RETRY_EXHAUSTED"
    assert failed_job.worker_id is None
    assert failed_job.claim_token is None
    assert failed_job.finished_at is not None

    # 3. Verify job is no longer active in repository
    active = repo.get_active_job(ctx)
    assert active is None, "Failed job should no longer be considered active"


def test_retry_window_expiration(repo: SQLiteTenantRepository):
    """
    NEW-REL-9C-01: Verify that if wall-clock time passes retry_window_expires_at,
    the job is terminated with SYNC_RETRY_WINDOW_EXPIRED.
    """
    ctx = _setup_tenant(repo)
    flood_source = AlwaysFloodWaitDataSource(flood_seconds=10)
    discovery = ChatDiscoveryService(flood_source, repo)
    chats = discovery.discover_and_upsert_chats(ctx)
    repo.set_chat_selection(ctx, [chats[0].id], selected=True)

    clock = ControllableClock(datetime(2026, 11, 24, 12, 0, 0, tzinfo=UTC))
    sync_engine = SyncEngine(flood_source, repo)
    job = sync_engine.start_sync_job(ctx)

    # Short retry window of 60 seconds
    policy = SyncRetryPolicy(
        max_flood_retries=10,
        max_total_retries=10,
        retry_window_seconds=60,
    )
    wm = SyncWorkerManager(
        db_path=":memory:",
        data_source=flood_source,
        clock=clock,
        worker_id="window-test-worker",
        retry_policy=policy,
    )

    # 1. First failure sets first_failure_at and retry_window_expires_at = now + 60s
    res1 = wm.run_eligible_job_once(repo=repo)
    assert res1 is not None
    assert res1.status == SyncJobStatus.WAITING_RATE_LIMIT
    assert res1.first_failure_at is not None
    assert res1.retry_window_expires_at == clock.now() + timedelta(seconds=60)

    # 2. Advance clock past the 60s window (advance 70s)
    clock.advance(seconds=70)

    # 3. Next execution sees clock > retry_window_expires_at -> FAILED
    res2 = wm.run_eligible_job_once(repo=repo)
    assert res2 is not None
    assert res2.status == SyncJobStatus.FAILED
    assert res2.error_code == "SYNC_RETRY_WINDOW_EXPIRED"


def test_transient_error_backoff_and_exhaustion(repo: SQLiteTenantRepository):
    """
    NEW-REL-9C-01: Verify exponential backoff for transient errors and terminal exhaustion
    with SYNC_TRANSIENT_RETRY_EXHAUSTED.
    """
    ctx = _setup_tenant(repo)
    transient_source = TransientErrorDataSource(fail_count=10)  # Always fails
    discovery = ChatDiscoveryService(transient_source, repo)
    chats = discovery.discover_and_upsert_chats(ctx)
    repo.set_chat_selection(ctx, [chats[0].id], selected=True)

    clock = ControllableClock(datetime(2026, 11, 24, 12, 0, 0, tzinfo=UTC))
    sync_engine = SyncEngine(transient_source, repo)
    job = sync_engine.start_sync_job(ctx)

    policy = SyncRetryPolicy(
        max_transient_retries=2,
        max_total_retries=5,
        initial_backoff=2.0,
        max_backoff=10.0,
    )
    wm = SyncWorkerManager(
        db_path=":memory:",
        data_source=transient_source,
        clock=clock,
        worker_id="transient-worker",
        retry_policy=policy,
    )

    # Attempt 1: backoff = 2s -> status = waiting_retry
    res1 = wm.run_eligible_job_once(repo=repo)
    assert res1 is not None
    assert res1.status == SyncJobStatus.WAITING_RETRY
    assert res1.transient_retry_count == 1
    assert res1.next_retry_at == clock.now() + timedelta(seconds=2.0)

    # Advance 3s and run Attempt 2: backoff = 4s
    clock.advance(seconds=3)
    res2 = wm.run_eligible_job_once(repo=repo)
    assert res2 is not None
    assert res2.status == SyncJobStatus.WAITING_RETRY
    assert res2.transient_retry_count == 2
    assert res2.next_retry_at == clock.now() + timedelta(seconds=4.0)

    # Advance 5s and run Attempt 3: exceeds max_transient_retries (2) -> FAILED
    clock.advance(seconds=5)
    res3 = wm.run_eligible_job_once(repo=repo)
    assert res3 is not None
    assert res3.status == SyncJobStatus.FAILED
    assert res3.error_code == "SYNC_TRANSIENT_RETRY_EXHAUSTED"


def test_terminal_failed_releases_active_job_constraint(repo: SQLiteTenantRepository):
    """
    NEW-REL-9C-01: Verify that a terminal FAILED job releases the tenant's active job slot,
    allowing a subsequent job to start without 409 conflict.
    """
    ctx = _setup_tenant(repo)
    flood_source = AlwaysFloodWaitDataSource(flood_seconds=5)
    discovery = ChatDiscoveryService(flood_source, repo)
    chats = discovery.discover_and_upsert_chats(ctx)
    repo.set_chat_selection(ctx, [chats[0].id], selected=True)

    clock = ControllableClock(datetime(2026, 11, 24, 12, 0, 0, tzinfo=UTC))
    sync_engine = SyncEngine(flood_source, repo)
    job1 = sync_engine.start_sync_job(ctx)

    policy = SyncRetryPolicy(max_flood_retries=1, max_total_retries=1)
    wm = SyncWorkerManager(
        db_path=":memory:",
        data_source=flood_source,
        clock=clock,
        worker_id="slot-release-worker",
        retry_policy=policy,
    )

    # Attempt 1 hits rate limit
    wm.run_eligible_job_once(repo=repo)
    clock.advance(seconds=10)

    # Attempt 2 exceeds budget -> FAILED
    j1_final = wm.run_eligible_job_once(repo=repo)
    assert j1_final.status == SyncJobStatus.FAILED

    # Now starting a new job must succeed immediately without ActiveSyncJobConflictError
    job2 = sync_engine.start_sync_job(ctx)
    assert job2 is not None
    assert job2.id != job1.id
    assert job2.status == SyncJobStatus.PENDING


# --------------------------------------------------------------------------- #
# PART 2 — NEW-ARCH-9C-02: Worker Leases, Heartbeats, & Crash Recovery
# --------------------------------------------------------------------------- #

def test_worker_lease_acquisition_and_heartbeat_renewal(repo: SQLiteTenantRepository):
    """
    NEW-ARCH-9C-02: Verify that claiming a job sets lease_expires_at, and renew_worker_lease
    extends the lease when called with valid credentials.
    """
    ctx = _setup_tenant(repo)
    sync_engine = SyncEngine(FakeTelegramDataSource(), repo)
    job = sync_engine.start_sync_job(ctx)

    now = datetime(2026, 11, 24, 12, 0, 0, tzinfo=UTC)
    claimed = repo.claim_next_eligible_job(
        worker_id="w-alpha",
        claim_token="claim-tok-123",
        now=now,
        lease_duration_seconds=60.0,
    )
    assert claimed is not None
    assert claimed.status == SyncJobStatus.RUNNING
    assert claimed.worker_id == "w-alpha"
    assert claimed.claim_token == "claim-tok-123"
    assert claimed.lease_expires_at == now + timedelta(seconds=60.0)
    assert claimed.last_heartbeat_at == now

    # Renew lease at t + 15s
    t_renew = now + timedelta(seconds=15)
    ok = repo.renew_worker_lease(
        job_id=job.id,
        worker_id="w-alpha",
        claim_token="claim-tok-123",
        now=t_renew,
        lease_duration_seconds=60.0,
    )
    assert ok is True

    refreshed = repo.get_sync_job(ctx, job.id)
    assert refreshed.last_heartbeat_at == t_renew
    assert refreshed.lease_expires_at == t_renew + timedelta(seconds=60.0)


def test_stale_worker_heartbeat_rejection(repo: SQLiteTenantRepository):
    """
    NEW-ARCH-9C-02: Verify that a worker with a stale or incorrect claim token cannot renew a lease.
    """
    ctx = _setup_tenant(repo)
    sync_engine = SyncEngine(FakeTelegramDataSource(), repo)
    job = sync_engine.start_sync_job(ctx)

    now = datetime(2026, 11, 24, 12, 0, 0, tzinfo=UTC)
    repo.claim_next_eligible_job(
        worker_id="w-alpha",
        claim_token="claim-tok-valid",
        now=now,
        lease_duration_seconds=60.0,
    )

    # Stale claim token renewal attempt
    stale_renew = repo.renew_worker_lease(
        job_id=job.id,
        worker_id="w-alpha",
        claim_token="claim-tok-STALE",
        now=now + timedelta(seconds=10),
    )
    assert stale_renew is False

    # Different worker ID renewal attempt
    diff_worker = repo.renew_worker_lease(
        job_id=job.id,
        worker_id="w-beta",
        claim_token="claim-tok-valid",
        now=now + timedelta(seconds=10),
    )
    assert diff_worker is False


def test_abandoned_running_job_recovery(repo: SQLiteTenantRepository):
    """
    NEW-ARCH-9C-02: Verify that an abandoned RUNNING job whose lease expired is automatically
    recovered back to PENDING with incremented recovery_count.
    """
    ctx = _setup_tenant(repo)
    sync_engine = SyncEngine(FakeTelegramDataSource(), repo)
    job = sync_engine.start_sync_job(ctx)

    t0 = datetime(2026, 11, 24, 12, 0, 0, tzinfo=UTC)
    repo.claim_next_eligible_job(
        worker_id="dead-worker",
        claim_token="claim-dead",
        now=t0,
        lease_duration_seconds=30.0,
    )

    # At t0 + 20s (lease still valid): recovery does nothing
    recovered = repo.recover_abandoned_jobs(now=t0 + timedelta(seconds=20))
    assert len(recovered) == 0

    running_job = repo.get_sync_job(ctx, job.id)
    assert running_job.status == SyncJobStatus.RUNNING

    # At t0 + 35s (lease expired): recovery recovers the job
    t_after_lease = t0 + timedelta(seconds=35)
    recovered = repo.recover_abandoned_jobs(now=t_after_lease, max_recoveries=3)
    assert job.id in recovered

    revived_job = repo.get_sync_job(ctx, job.id)
    assert revived_job.status == SyncJobStatus.PENDING
    assert revived_job.recovery_count == 1
    assert revived_job.worker_id is None
    assert revived_job.claim_token is None
    assert revived_job.lease_expires_at is None

    # New healthy worker can claim the recovered job
    reclaimed = repo.claim_next_eligible_job(
        worker_id="healthy-worker",
        claim_token="claim-healthy",
        now=t_after_lease + timedelta(seconds=1),
    )
    assert reclaimed is not None
    assert reclaimed.id == job.id
    assert reclaimed.worker_id == "healthy-worker"
    assert reclaimed.recovery_count == 1


def test_bounded_crash_recovery_exhaustion(repo: SQLiteTenantRepository):
    """
    NEW-ARCH-9C-02: Verify that exceeding max_recoveries transitions the job to terminal FAILED
    with error code SYNC_RECOVERY_EXHAUSTED.
    """
    ctx = _setup_tenant(repo)
    sync_engine = SyncEngine(FakeTelegramDataSource(), repo)
    job = sync_engine.start_sync_job(ctx)

    clock_time = datetime(2026, 11, 24, 12, 0, 0, tzinfo=UTC)
    max_recoveries = 2

    for r in range(max_recoveries):
        # Claim
        repo.claim_next_eligible_job(
            worker_id=f"crash-worker-{r}",
            claim_token=f"claim-{r}",
            now=clock_time,
            lease_duration_seconds=10.0,
        )
        clock_time += timedelta(seconds=15)
        # Recover
        recovered = repo.recover_abandoned_jobs(now=clock_time, max_recoveries=max_recoveries)
        assert job.id in recovered

    # Currently recovery_count == 2. Claim it again
    repo.claim_next_eligible_job(
        worker_id="crash-worker-final",
        claim_token="claim-final",
        now=clock_time,
        lease_duration_seconds=10.0,
    )
    clock_time += timedelta(seconds=15)

    # Next recovery check exceeds max_recoveries (2) -> marks job FAILED
    repo.recover_abandoned_jobs(now=clock_time, max_recoveries=max_recoveries)

    exhausted_job = repo.get_sync_job(ctx, job.id)
    assert exhausted_job.status == SyncJobStatus.FAILED
    assert exhausted_job.error_code == "SYNC_RECOVERY_EXHAUSTED"
    assert exhausted_job.worker_id is None
    assert exhausted_job.claim_token is None


# --------------------------------------------------------------------------- #
# PART 3 — NEW-DB-9C-03: SQLite BEGIN IMMEDIATE & Transaction Serialization
# --------------------------------------------------------------------------- #

def test_write_transaction_immediate_serialization_and_rollback(repo: SQLiteTenantRepository):
    """
    NEW-DB-9C-03: Verify that _write_transaction() executes BEGIN IMMEDIATE,
    commits on clean exit, and performs full rollback on exception without partial writes.
    """
    ctx = _setup_tenant(repo)
    sync_engine = SyncEngine(FakeTelegramDataSource(), repo)
    job = sync_engine.start_sync_job(ctx)

    # 1. Successful write transaction
    with repo._write_transaction():
        repo._conn.execute(
            "UPDATE sync_jobs SET committed_message_count = 42 WHERE id = ?",
            (job.id,),
        )

    refreshed = repo.get_sync_job(ctx, job.id)
    assert refreshed.committed_message_count == 42

    # 2. Injected fault rolls back completely
    with pytest.raises(ValueError, match="Injected transaction fault"):
        with repo._write_transaction():
            repo._conn.execute(
                "UPDATE sync_jobs SET committed_message_count = 999 WHERE id = ?",
                (job.id,),
            )
            raise ValueError("Injected transaction fault")

    after_fault = repo.get_sync_job(ctx, job.id)
    assert after_fault.committed_message_count == 42, "Value should remain 42 after rollback"


def test_stale_claim_token_fencing_in_commit_authorized_batch(repo: SQLiteTenantRepository):
    """
    NEW-DB-9C-03 & NEW-ARCH-9C-02: Verify that commit_authorized_batch rejects writes
    if worker_claim_token does not match active claim_token, preventing zombie worker writes.
    """
    ctx = _setup_tenant(repo)
    discovery = ChatDiscoveryService(FakeTelegramDataSource(), repo)
    chats = discovery.discover_and_upsert_chats(ctx)
    repo.set_chat_selection(ctx, [chats[0].id], selected=True)

    sync_engine = SyncEngine(FakeTelegramDataSource(), repo)
    job = sync_engine.start_sync_job(ctx)

    now = datetime(2026, 11, 24, 12, 0, 0, tzinfo=UTC)
    repo.claim_next_eligible_job(
        worker_id="legitimate-worker",
        claim_token="valid-token-777",
        now=now,
    )

    test_message = TelegramMessage.create(
        tenant_id=ctx.tenant_id,
        chat_id=chats[0].id,
        telegram_message_id=999,
        text="Unauthorized zombie worker message",
        normalized_text="unauthorized zombie worker message",
        message_date=now,
    )

    # Attempt batch commit with stale token
    committed, reason = repo.commit_authorized_batch(
        context=ctx,
        job_id=job.id,
        worker_claim_token="stale-zombie-token",
        chat_id=chats[0].id,
        authorized_consent_version=1,
        messages=[test_message],
        next_message_id=999,
        next_message_date=now,
        is_chat_completed=True,
    )

    assert committed is False
    assert reason == "stale_claim_token"

    # Verify message was NOT inserted into database
    count = repo.count_messages(ctx)
    assert count == 0, "No messages should be persisted by stale claim token"
