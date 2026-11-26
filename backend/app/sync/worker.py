"""
backend/app/sync/worker.py — Managed Background Synchronization Worker, Runner, and Injectable Clock.

Implements:
- IClock / SystemClock / ControllableClock for deterministic retry testing without sleeping.
- SyncJobRunner: Executes claimed jobs with pre-fetch consent checks, transactional batch persistence,
  graceful FloodWait rate-limit handling, and worker fencing.
- SyncWorkerManager: Background worker thread with wake-up and shutdown events, SQLite-backed queue claiming,
  and fail-closed offline execution.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
import sqlite3
import threading
from typing import Any, Protocol, runtime_checkable
import uuid

from backend.app.core.logging import get_logger
from backend.app.sync.normalization import compute_content_hash, normalize_message
from backend.app.telegram.data_source import FakeFloodWaitError, ITelegramDataSource
from backend.app.tenants.context import TenantContext
from backend.app.tenants.models import (
    SyncJob,
    SyncJobChat,
    SyncJobStatus,
    TelegramMessage,
)
from backend.app.tenants.repository import SQLiteTenantRepository

logger = get_logger(__name__)


# --------------------------------------------------------------------------- #
# 1. Clock Abstraction
# --------------------------------------------------------------------------- #

@runtime_checkable
class IClock(Protocol):
    """Injectable clock for wall-clock deadlines and monotonic timeouts."""

    def now(self) -> datetime:
        """Return the current UTC datetime."""
        ...

    def sleep(self, seconds: float) -> None:
        """Advance or sleep."""
        ...


class SystemClock:
    """Standard system clock using UTC wall-clock time."""

    def now(self) -> datetime:
        return datetime.now(UTC)

    def sleep(self, seconds: float) -> None:
        import time
        time.sleep(seconds)


class ControllableClock:
    """Controllable clock for deterministic testing (REL-9C-04)."""

    def __init__(self, initial_time: datetime | None = None) -> None:
        self._current_time = initial_time or datetime(2026, 11, 24, 12, 0, 0, tzinfo=UTC)

    def now(self) -> datetime:
        return self._current_time

    def advance(self, delta: timedelta | None = None, seconds: float = 0) -> None:
        if delta is not None:
            self._current_time += delta
        if seconds:
            self._current_time += timedelta(seconds=seconds)

    def sleep(self, seconds: float) -> None:
        self.advance(timedelta(seconds=seconds))


# --------------------------------------------------------------------------- #
# 2. Retry Policy & Worker Lease Configuration
# --------------------------------------------------------------------------- #

@dataclass(frozen=True)
class SyncRetryPolicy:
    """Configurable retry budget and worker lease parameters (NEW-REL-9C-01, NEW-ARCH-9C-02)."""

    max_flood_retries: int = 5
    max_transient_retries: int = 3
    max_total_retries: int = 8
    retry_window_seconds: int = 86400
    initial_backoff: float = 2.0
    max_backoff: float = 60.0
    lease_duration_seconds: float = 60.0
    heartbeat_interval_seconds: float = 15.0
    max_recoveries: int = 3


# --------------------------------------------------------------------------- #
# 3. Sync Job Runner (Single Job Execution)
# --------------------------------------------------------------------------- #

class SyncJobRunner:
    """
    Executes a claimed synchronization job within trusted tenant boundaries.
    Enforces:
    - Pre-fetch consent validation before each batch.
    - Transactional batch persistence (SEC-9C-01, REL-9C-03).
    - Rate limit (FloodWait) deadline persistence without thread blocking (REL-9C-04).
    - Bounded retry budget and retry window enforcement (NEW-REL-9C-01).
    - Worker claim fencing and lease heartbeats (NEW-ARCH-9C-02).
    """

    def __init__(
        self,
        repo: SQLiteTenantRepository,
        data_source: ITelegramDataSource,
        clock: IClock,
        shutdown_event: threading.Event,
        job: SyncJob,
        worker_id: str,
        claim_token: str,
        batch_size: int = 50,
        pre_commit_hook: Callable[[], None] | None = None,
        retry_policy: SyncRetryPolicy | None = None,
    ) -> None:
        self._repo = repo
        self._data_source = data_source
        self._clock = clock
        self._shutdown_event = shutdown_event
        self._job = job
        self._worker_id = worker_id
        self._claim_token = claim_token
        self._batch_size = batch_size
        self._pre_commit_hook = pre_commit_hook
        self._retry_policy = retry_policy or SyncRetryPolicy()
        self._last_heartbeat = clock.now()

    def _renew_heartbeat_if_due(self) -> bool:
        """Renew worker lease if heartbeat interval elapsed. Aborts on stale claim."""
        now = self._clock.now()
        if (now - self._last_heartbeat).total_seconds() >= self._retry_policy.heartbeat_interval_seconds:
            ok = self._repo.renew_worker_lease(
                self._job.id,
                self._worker_id,
                self._claim_token,
                now,
                self._retry_policy.lease_duration_seconds,
            )
            if not ok:
                logger.warning("Worker lease renewal rejected for job %s (stale claim or lease expired)", self._job.id)
                return False
            self._last_heartbeat = now
        return True

    def run(self) -> SyncJobStatus:
        """Execute the claimed job and return its final or paused state."""
        # Resolve user_id and telegram_user_id from tenant ownership
        cursor = self._repo._conn.execute(
            """
            SELECT u.id AS user_id, u.telegram_user_id
            FROM tenants t
            JOIN users u ON t.owner_user_id = u.id
            WHERE t.id = ?
            """,
            (self._job.tenant_id,),
        )
        urow = cursor.fetchone()
        real_user_id = urow["user_id"] if urow else self._job.tenant_id
        real_tg_user_id = urow["telegram_user_id"] if urow else 0

        context = TenantContext(
            tenant_id=self._job.tenant_id,
            user_id=real_user_id,
            telegram_user_id=real_tg_user_id,
            is_authenticated=True,
        )

        # Refresh and check if job was cancelled before we started
        fresh_job = self._repo.get_sync_job_by_id(self._job.id)
        if fresh_job and fresh_job.status in (SyncJobStatus.CANCELLED, SyncJobStatus.CANCELLING):
            self._repo.mark_job_finished(
                self._job.id,
                self._claim_token,
                SyncJobStatus.CANCELLED,
            )
            return SyncJobStatus.CANCELLED

        assigned_chats = self._repo.get_sync_job_chats(self._job.id)
        if not assigned_chats:
            # No chats assigned to this job
            self._repo.mark_job_finished(
                self._job.id,
                self._claim_token,
                SyncJobStatus.COMPLETED,
            )
            return SyncJobStatus.COMPLETED

        revoked_chats_count = 0
        synced_chats_count = 0

        # Retrieve dynamic sync limits from configuration
        from backend.app.core.config import get_settings
        settings = get_settings()
        account_messages_ceiling = settings.sync_max_account_messages if settings.sync_account_wide_enabled else 50
        per_chat_limit = settings.sync_max_messages_per_chat if settings.sync_account_wide_enabled else 50

        # Check total messages already committed across all past jobs for this tenant
        cur = self._repo._conn.execute(
            "SELECT COUNT(*) AS total_synced FROM telegram_messages WHERE tenant_id = ?",
            (self._job.tenant_id,),
        )
        row = cur.fetchone()
        existing_synced_count = row["total_synced"] if row else 0
        if existing_synced_count >= account_messages_ceiling:
            logger.info("Tenant %s already reached sync limit (%d messages). Concluding job.", self._job.tenant_id, account_messages_ceiling)
            self._repo.mark_job_finished(self._job.id, self._claim_token, SyncJobStatus.COMPLETED)
            return SyncJobStatus.COMPLETED

        total_job_messages_committed = existing_synced_count

        for assigned in assigned_chats:
            if total_job_messages_committed >= account_messages_ceiling:
                logger.info("Reached maximum sync quota (%d messages). Concluding job.", account_messages_ceiling)
                break
            if self._shutdown_event.is_set():
                return SyncJobStatus.RUNNING

            if not self._renew_heartbeat_if_due():
                return SyncJobStatus.CANCELLED

            # Refresh job cancellation state
            fresh_job = self._repo.get_sync_job(context, self._job.id)
            if fresh_job and fresh_job.status in (SyncJobStatus.CANCELLED, SyncJobStatus.CANCELLING):
                self._repo.mark_job_finished(
                    self._job.id,
                    self._claim_token,
                    SyncJobStatus.CANCELLED,
                )
                return SyncJobStatus.CANCELLED

            # Pre-fetch consent validation (SEC-9C-01)
            chat = self._repo.get_chat(context, assigned.chat_id)
            if not chat or not chat.selected_for_sync or chat.consent_version != assigned.authorized_consent_version:
                logger.info(
                    "Consent revoked or version mismatch on chat %s (auth version %d, current version %d). Skipping.",
                    assigned.chat_id,
                    assigned.authorized_consent_version,
                    chat.consent_version if chat else -1,
                )
                revoked_chats_count += 1
                continue

            # Context telegram_user_id derived from chat or job
            account_id = context.telegram_user_id or 1001
            min_id = assigned.last_processed_message_id

            chat_completed = False
            while True:
                if self._shutdown_event.is_set():
                    return SyncJobStatus.RUNNING

                if not self._renew_heartbeat_if_due():
                    return SyncJobStatus.CANCELLED

                fresh_job = self._repo.get_sync_job(context, self._job.id)
                if fresh_job and fresh_job.status in (SyncJobStatus.CANCELLED, SyncJobStatus.CANCELLING):
                    self._repo.mark_job_finished(
                        self._job.id,
                        self._claim_token,
                        SyncJobStatus.CANCELLED,
                    )
                    return SyncJobStatus.CANCELLED

                # Pre-fetch check before fetching each batch
                chat = self._repo.get_chat(context, assigned.chat_id)
                if not chat or not chat.selected_for_sync or chat.consent_version != assigned.authorized_consent_version:
                    logger.info("Consent revoked prior to batch fetch for chat %s. Aborting chat.", assigned.chat_id)
                    revoked_chats_count += 1
                    break

                remaining_quota = account_messages_ceiling - total_job_messages_committed
                if remaining_quota <= 0:
                    break

                batch_limit = min(self._batch_size, remaining_quota, per_chat_limit)
                try:
                    raw_messages = self._data_source.fetch_messages(
                        account_id=account_id,
                        telegram_chat_id=chat.telegram_chat_id,
                        min_id=min_id,
                        limit=batch_limit,
                    )
                except FakeFloodWaitError as exc:
                    # Simulated FloodWait with bounded retry budget (REL-9C-04, NEW-REL-9C-01)
                    deadline = self._clock.now() + timedelta(seconds=exc.retry_after_seconds)
                    logger.warning(
                        "FloodWait on chat %d: pausing job %s until %s (%ds)",
                        chat.telegram_chat_id,
                        self._job.id,
                        deadline.isoformat(),
                        exc.retry_after_seconds,
                    )
                    success, status_or_code = self._repo.mark_job_rate_limited(
                        self._job.id,
                        self._claim_token,
                        retry_deadline=deadline,
                        retry_after_seconds=exc.retry_after_seconds,
                        now=self._clock.now(),
                        max_flood_retries=self._retry_policy.max_flood_retries,
                        max_total_retries=self._retry_policy.max_total_retries,
                        retry_window_seconds=self._retry_policy.retry_window_seconds,
                    )
                    if success:
                        return SyncJobStatus.WAITING_RATE_LIMIT
                    return SyncJobStatus.FAILED
                except Exception as exc:
                    logger.exception("Error syncing chat %s: %s", assigned.chat_id, exc)
                    fresh_j = self._repo.get_sync_job_by_id(self._job.id)
                    t_count = fresh_j.transient_retry_count if fresh_j else 0
                    backoff_sec = min(self._retry_policy.initial_backoff * (2 ** t_count), self._retry_policy.max_backoff)
                    next_retry = self._clock.now() + timedelta(seconds=backoff_sec)
                    success, status_or_code = self._repo.mark_job_transient_error(
                        self._job.id,
                        self._claim_token,
                        error_message=str(exc)[:100],
                        next_retry_at=next_retry,
                        now=self._clock.now(),
                        max_transient_retries=self._retry_policy.max_transient_retries,
                        max_total_retries=self._retry_policy.max_total_retries,
                        retry_window_seconds=self._retry_policy.retry_window_seconds,
                    )
                    if success:
                        return SyncJobStatus.WAITING_RETRY
                    return SyncJobStatus.FAILED

                is_last_batch = len(raw_messages) < self._batch_size
                domain_messages: list[TelegramMessage] = []
                next_id = min_id
                next_date = None

                if raw_messages:
                    for m in raw_messages:
                        norm = normalize_message(m.text, m.caption)
                        c_hash = compute_content_hash(m.text, m.caption, m.sender_id, m.date)
                        domain_messages.append(
                            TelegramMessage.create(
                                tenant_id=context.tenant_id,
                                chat_id=assigned.chat_id,
                                telegram_message_id=m.telegram_message_id,
                                text=m.text,
                                normalized_text=norm,
                                message_date=m.date,
                                sender_id=m.sender_id,
                                original_link=m.original_link,
                                content_hash=c_hash,
                            )
                        )
                    next_id = max(m.telegram_message_id for m in raw_messages)
                    next_date = raw_messages[-1].date
                    min_id = next_id

                # Controlled testing hook for race injection (e.g., revoking consent right after fetch)
                if self._pre_commit_hook:
                    self._pre_commit_hook()

                # Transactional batch persistence (SEC-9C-01, REL-9C-03)
                committed, reason = self._repo.commit_authorized_batch(
                    context=context,
                    job_id=self._job.id,
                    worker_claim_token=self._claim_token,
                    chat_id=assigned.chat_id,
                    authorized_consent_version=assigned.authorized_consent_version,
                    messages=domain_messages,
                    next_message_id=next_id,
                    next_message_date=next_date,
                    is_chat_completed=is_last_batch,
                )

                if committed:
                    total_job_messages_committed += len(domain_messages)
                else:
                    logger.warning("Batch persistence rejected for chat %s (reason: %s)", assigned.chat_id, reason)
                    if reason == "consent_revoked":
                        revoked_chats_count += 1
                        break
                    elif reason in ("job_cancelled", "stale_claim_token"):
                        return SyncJobStatus.CANCELLED

                if is_last_batch:
                    chat_completed = True
                    synced_chats_count += 1
                    break

        # Compute terminal state
        total_assigned = len(assigned_chats)
        if revoked_chats_count == total_assigned:
            terminal_status = SyncJobStatus.CANCELLED
        elif revoked_chats_count > 0:
            terminal_status = SyncJobStatus.PARTIALLY_COMPLETED
        else:
            terminal_status = SyncJobStatus.COMPLETED

        self._repo.mark_job_finished(
            self._job.id,
            self._claim_token,
            terminal_status,
        )
        return terminal_status


# --------------------------------------------------------------------------- #
# 3. Managed Background Worker Manager
# --------------------------------------------------------------------------- #

class SyncWorkerManager:
    """
    Manages an offline background worker thread that processes persistent SQLite jobs.
    Uses:
    - threading.Event for wake-up and shutdown (ARCH-9C-02).
    - Independently owned SQLite connection per worker thread.
    - Automatic FloodWait retry resumption (REL-9C-04).
    - Database-enforced atomic claiming (CONC-9C-05).
    """

    def __init__(
        self,
        db_path: str,
        data_source: ITelegramDataSource,
        clock: IClock | None = None,
        poll_interval: float = 1.0,
        worker_id: str | None = None,
        retry_policy: SyncRetryPolicy | None = None,
    ) -> None:
        self._db_path = db_path
        self._data_source = data_source
        self._clock = clock or SystemClock()
        self._poll_interval = poll_interval
        self._worker_id = worker_id or f"worker-{uuid.uuid4().hex[:8]}"
        self._retry_policy = retry_policy or SyncRetryPolicy()

        self._wake_event = threading.Event()
        self._shutdown_event = threading.Event()
        self._thread: threading.Thread | None = None
        self._lock = threading.Lock()

    @property
    def is_running(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    def start(self) -> None:
        """Start the managed background worker thread if not already running."""
        with self._lock:
            if self.is_running:
                return
            self._shutdown_event.clear()
            self._wake_event.clear()
            self._thread = threading.Thread(
                target=self._worker_loop,
                name="SeaSearchSyncWorker",
                daemon=True,
            )
            self._thread.start()
            logger.info("Started background synchronization worker %s", self._worker_id)

    def shutdown(self, timeout: float = 5.0) -> None:
        """Signal worker shutdown and join thread within bounded timeout."""
        with self._lock:
            if not self.is_running or self._thread is None:
                return
            self._shutdown_event.set()
            self._wake_event.set()
            self._thread.join(timeout=timeout)
            if self._thread.is_alive():
                logger.warning("Worker thread did not terminate within %0.1fs timeout", timeout)
            else:
                logger.info("Worker thread %s cleanly stopped", self._worker_id)
            self._thread = None

    def notify_work_available(self) -> None:
        """Wake up the worker thread immediately when new work or retries arrive."""
        self._wake_event.set()

    def run_eligible_job_once(
        self,
        repo: SQLiteTenantRepository | None = None,
        pre_commit_hook: Callable[[], None] | None = None,
    ) -> SyncJob | None:
        """
        Claim and execute a single eligible job synchronously.
        Useful for deterministic testing or single-step execution.
        """
        claim_token = str(uuid.uuid4())
        own_conn = False
        if repo is None:
            from backend.app.storage.database import get_connection
            conn = get_connection(self._db_path)
            repo = SQLiteTenantRepository(conn)
            own_conn = True

        try:
            # Recover abandoned jobs prior to claiming (NEW-ARCH-9C-02)
            repo.recover_abandoned_jobs(
                now=self._clock.now(),
                max_recoveries=self._retry_policy.max_recoveries,
            )

            job = repo.claim_next_eligible_job(
                worker_id=self._worker_id,
                claim_token=claim_token,
                now=self._clock.now(),
                lease_duration_seconds=self._retry_policy.lease_duration_seconds,
            )
            if not job:
                return None

            runner = SyncJobRunner(
                repo=repo,
                data_source=self._data_source,
                clock=self._clock,
                shutdown_event=self._shutdown_event,
                job=job,
                worker_id=self._worker_id,
                claim_token=claim_token,
                pre_commit_hook=pre_commit_hook,
                retry_policy=self._retry_policy,
            )
            runner.run()
            return repo.get_sync_job_by_id(job.id)
        finally:
            if own_conn and repo:
                repo._conn.close()

    def _worker_loop(self) -> None:
        """Main background loop executing on dedicated worker thread."""
        from backend.app.storage.database import get_connection

        conn = get_connection(self._db_path)
        repo = SQLiteTenantRepository(conn)

        try:
            while not self._shutdown_event.is_set():
                # Recover abandoned jobs prior to claiming (NEW-ARCH-9C-02)
                repo.recover_abandoned_jobs(
                    now=self._clock.now(),
                    max_recoveries=self._retry_policy.max_recoveries,
                )

                claim_token = str(uuid.uuid4())
                job = repo.claim_next_eligible_job(
                    worker_id=self._worker_id,
                    claim_token=claim_token,
                    now=self._clock.now(),
                    lease_duration_seconds=self._retry_policy.lease_duration_seconds,
                )

                if job:
                    # Execute claimed job
                    runner = SyncJobRunner(
                        repo=repo,
                        data_source=self._data_source,
                        clock=self._clock,
                        shutdown_event=self._shutdown_event,
                        job=job,
                        worker_id=self._worker_id,
                        claim_token=claim_token,
                        retry_policy=self._retry_policy,
                    )
                    runner.run()
                    # Check immediately for another job
                    continue

                # No eligible job right now; wait for wake-up event or timeout
                self._wake_event.wait(timeout=self._poll_interval)
                self._wake_event.clear()

        except Exception as exc:
            logger.exception("Unhandled error in worker loop %s: %s", self._worker_id, exc)
        finally:
            conn.close()
