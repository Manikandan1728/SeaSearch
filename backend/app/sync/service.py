"""
backend/app/sync/service.py — Telegram Chat Discovery and Tenant-Scoped Sync Engine.

Provides:
- ChatDiscoveryService: Discovers accessible chats via ITelegramDataSource and registers them.
  Strictly enforces user consent by defaulting selected_for_sync to False.
- SyncEngine: Executes background sync jobs, tracks resumable checkpoints atomically,
  enforces user consent, supports graceful cancellation, and handles simulated FloodWait
  rate-limiting without blocking server threads.
"""

from __future__ import annotations

from datetime import UTC, datetime
import json
from typing import Any

from backend.app.core.logging import get_logger
from backend.app.sync.normalization import compute_content_hash, normalize_message
from backend.app.telegram.data_source import (
    FakeFloodWaitError,
    ITelegramDataSource,
)
from backend.app.tenants.context import TenantContext
from backend.app.tenants.models import (
    ChatSyncStatus,
    ChatType,
    SyncJob,
    SyncJobStatus,
    TelegramChat,
    TelegramMessage,
)
from backend.app.tenants.repository import SQLiteTenantRepository

logger = get_logger(__name__)


class ChatDiscoveryService:
    """Discovers accessible Telegram chats and synchronizes metadata into tenant storage."""

    def __init__(
        self,
        data_source: ITelegramDataSource,
        tenant_repo: SQLiteTenantRepository,
    ) -> None:
        self._data_source = data_source
        self._tenant_repo = tenant_repo

    def discover_and_upsert_chats(self, context: TenantContext) -> list[TelegramChat]:
        """
        Query data source for chats accessible by the authenticated user.
        Upsert into SQLite while strictly preserving user consent (selected_for_sync).
        """
        raw_chats = self._data_source.list_chats(context.telegram_user_id)
        saved_chats: list[TelegramChat] = []

        for d in raw_chats:
            try:
                ctype = ChatType(d.chat_type.lower())
            except ValueError:
                ctype = ChatType.CHANNEL

            existing = self._tenant_repo.get_chat_by_telegram_id(context, d.telegram_chat_id)
            if existing:
                # Update title / type if changed, keep consent flag intact
                existing.title = d.title
                existing.chat_type = ctype
                updated = self._tenant_repo.upsert_chat(context, existing)
                saved_chats.append(updated)
            else:
                # Newly discovered chat: NEVER auto-select (requires explicit user consent)
                new_chat = TelegramChat.create(
                    tenant_id=context.tenant_id,
                    telegram_chat_id=d.telegram_chat_id,
                    title=d.title,
                    chat_type=ctype,
                    selected_for_sync=False,
                )
                created = self._tenant_repo.upsert_chat(context, new_chat)
                saved_chats.append(created)

        logger.info(
            "Discovered %d chats for tenant %s (user %d)",
            len(saved_chats),
            context.tenant_id,
            context.telegram_user_id,
        )
        return saved_chats


class SyncEngine:
    """
    Coordinates tenant-isolated message synchronization jobs with resumable checkpoints,
    consent enforcement, cancellation, and rate-limit handling.
    """

    def __init__(
        self,
        data_source: ITelegramDataSource,
        tenant_repo: SQLiteTenantRepository,
    ) -> None:
        self._data_source = data_source
        self._tenant_repo = tenant_repo

    def get_active_job(self, context: TenantContext) -> SyncJob | None:
        """Return the currently active sync job for the tenant, if any."""
        return self._tenant_repo.get_active_job(context)

    def start_sync_job(
        self,
        context: TenantContext,
        force_full_sync: bool = False,
        chat_ids: list[str] | None = None,
    ) -> SyncJob:
        """
        Initialize a new sync job record in PENDING state with atomic chat consent snapshots.
        Raises ActiveSyncJobConflictError if an active job already exists for the tenant.
        """
        initial_checkpoint = {
            "force_full_sync": force_full_sync,
            "total_messages_synced": 0,
        }
        job = self._tenant_repo.create_sync_job_with_chats(
            context,
            chat_ids=chat_ids,
            checkpoint_json=json.dumps(initial_checkpoint),
        )
        logger.info(
            "Initialized sync job %s for tenant %s (selected_chats=%d)",
            job.id,
            context.tenant_id,
            job.selected_chat_count,
        )
        return job

    def cancel_sync_job(self, context: TenantContext, job_id: str) -> SyncJob | None:
        """Request cancellation of an active or pending sync job."""
        return self._tenant_repo.request_job_cancellation(context, job_id)

    def run_sync_job(
        self,
        context: TenantContext,
        job_id: str,
        batch_size: int = 50,
    ) -> SyncJob:
        """
        Execute synchronization for selected chats using SyncJobRunner.
        Pure synchronous execution safe for tests and offline processing with mid-job consent checks.
        """
        import threading
        import uuid
        from backend.app.sync.worker import SyncJobRunner, SystemClock

        job = self._tenant_repo.get_sync_job(context, job_id)
        if not job:
            raise ValueError(f"Sync job {job_id} not found for tenant {context.tenant_id}")

        claim_token = job.claim_token or str(uuid.uuid4())
        now = SystemClock().now()
        # If job is pending or waiting_rate_limit, claim it
        claimed = self._tenant_repo.claim_next_eligible_job("sync-engine", claim_token, now)
        target_job = self._tenant_repo.get_sync_job_by_id(job_id) or job

        runner = SyncJobRunner(
            repo=self._tenant_repo,
            data_source=self._data_source,
            clock=SystemClock(),
            shutdown_event=threading.Event(),
            job=target_job,
            worker_id="sync-engine",
            claim_token=target_job.claim_token or claim_token,
            batch_size=batch_size,
        )
        runner.run()
        return self._tenant_repo.get_sync_job(context, job_id) or target_job
