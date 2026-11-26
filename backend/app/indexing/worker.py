"""
backend/app/indexing/worker.py — Managed Indexing Worker and Batch Processing Runner.

Processes pending outbox events from `indexing_outbox`, generates vector embeddings
using the configured `IEmbeddingProvider`, writes vector records to `ITenantVectorStore`,
and atomically persists completion and index state in SQLite.
"""

from __future__ import annotations

import logging
import re
import threading
import time
from typing import Any
import uuid

from backend.app.embeddings.base import IEmbeddingProvider
from backend.app.tenants.context import TenantContext
from backend.app.tenants.models import IndexingOperationType, IndexingOutboxEvent
from backend.app.tenants.repository import SQLiteTenantRepository
from backend.app.tenants.vector_store import ITenantVectorStore, TenantVectorRecord

logger = logging.getLogger(__name__)


class IndexingJobRunner:
    """
    Executes a single indexing batch processing pass across claimed outbox events.
    """

    def __init__(
        self,
        repository: SQLiteTenantRepository,
        vector_store: ITenantVectorStore,
        embedding_provider: IEmbeddingProvider,
        worker_id: str | None = None,
    ) -> None:
        self._repo = repository
        self._vector_store = vector_store
        self._embedding_provider = embedding_provider
        self._worker_id = worker_id or f"indexing-worker-{uuid.uuid4().hex[:8]}"

    @property
    def worker_id(self) -> str:
        return self._worker_id

    def run_cycle(
        self,
        batch_size: int = 50,
        lease_duration_seconds: int = 60,
        tenant_id: str | None = None,
    ) -> int:
        """
        Execute a single worker cycle:
        1. Recover abandoned events whose leases expired.
        2. Claim up to batch_size pending events.
        3. For each event:
           - Verify message existence and chat consent in SQLite.
           - Generate vector embedding.
           - Upsert into tenant vector store.
           - Mark event completed.
        """
        # 1. Recover abandoned events and cleanup obligations
        self._repo.recover_abandoned_indexing_events()
        self._repo.recover_abandoned_cleanup_obligations()

        # 2. Process pending vector cleanup obligations (CONS-9D-01)
        cleanup_claim_token = str(uuid.uuid4())
        cleanup_obligations = self._repo.claim_cleanup_batch(
            worker_id=self._worker_id,
            claim_token=cleanup_claim_token,
            limit=batch_size,
            lease_duration_seconds=lease_duration_seconds,
            tenant_id=tenant_id,
        )
        for ob in cleanup_obligations:
            try:
                ob_ctx = TenantContext(tenant_id=ob.tenant_id, user_id=f"user_{ob.tenant_id}", telegram_user_id=1)
                self._vector_store.delete_exact_vector_ids(ob_ctx, [ob.vector_id])
                self._repo.complete_cleanup_obligation(ob.id, cleanup_claim_token)
            except Exception as exc:
                logger.warning("Error processing cleanup obligation %s: %s", ob.id, exc)
                self._repo.fail_cleanup_obligation(ob.id, cleanup_claim_token, str(exc))

        # 3. Claim next outbox batch
        claim_token = str(uuid.uuid4())
        profile = self._embedding_provider.profile_info()
        events = self._repo.claim_indexing_batch(
            worker_id=self._worker_id,
            claim_token=claim_token,
            limit=batch_size,
            lease_duration_seconds=lease_duration_seconds,
            embedding_profile=profile.name,
            tenant_id=tenant_id,
        )

        if not events:
            return len(cleanup_obligations)

        # Group events by tenant for contextual operations
        by_tenant: dict[str, list[IndexingOutboxEvent]] = {}
        for ev in events:
            by_tenant.setdefault(ev.tenant_id, []).append(ev)

        completed_ids: list[str] = []
        failed_ids: list[str] = []
        vector_ids: dict[str, str] = {}

        for t_id, t_events in by_tenant.items():
            cur = self._repo._conn.execute(
                "SELECT t.id, t.owner_user_id, u.telegram_user_id FROM tenants t JOIN users u ON t.owner_user_id = u.id WHERE t.id = ?",
                (t_id,),
            )
            t_row = cur.fetchone()
            owner_uid = t_row["owner_user_id"] if t_row else f"user_{t_id}"
            tg_uid = t_row["telegram_user_id"] if t_row else 1
            context = TenantContext(tenant_id=t_id, user_id=owner_uid, telegram_user_id=tg_uid)

            # Heartbeat lease renewal
            self._repo.renew_indexing_lease(
                worker_id=self._worker_id,
                claim_token=claim_token,
                event_ids=[e.id for e in t_events],
                lease_duration_seconds=lease_duration_seconds,
            )

            for ev in t_events:
                try:
                    if ev.operation_type == IndexingOperationType.DELETE_VECTOR.value:
                        self._repo.retire_vector_identities(context, message_ids=[ev.message_id], reason="explicit_delete")
                        completed_ids.append(ev.id)
                        continue

                    # Verify message exists and has indexable text
                    msg = self._repo.get_message(context, ev.message_id)
                    if not msg:
                        # Message was deleted; retire vector if any and complete outbox event
                        self._repo.retire_vector_identities(context, message_ids=[ev.message_id], reason="message_missing")
                        completed_ids.append(ev.id)
                        continue

                    # If message text is completely empty, retire any existing vector and skip indexing
                    if not msg.text or not msg.text.strip():
                        self._repo.retire_vector_identities(context, message_ids=[ev.message_id], reason="empty_text")
                        completed_ids.append(ev.id)
                        continue

                    # Check chat consent
                    chat = self._repo.get_chat(context, msg.chat_id)
                    if not chat or not chat.selected_for_sync or chat.consent_revoked_at is not None:
                        # Consent is not active; retire vector if any and complete event
                        self._repo.retire_vector_identities(context, message_ids=[ev.message_id], reason="consent_revoked")
                        completed_ids.append(ev.id)
                        continue

                    # 1. Allocate vector identity with monotonically increasing publication generation
                    coll_clean = re.sub(r"[^a-zA-Z0-9_]", "_", t_id)[:32]
                    collection_name = f"tenant_{coll_clean}"
                    alloc = self._repo.allocate_vector_identity(
                        tenant_id=t_id,
                        message_id=msg.id,
                        target_revision=ev.target_revision,
                        embedding_profile=profile.name,
                        indexing_event_id=ev.id,
                        claim_token=claim_token,
                        worker_id=self._worker_id,
                        collection_name=collection_name,
                        consent_generation=chat.consent_version if chat else 1,
                    )

                    # 2. Pre-write claim validation
                    if not self._repo.validate_pre_write_claim(alloc.allocation_id, claim_token):
                        logger.warning("Pre-write claim validation failed for allocation %s", alloc.allocation_id)
                        failed_ids.append(ev.id)
                        continue

                    # 3. Generate vector embedding
                    embeddings = self._embedding_provider.embed_documents([msg.text])
                    if not embeddings:
                        failed_ids.append(ev.id)
                        continue

                    vec = embeddings[0]
                    record = TenantVectorRecord(
                        tenant_id=t_id,
                        message_id=msg.id,
                        chat_id=msg.chat_id,
                        embedding=vec,
                        model_version=profile.model_version,
                        metadata={
                            "message_date": msg.message_date.isoformat(),
                            "content_hash": msg.content_hash,
                        },
                        revision=ev.target_revision,
                        vector_id=alloc.vector_id,
                        allocation_id=alloc.allocation_id,
                    )

                    # 4. Upsert into tenant vector store with exact allocated vector_id
                    self._vector_store.upsert_vectors(context, [record])

                    # 5. Atomically publish allocated vector in SQLite with fencing check
                    published = self._repo.publish_allocated_vector(alloc.allocation_id, claim_token)
                    if published:
                        vector_ids[ev.id] = alloc.vector_id
                        completed_ids.append(ev.id)
                    else:
                        logger.warning("Fenced stale worker write for allocation %s (event %s)", alloc.allocation_id, ev.id)
                        failed_ids.append(ev.id)

                except Exception as exc:
                    logger.warning("Error processing outbox event %s: %s", ev.id, exc)
                    failed_ids.append(ev.id)

        # Mark completed and failed
        if completed_ids:
            self._repo.mark_indexing_completed(
                worker_id=self._worker_id,
                claim_token=claim_token,
                completed_event_ids=completed_ids,
                vector_ids=vector_ids,
            )
        if failed_ids:
            self._repo.mark_indexing_failed(
                worker_id=self._worker_id,
                claim_token=claim_token,
                failed_event_ids=failed_ids,
                error_message="Worker exception during embedding/upsert",
            )

        return len(completed_ids)


class IndexingWorkerManager:
    """
    Background worker manager managing a thread that continuously polls and runs
    IndexingJobRunner passes until stopped.
    Uses independently owned SQLite connections on the worker thread for safe concurrency.
    """

    def __init__(
        self,
        runner: IndexingJobRunner,
        poll_interval_seconds: float = 2.0,
        db_path: str | None = None,
        min_free_ram_mb: int = 300,
        min_free_disk_mb: int = 500,
    ) -> None:
        self._runner = runner
        self._poll_interval = poll_interval_seconds
        self._db_path = db_path
        self._min_free_ram_mb = min_free_ram_mb
        self._min_free_disk_mb = min_free_disk_mb
        self._stop_event = threading.Event()
        self._wake_event = threading.Event()
        self._thread: threading.Thread | None = None
        self._lock = threading.Lock()

    @property
    def is_running(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    def _check_resources(self) -> bool:
        """Check available RAM and disk space before heavy embedding computation."""
        try:
            import psutil
            import shutil

            mem = psutil.virtual_memory()
            if mem.available < (self._min_free_ram_mb * 1024 * 1024):
                logger.warning(
                    "Low RAM available (%d MB < %d MB threshold). Pausing indexing pass.",
                    mem.available // (1024 * 1024),
                    self._min_free_ram_mb,
                )
                return False

            disk = shutil.disk_usage(".")
            if disk.free < (self._min_free_disk_mb * 1024 * 1024):
                logger.warning(
                    "Low disk space available (%d MB < %d MB threshold). Pausing indexing pass.",
                    disk.free // (1024 * 1024),
                    self._min_free_disk_mb,
                )
                return False

            return True
        except Exception:
            return True

    def start(self) -> None:
        with self._lock:
            if self.is_running:
                return
            self._stop_event.clear()
            self._wake_event.clear()
            self._thread = threading.Thread(
                target=self._run_loop,
                name="SeaSearch-IndexingWorker",
                daemon=True,
            )
            self._thread.start()
            logger.info("Indexing worker started (thread=%s)", self._thread.name)

    def stop(self, timeout_seconds: float = 5.0) -> None:
        with self._lock:
            if not self.is_running or self._thread is None:
                return
            self._stop_event.set()
            self._wake_event.set()
            self._thread.join(timeout=timeout_seconds)
            self._thread = None
            logger.info("Indexing worker stopped.")

    def wake(self) -> None:
        self._wake_event.set()

    def _run_loop(self) -> None:
        from backend.app.storage.database import get_connection

        own_conn = None
        if self._db_path:
            # Dedicated independently owned connection for the worker thread
            own_conn = get_connection(self._db_path)
            self._runner._repo = SQLiteTenantRepository(own_conn)

        try:
            while not self._stop_event.is_set():
                if not self._check_resources():
                    # Sleep briefly and retry when system has sufficient resources
                    self._stop_event.wait(timeout=10.0)
                    continue

                try:
                    processed = self._runner.run_cycle(batch_size=50)
                    if processed > 0:
                        # If work was done, immediately continue to drain queue
                        continue
                except Exception as exc:
                    logger.error("Unexpected error in indexing worker cycle: %s", exc)

                # Wait for next poll interval or wake trigger
                self._wake_event.wait(timeout=self._poll_interval)
                self._wake_event.clear()
        finally:
            if own_conn:
                try:
                    own_conn.close()
                except Exception:
                    pass
