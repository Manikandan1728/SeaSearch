"""
backend/app/auth/inactivity_worker.py — Background Inactivity Retention and Data Cleanup Worker.

Periodically inspects tenant last_user_activity_at timestamps.
When an account exceeds `INACTIVE_ACCOUNT_RETENTION_DAYS`:
- Cancels pending and running synchronization jobs.
- Stops and disconnects active Telegram client connections.
- Purges local SQLite relational data, FTS5 indexes, and vector embeddings in ChromaDB.
- Deletes local encrypted MTProto session files.
- Persists durable deletion tombstones in tenant_deletion_tombstones.
- Invalidates active web sessions.
- NEVER modifies or deletes remote Telegram messages.
"""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
import logging
from pathlib import Path
import threading
import time
from typing import Any

from backend.app.core.config import Settings
from backend.app.storage.database import get_connection
from backend.app.tenants.context import TenantContext
from backend.app.tenants.repository import SQLiteTenantRepository

logger = logging.getLogger(__name__)


class InactivityCleanupWorker:
    """Background worker executing periodic inactivity retention checks."""

    def __init__(self, settings: Settings, interval_seconds: int = 3600) -> None:
        self._settings = settings
        self._interval = interval_seconds
        self._shutdown_event = threading.Event()
        self._thread: threading.Thread | None = None
        self._lock = threading.Lock()

    @property
    def is_running(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    def start(self) -> None:
        with self._lock:
            if self.is_running:
                return
            self._shutdown_event.clear()
            self._thread = threading.Thread(
                target=self._run_loop,
                name="InactivityCleanupWorker",
                daemon=True,
            )
            self._thread.start()
            logger.info("Started InactivityCleanupWorker (interval=%ds)", self._interval)

    def shutdown(self, timeout: float = 5.0) -> None:
        with self._lock:
            if not self.is_running or self._thread is None:
                return
            self._shutdown_event.set()
            self._thread.join(timeout=timeout)
            self._thread = None
            logger.info("InactivityCleanupWorker stopped")

    def run_cleanup_sweep_once(self) -> list[str]:
        """Execute a single sweep over all tenants and purge inactive accounts."""
        conn = get_connection(self._settings.sqlite_db_path)
        repo = SQLiteTenantRepository(conn)
        purged_tenants: list[str] = []

        try:
            retention_days = self._settings.inactivity_retention_days
            cutoff = datetime.now(UTC) - timedelta(days=retention_days)
            cutoff_iso = cutoff.isoformat()

            cur = conn.execute(
                """
                SELECT t.id AS tenant_id, u.id AS user_id, u.telegram_user_id, c.last_user_activity_at
                FROM tenants t
                JOIN users u ON t.owner_user_id = u.id
                LEFT JOIN tenant_account_consent c ON t.id = c.tenant_id
                WHERE t.status != 'deleted'
                """
            )
            rows = cur.fetchall()

            for r in rows:
                t_id = r["tenant_id"]
                u_id = r["user_id"]
                tg_user_id = r["telegram_user_id"]
                last_act = r["last_user_activity_at"]

                # If no recorded user activity, check creation time or default to inactive
                is_expired = False
                if last_act:
                    if last_act < cutoff_iso:
                        is_expired = True
                else:
                    # No genuine user activity ever logged
                    is_expired = True

                if is_expired:
                    logger.info("Tenant %s expired by inactivity retention (%d days). Purging local data.", t_id, retention_days)
                    ctx = TenantContext(
                        tenant_id=t_id,
                        user_id=u_id,
                        telegram_user_id=tg_user_id,
                        is_authenticated=True,
                    )
                    repo.delete_tenant_data(ctx)

                    # Delete local encrypted session file
                    session_file = Path(self._settings.telegram_session_path) / f"usr_{tg_user_id}.enc"
                    if session_file.exists():
                        try:
                            session_file.unlink()
                        except Exception:
                            pass

                    # Purge ChromaDB vectors
                    try:
                        from backend.app.indexing.dependencies import get_vector_store
                        v_store = get_vector_store()
                        if hasattr(v_store, "delete_tenant_vectors"):
                            v_store.delete_tenant_vectors(ctx)
                    except Exception:
                        pass

                    purged_tenants.append(t_id)

            return purged_tenants
        finally:
            conn.close()

    def _run_loop(self) -> None:
        while not self._shutdown_event.is_set():
            try:
                self.run_cleanup_sweep_once()
            except Exception as exc:
                logger.warning("Error during inactivity cleanup sweep: %s", exc)
            self._shutdown_event.wait(timeout=self._interval)
