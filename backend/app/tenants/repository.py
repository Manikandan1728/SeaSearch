"""
backend/app/tenants/repository.py — Tenant-Scoped SQLite Repositories.

Implements strict tenant-isolated persistence for users, personal tenants,
authorized Telegram chats, synchronized messages, background jobs, and index state.
Every query enforces tenant_id boundaries; foreign key constraints prevent orphan
or cross-tenant references; cascade deletion cleanly purges all tenant data.
"""

from __future__ import annotations

from contextlib import contextmanager
import json
from datetime import UTC, datetime, timedelta
from pathlib import Path
import re
import sqlite3
from typing import Any
import uuid

from backend.app.core.logging import get_logger
from backend.app.storage.database import configure_connection, get_connection
from backend.app.tenants.context import TenantContext, TenantMismatchError
from backend.app.tenants.models import (
    ChatSyncStatus,
    ChatType,
    IndexStatus,
    IndexingOperationType,
    IndexingOutboxEvent,
    IndexingOutboxStatus,
    IndexingStatus,
    MessageIndexState,
    SyncJob,
    SyncJobChat,
    SyncJobStatus,
    TelegramChat,
    TelegramMessage,
    Tenant,
    TenantStatus,
    User,
    UserStatus,
    VectorCleanupObligation,
    VectorCleanupStatus,
    VectorLifecycleRecord,
    VectorLifecycleStatus,
)
from backend.app.tenants.vector_identity import (
    VectorIdentityFactory,
    build_vector_id,
    build_vector_id_v2,
)

logger = get_logger(__name__)


class ActiveSyncJobConflictError(Exception):
    """Raised when an active synchronization job already exists for the tenant."""

    def __init__(self, tenant_id: str, existing_job_id: str | None = None) -> None:
        super().__init__(f"An active synchronization job already exists for tenant {tenant_id}.")
        self.tenant_id = tenant_id
        self.existing_job_id = existing_job_id


TENANT_SCHEMA_DDL = """
-- 1. Internal users
CREATE TABLE IF NOT EXISTS users (
    id TEXT PRIMARY KEY,
    telegram_user_id INTEGER NOT NULL UNIQUE,
    username TEXT,
    display_name TEXT,
    status TEXT NOT NULL,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

-- 2. Personal tenants (1:1 with user in Phase 9A)
CREATE TABLE IF NOT EXISTS tenants (
    id TEXT PRIMARY KEY,
    owner_user_id TEXT NOT NULL UNIQUE REFERENCES users(id) ON DELETE CASCADE,
    status TEXT NOT NULL,
    created_at TEXT NOT NULL
);

-- 3. Tenant-scoped Telegram chats with versioned consent
CREATE TABLE IF NOT EXISTS telegram_chats (
    id TEXT PRIMARY KEY,
    tenant_id TEXT NOT NULL REFERENCES tenants(id) ON DELETE CASCADE,
    telegram_chat_id INTEGER NOT NULL,
    title TEXT NOT NULL,
    chat_type TEXT NOT NULL,
    selected_for_sync INTEGER NOT NULL DEFAULT 0,
    consent_version INTEGER NOT NULL DEFAULT 1,
    consent_granted_at TEXT,
    consent_revoked_at TEXT,
    last_synced_at TEXT,
    status TEXT NOT NULL,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    CONSTRAINT uq_tenant_chat UNIQUE (tenant_id, telegram_chat_id)
);

CREATE INDEX IF NOT EXISTS idx_telegram_chats_tenant ON telegram_chats(tenant_id);

-- 4. Tenant-scoped Telegram messages
CREATE TABLE IF NOT EXISTS telegram_messages (
    id TEXT PRIMARY KEY,
    tenant_id TEXT NOT NULL REFERENCES tenants(id) ON DELETE CASCADE,
    chat_id TEXT NOT NULL REFERENCES telegram_chats(id) ON DELETE CASCADE,
    telegram_message_id INTEGER NOT NULL,
    text TEXT NOT NULL,
    normalized_text TEXT NOT NULL,
    message_date TEXT NOT NULL,
    sender_id INTEGER,
    original_link TEXT,
    content_hash TEXT NOT NULL,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    message_revision INTEGER NOT NULL DEFAULT 1,
    CONSTRAINT uq_tenant_chat_msg UNIQUE (tenant_id, chat_id, telegram_message_id)
);

CREATE INDEX IF NOT EXISTS idx_telegram_messages_tenant ON telegram_messages(tenant_id);
CREATE INDEX IF NOT EXISTS idx_telegram_messages_chat ON telegram_messages(tenant_id, chat_id);

-- 5. Tenant-scoped sync jobs
CREATE TABLE IF NOT EXISTS sync_jobs (
    id TEXT PRIMARY KEY,
    tenant_id TEXT NOT NULL REFERENCES tenants(id) ON DELETE CASCADE,
    status TEXT NOT NULL,
    started_at TEXT NOT NULL,
    finished_at TEXT,
    checkpoint_json TEXT,
    error_code TEXT,
    next_retry_at TEXT,
    retry_count INTEGER NOT NULL DEFAULT 0,
    worker_id TEXT,
    claim_token TEXT,
    claimed_at TEXT,
    selected_chat_count INTEGER NOT NULL DEFAULT 0,
    completed_chat_count INTEGER NOT NULL DEFAULT 0,
    committed_message_count INTEGER NOT NULL DEFAULT 0,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    flood_retry_count INTEGER NOT NULL DEFAULT 0,
    transient_retry_count INTEGER NOT NULL DEFAULT 0,
    first_failure_at TEXT,
    retry_window_expires_at TEXT,
    max_retries INTEGER NOT NULL DEFAULT 5,
    lease_expires_at TEXT,
    last_heartbeat_at TEXT,
    recovery_count INTEGER NOT NULL DEFAULT 0
);

CREATE INDEX IF NOT EXISTS idx_sync_jobs_tenant ON sync_jobs(tenant_id);

-- Enforce at most one active sync job per tenant at the SQLite DB level (CONC-9C-05)
CREATE UNIQUE INDEX IF NOT EXISTS uq_active_sync_job_per_tenant
ON sync_jobs(tenant_id)
WHERE status IN ('pending', 'running', 'waiting_rate_limit', 'waiting_retry', 'cancelling');

-- 6. Tenant-scoped message index state tracking
CREATE TABLE IF NOT EXISTS message_index_state (
    id TEXT PRIMARY KEY,
    tenant_id TEXT NOT NULL REFERENCES tenants(id) ON DELETE CASCADE,
    message_id TEXT NOT NULL REFERENCES telegram_messages(id) ON DELETE CASCADE,
    embedding_model_version TEXT NOT NULL,
    vector_id TEXT,
    keyword_index_status TEXT NOT NULL,
    embedding_status TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    CONSTRAINT uq_tenant_msg_index UNIQUE (tenant_id, message_id)
);

CREATE INDEX IF NOT EXISTS idx_msg_index_state_tenant ON message_index_state(tenant_id);

-- 7. Tenant-scoped job chat assignments capturing authorized consent version snapshots (SEC-9C-01)
CREATE TABLE IF NOT EXISTS sync_job_chats (
    job_id TEXT NOT NULL REFERENCES sync_jobs(id) ON DELETE CASCADE,
    tenant_id TEXT NOT NULL REFERENCES tenants(id) ON DELETE CASCADE,
    chat_id TEXT NOT NULL REFERENCES telegram_chats(id) ON DELETE CASCADE,
    authorized_consent_version INTEGER NOT NULL,
    status TEXT NOT NULL DEFAULT 'pending',
    last_processed_message_id INTEGER NOT NULL DEFAULT 0,
    last_processed_message_date TEXT,
    synced_count INTEGER NOT NULL DEFAULT 0,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    PRIMARY KEY (job_id, chat_id)
);

CREATE INDEX IF NOT EXISTS idx_sync_job_chats_tenant ON sync_job_chats(tenant_id);

-- 8. Transactional indexing outbox for vector embedding and persistent indexing
CREATE TABLE IF NOT EXISTS indexing_outbox (
    id TEXT PRIMARY KEY,
    tenant_id TEXT NOT NULL REFERENCES tenants(id) ON DELETE CASCADE,
    message_id TEXT NOT NULL REFERENCES telegram_messages(id) ON DELETE CASCADE,
    chat_id TEXT NOT NULL,
    target_revision INTEGER NOT NULL DEFAULT 1,
    embedding_profile TEXT NOT NULL,
    operation_type TEXT NOT NULL,
    status TEXT NOT NULL,
    attempt_count INTEGER NOT NULL DEFAULT 0,
    next_retry_at TEXT,
    worker_id TEXT,
    claim_token TEXT,
    lease_expires_at TEXT,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_indexing_outbox_claim ON indexing_outbox(status, next_retry_at);
CREATE INDEX IF NOT EXISTS idx_indexing_outbox_tenant_msg ON indexing_outbox(tenant_id, message_id);

-- 9. Tenant-isolated full-text search (FTS5) for keyword retrieval
CREATE VIRTUAL TABLE IF NOT EXISTS telegram_messages_fts USING fts5(
    message_id UNINDEXED,
    tenant_id UNINDEXED,
    text,
    tokenize = 'porter unicode61'
);

-- 10. Tenant-specific FTS5 corpus registry (ARCH-9D-02)
CREATE TABLE IF NOT EXISTS tenant_fts_registry (
    tenant_id TEXT PRIMARY KEY REFERENCES tenants(id) ON DELETE CASCADE,
    table_name TEXT NOT NULL UNIQUE,
    schema_version INTEGER NOT NULL DEFAULT 1,
    is_ready INTEGER NOT NULL DEFAULT 1,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

-- 11. Durable Vector Publication Lifecycle (CONS-9D-01)
CREATE TABLE IF NOT EXISTS vector_lifecycle (
    allocation_id TEXT PRIMARY KEY,
    vector_id TEXT NOT NULL UNIQUE,
    tenant_id TEXT NOT NULL REFERENCES tenants(id) ON DELETE CASCADE,
    message_id TEXT NOT NULL REFERENCES telegram_messages(id) ON DELETE CASCADE,
    target_revision INTEGER NOT NULL,
    embedding_profile TEXT NOT NULL,
    consent_generation INTEGER NOT NULL DEFAULT 1,
    publication_generation INTEGER NOT NULL DEFAULT 1,
    indexing_event_id TEXT,
    claim_token TEXT,
    worker_id TEXT,
    status TEXT NOT NULL, -- 'allocated', 'writing', 'written', 'published', 'retired'
    created_at TEXT NOT NULL,
    external_written_at TEXT,
    published_at TEXT,
    retired_at TEXT,
    retirement_reason TEXT,
    collection_name TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_vec_lifecycle_lookup ON vector_lifecycle(tenant_id, message_id, status);
CREATE INDEX IF NOT EXISTS idx_vec_lifecycle_claim ON vector_lifecycle(claim_token, status);

-- 12. Durable Vector Cleanup Obligations (CONS-9D-01)
CREATE TABLE IF NOT EXISTS vector_cleanup_obligations (
    id TEXT PRIMARY KEY,
    vector_id TEXT NOT NULL,
    tenant_id TEXT NOT NULL REFERENCES tenants(id) ON DELETE CASCADE,
    collection_name TEXT NOT NULL,
    status TEXT NOT NULL, -- 'pending', 'running', 'waiting_retry', 'completed', 'failed'
    attempt_count INTEGER NOT NULL DEFAULT 0,
    recovery_count INTEGER NOT NULL DEFAULT 0,
    max_attempts INTEGER NOT NULL DEFAULT 5,
    next_retry_at TEXT,
    retry_window_expires_at TEXT,
    claim_token TEXT,
    worker_id TEXT,
    lease_expires_at TEXT,
    last_error TEXT,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    completed_at TEXT
);
CREATE INDEX IF NOT EXISTS idx_vec_cleanup_pending ON vector_cleanup_obligations(status, next_retry_at);

-- 13. Durable Publication High-Water Mark (CONF-9E-02)
CREATE TABLE IF NOT EXISTS message_publication_highwater (
    tenant_id TEXT NOT NULL,
    message_id TEXT NOT NULL,
    highwater_generation INTEGER NOT NULL DEFAULT 0,
    published_vector_id TEXT,
    updated_at TEXT NOT NULL,
    PRIMARY KEY (tenant_id, message_id)
);

-- 14. Tenant Deletion Tombstones (FIND-9E-03)
CREATE TABLE IF NOT EXISTS tenant_deletion_tombstones (
    tenant_id TEXT PRIMARY KEY,
    deleted_at TEXT NOT NULL,
    reason TEXT NOT NULL DEFAULT 'user_request'
);
"""


def _iso_to_dt(iso_str: str | None) -> datetime | None:
    if not iso_str:
        return None
    try:
        return datetime.fromisoformat(iso_str)
    except Exception:
        return None


def _dt_to_iso(dt: datetime | None) -> str | None:
    if dt is None:
        return None
    return dt.isoformat()


class SQLiteTenantRepository:
    """
    Manages tenant-isolated SQLite relational persistence.
    Enforces that all chat, message, sync job, and index mutations/queries
    explicitly require a verified TenantContext.
    """

    def __init__(self, conn: sqlite3.Connection) -> None:
        self._conn = configure_connection(conn)
        self.init_schema()

    def init_schema(self) -> None:
        """Create tenant isolation tables, indexes, and apply additive migrations."""
        with self._conn:
            self._conn.executescript(TENANT_SCHEMA_DDL)
            self._run_additive_migrations()

    def _run_additive_migrations(self) -> None:
        """Safely apply additive column migrations if existing tables lack newer columns."""
        # 1. Check telegram_chats
        cursor = self._conn.execute("PRAGMA table_info(telegram_chats)")
        chat_cols = {row["name"] for row in cursor.fetchall()}
        if "consent_version" not in chat_cols:
            self._conn.execute("ALTER TABLE telegram_chats ADD COLUMN consent_version INTEGER NOT NULL DEFAULT 1")
        if "consent_granted_at" not in chat_cols:
            self._conn.execute("ALTER TABLE telegram_chats ADD COLUMN consent_granted_at TEXT")
        if "consent_revoked_at" not in chat_cols:
            self._conn.execute("ALTER TABLE telegram_chats ADD COLUMN consent_revoked_at TEXT")

        # 2. Check sync_jobs
        cursor = self._conn.execute("PRAGMA table_info(sync_jobs)")
        job_cols = {row["name"] for row in cursor.fetchall()}
        if "next_retry_at" not in job_cols:
            self._conn.execute("ALTER TABLE sync_jobs ADD COLUMN next_retry_at TEXT")
        if "retry_count" not in job_cols:
            self._conn.execute("ALTER TABLE sync_jobs ADD COLUMN retry_count INTEGER NOT NULL DEFAULT 0")
        if "worker_id" not in job_cols:
            self._conn.execute("ALTER TABLE sync_jobs ADD COLUMN worker_id TEXT")
        if "claim_token" not in job_cols:
            self._conn.execute("ALTER TABLE sync_jobs ADD COLUMN claim_token TEXT")
        if "claimed_at" not in job_cols:
            self._conn.execute("ALTER TABLE sync_jobs ADD COLUMN claimed_at TEXT")
        if "selected_chat_count" not in job_cols:
            self._conn.execute("ALTER TABLE sync_jobs ADD COLUMN selected_chat_count INTEGER NOT NULL DEFAULT 0")
        if "completed_chat_count" not in job_cols:
            self._conn.execute("ALTER TABLE sync_jobs ADD COLUMN completed_chat_count INTEGER NOT NULL DEFAULT 0")
        if "committed_message_count" not in job_cols:
            self._conn.execute("ALTER TABLE sync_jobs ADD COLUMN committed_message_count INTEGER NOT NULL DEFAULT 0")
        if "updated_at" not in job_cols:
            self._conn.execute("ALTER TABLE sync_jobs ADD COLUMN updated_at TEXT")
        if "flood_retry_count" not in job_cols:
            self._conn.execute("ALTER TABLE sync_jobs ADD COLUMN flood_retry_count INTEGER NOT NULL DEFAULT 0")
        if "transient_retry_count" not in job_cols:
            self._conn.execute("ALTER TABLE sync_jobs ADD COLUMN transient_retry_count INTEGER NOT NULL DEFAULT 0")
        if "first_failure_at" not in job_cols:
            self._conn.execute("ALTER TABLE sync_jobs ADD COLUMN first_failure_at TEXT")
        if "retry_window_expires_at" not in job_cols:
            self._conn.execute("ALTER TABLE sync_jobs ADD COLUMN retry_window_expires_at TEXT")
        if "max_retries" not in job_cols:
            self._conn.execute("ALTER TABLE sync_jobs ADD COLUMN max_retries INTEGER NOT NULL DEFAULT 5")
        if "lease_expires_at" not in job_cols:
            self._conn.execute("ALTER TABLE sync_jobs ADD COLUMN lease_expires_at TEXT")
        if "last_heartbeat_at" not in job_cols:
            self._conn.execute("ALTER TABLE sync_jobs ADD COLUMN last_heartbeat_at TEXT")
        if "recovery_count" not in job_cols:
            self._conn.execute("ALTER TABLE sync_jobs ADD COLUMN recovery_count INTEGER NOT NULL DEFAULT 0")

        # 3. Check telegram_messages
        cursor = self._conn.execute("PRAGMA table_info(telegram_messages)")
        msg_cols = {row["name"] for row in cursor.fetchall()}
        if "message_revision" not in msg_cols:
            self._conn.execute("ALTER TABLE telegram_messages ADD COLUMN message_revision INTEGER NOT NULL DEFAULT 1")

        # 4. Ensure FTS5 and Outbox exist and backfill existing messages into FTS5
        try:
            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS tenant_fts_registry (
                    tenant_id TEXT PRIMARY KEY REFERENCES tenants(id) ON DELETE CASCADE,
                    table_name TEXT NOT NULL UNIQUE,
                    schema_version INTEGER NOT NULL DEFAULT 1,
                    is_ready INTEGER NOT NULL DEFAULT 1,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                )
                """
            )
            self._conn.execute(
                """
                INSERT INTO telegram_messages_fts (message_id, tenant_id, text)
                SELECT m.id, m.tenant_id, m.text
                FROM telegram_messages m
                WHERE NOT EXISTS (
                    SELECT 1 FROM telegram_messages_fts f WHERE f.message_id = m.id AND f.tenant_id = m.tenant_id
                )
                """
            )
        except Exception:
            pass

        # 5. Check and migrate vector_lifecycle & vector_cleanup_obligations (CONS-9D-01)
        try:
            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS vector_lifecycle (
                    allocation_id TEXT PRIMARY KEY,
                    vector_id TEXT NOT NULL UNIQUE,
                    tenant_id TEXT NOT NULL REFERENCES tenants(id) ON DELETE CASCADE,
                    message_id TEXT NOT NULL REFERENCES telegram_messages(id) ON DELETE CASCADE,
                    target_revision INTEGER NOT NULL,
                    embedding_profile TEXT NOT NULL,
                    consent_generation INTEGER NOT NULL DEFAULT 1,
                    publication_generation INTEGER NOT NULL DEFAULT 1,
                    indexing_event_id TEXT,
                    claim_token TEXT,
                    worker_id TEXT,
                    status TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    external_written_at TEXT,
                    published_at TEXT,
                    retired_at TEXT,
                    retirement_reason TEXT,
                    collection_name TEXT NOT NULL
                )
                """
            )
            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS vector_cleanup_obligations (
                    id TEXT PRIMARY KEY,
                    vector_id TEXT NOT NULL,
                    tenant_id TEXT NOT NULL REFERENCES tenants(id) ON DELETE CASCADE,
                    collection_name TEXT NOT NULL,
                    status TEXT NOT NULL,
                    attempt_count INTEGER NOT NULL DEFAULT 0,
                    recovery_count INTEGER NOT NULL DEFAULT 0,
                    max_attempts INTEGER NOT NULL DEFAULT 5,
                    next_retry_at TEXT,
                    retry_window_expires_at TEXT,
                    claim_token TEXT,
                    worker_id TEXT,
                    lease_expires_at TEXT,
                    last_error TEXT,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    completed_at TEXT
                )
                """
            )
            now_iso = datetime.now(UTC).isoformat()
            self._conn.execute(
                """
                INSERT OR IGNORE INTO vector_lifecycle (
                    allocation_id, vector_id, tenant_id, message_id,
                    target_revision, embedding_profile, consent_generation,
                    publication_generation, status, created_at, published_at, collection_name
                )
                SELECT
                    'alloc_legacy_' || s.id,
                    s.vector_id,
                    s.tenant_id,
                    s.message_id,
                    1,
                    s.embedding_model_version,
                    1,
                    1,
                    'published',
                    s.updated_at,
                    s.updated_at,
                    'tenant_' || REPLACE(REPLACE(s.tenant_id, '-', '_'), ':', '_')
                FROM message_index_state s
                WHERE s.vector_id IS NOT NULL
                  AND s.embedding_status = 'indexed'
                  AND NOT EXISTS (
                      SELECT 1 FROM vector_lifecycle vl WHERE vl.vector_id = s.vector_id
                  )
                """
            )

            # 6. Ensure message_publication_highwater and tenant_deletion_tombstones (CONF-9E-02, FIND-9E-03)
            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS message_publication_highwater (
                    tenant_id TEXT NOT NULL,
                    message_id TEXT NOT NULL,
                    highwater_generation INTEGER NOT NULL DEFAULT 0,
                    published_vector_id TEXT,
                    updated_at TEXT NOT NULL,
                    PRIMARY KEY (tenant_id, message_id)
                )
                """
            )
            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS tenant_deletion_tombstones (
                    tenant_id TEXT PRIMARY KEY,
                    deleted_at TEXT NOT NULL,
                    reason TEXT NOT NULL DEFAULT 'user_request'
                )
                """
            )
            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS tenant_account_consent (
                    tenant_id TEXT PRIMARY KEY,
                    account_wide_granted INTEGER NOT NULL DEFAULT 0,
                    granted_at TEXT,
                    revoked_at TEXT,
                    last_user_activity_at TEXT NOT NULL
                )
                """
            )
            # Add backfill checkpoints columns to sync_job_chats if missing
            try:
                self._conn.execute("ALTER TABLE sync_job_chats ADD COLUMN oldest_processed_message_id INTEGER NOT NULL DEFAULT 0")
            except Exception:
                pass
            try:
                self._conn.execute("ALTER TABLE sync_job_chats ADD COLUMN backfill_completed INTEGER NOT NULL DEFAULT 0")
            except Exception:
                pass
            # Backfill highwater mark from published lifecycle rows
            self._conn.execute(
                """
                INSERT OR IGNORE INTO message_publication_highwater (tenant_id, message_id, highwater_generation, published_vector_id, updated_at)
                SELECT tenant_id, message_id, COALESCE(MAX(publication_generation), 1), vector_id, MAX(created_at)
                FROM vector_lifecycle
                WHERE status = 'published'
                GROUP BY tenant_id, message_id
                """
            )
        except Exception:
            pass

    def _get_or_create_tenant_fts_table(self, tenant_id: str) -> str:
        """
        Return the validated table name of the tenant's isolated FTS5 corpus.
        Creates the registry entry and dedicated FTS5 virtual table if it does not exist.
        Strictly sanitizes and validates the table name to prevent SQL injection (ARCH-9D-02).
        """
        clean_token = re.sub(r"[^a-zA-Z0-9_]", "_", tenant_id)[:32]
        table_name = f"tenant_fts_{clean_token}"
        if not re.match(r"^tenant_fts_[a-zA-Z0-9_]+$", table_name):
            raise ValueError(f"Invalid tenant FTS5 table name: {table_name}")

        now_iso = datetime.now(UTC).isoformat()
        with self._write_transaction():
            cur = self._conn.execute(
                "SELECT table_name FROM tenant_fts_registry WHERE tenant_id = ?",
                (tenant_id,),
            )
            row = cur.fetchone()
            if row:
                return row["table_name"]

            # Create dedicated virtual table for this tenant
            self._conn.execute(
                f"""
                CREATE VIRTUAL TABLE IF NOT EXISTS {table_name} USING fts5(
                    message_id UNINDEXED,
                    text,
                    tokenize = 'porter unicode61'
                )
                """
            )
            self._conn.execute(
                """
                INSERT INTO tenant_fts_registry (tenant_id, table_name, schema_version, is_ready, created_at, updated_at)
                VALUES (?, ?, 1, 1, ?, ?)
                ON CONFLICT(tenant_id) DO UPDATE SET table_name = excluded.table_name, updated_at = excluded.updated_at
                """,
                (tenant_id, table_name, now_iso, now_iso),
            )
            return table_name

    @contextmanager
    def _write_transaction(self):
        """
        Acquire an immediate exclusive write lock (BEGIN IMMEDIATE) in SQLite WAL mode.
        Ensures strict serializability, eliminates hidden commits, and guarantees
        automatic rollback on exception (NEW-DB-9C-03).
        """
        if self._conn.in_transaction:
            self._conn.commit()
        self._conn.execute("BEGIN IMMEDIATE")
        try:
            yield
            self._conn.commit()
        except Exception:
            self._conn.rollback()
            raise

    # ---------------------------------------------------------------------- #
    # User and Tenant Lifecycle
    # ---------------------------------------------------------------------- #

    def get_or_create_user_and_tenant(
        self,
        telegram_user_id: int,
        username: str | None = None,
        display_name: str | None = None,
    ) -> tuple[User, Tenant]:
        """
        Retrieve or atomically create internal User and personal Tenant records
        keyed by the stable numeric Telegram User ID.
        """
        with self._write_transaction():
            cursor = self._conn.execute(
                "SELECT id, telegram_user_id, username, display_name, status, created_at, updated_at "
                "FROM users WHERE telegram_user_id = ?",
                (telegram_user_id,),
            )
            row = cursor.fetchone()
            if row:
                user = User(
                    id=row["id"],
                    telegram_user_id=row["telegram_user_id"],
                    username=row["username"],
                    display_name=row["display_name"],
                    status=UserStatus(row["status"]),
                    created_at=datetime.fromisoformat(row["created_at"]),
                    updated_at=datetime.fromisoformat(row["updated_at"]),
                )
            else:
                user = User.create(
                    telegram_user_id=telegram_user_id,
                    username=username,
                    display_name=display_name,
                )
                self._conn.execute(
                    "INSERT INTO users (id, telegram_user_id, username, display_name, status, created_at, updated_at) "
                    "VALUES (?, ?, ?, ?, ?, ?, ?)",
                    (
                        user.id,
                        user.telegram_user_id,
                        user.username,
                        user.display_name,
                        user.status.value,
                        user.created_at.isoformat(),
                        user.updated_at.isoformat(),
                    ),
                )

            # Retrieve or create personal tenant
            cursor = self._conn.execute(
                "SELECT id, owner_user_id, status, created_at FROM tenants WHERE owner_user_id = ?",
                (user.id,),
            )
            tenant_row = cursor.fetchone()
            if tenant_row:
                tenant = Tenant(
                    id=tenant_row["id"],
                    owner_user_id=tenant_row["owner_user_id"],
                    status=TenantStatus(tenant_row["status"]),
                    created_at=datetime.fromisoformat(tenant_row["created_at"]),
                )
            else:
                tenant = Tenant.create(owner_user_id=user.id)
                self._conn.execute(
                    "INSERT INTO tenants (id, owner_user_id, status, created_at) VALUES (?, ?, ?, ?)",
                    (tenant.id, tenant.owner_user_id, tenant.status.value, tenant.created_at.isoformat()),
                )

        return user, tenant

    def record_user_activity(self, tenant_id: str, now: datetime | None = None) -> None:
        """Update last_user_activity_at timestamp for genuine user interactions."""
        current_time = now or datetime.now(UTC)
        now_iso = current_time.isoformat()
        with self._write_transaction():
            self._conn.execute(
                """
                INSERT INTO tenant_account_consent (tenant_id, account_wide_granted, last_user_activity_at)
                VALUES (?, 0, ?)
                ON CONFLICT(tenant_id) DO UPDATE SET last_user_activity_at = excluded.last_user_activity_at
                """,
                (tenant_id, now_iso),
            )

    def get_account_consent(self, tenant_id: str) -> dict[str, Any]:
        """Retrieve account-wide consent status and activity timestamps."""
        cur = self._conn.execute(
            "SELECT account_wide_granted, granted_at, revoked_at, last_user_activity_at FROM tenant_account_consent WHERE tenant_id = ?",
            (tenant_id,),
        )
        row = cur.fetchone()
        if not row:
            return {
                "account_wide_granted": False,
                "granted_at": None,
                "revoked_at": None,
                "last_user_activity_at": None,
            }
        return {
            "account_wide_granted": bool(row["account_wide_granted"]),
            "granted_at": row["granted_at"],
            "revoked_at": row["revoked_at"],
            "last_user_activity_at": row["last_user_activity_at"],
        }

    def set_account_consent(self, tenant_id: str, granted: bool, now: datetime | None = None) -> None:
        """Explicitly grant or revoke account-wide consent for message indexing."""
        current_time = now or datetime.now(UTC)
        now_iso = current_time.isoformat()
        with self._write_transaction():
            if granted:
                self._conn.execute(
                    """
                    INSERT INTO tenant_account_consent (tenant_id, account_wide_granted, granted_at, revoked_at, last_user_activity_at)
                    VALUES (?, 1, ?, NULL, ?)
                    ON CONFLICT(tenant_id) DO UPDATE SET account_wide_granted = 1, granted_at = excluded.granted_at, revoked_at = NULL, last_user_activity_at = excluded.last_user_activity_at
                    """,
                    (tenant_id, now_iso, now_iso),
                )
            else:
                self._conn.execute(
                    """
                    INSERT INTO tenant_account_consent (tenant_id, account_wide_granted, granted_at, revoked_at, last_user_activity_at)
                    VALUES (?, 0, NULL, ?, ?)
                    ON CONFLICT(tenant_id) DO UPDATE SET account_wide_granted = 0, revoked_at = excluded.revoked_at, last_user_activity_at = excluded.last_user_activity_at
                    """,
                    (tenant_id, now_iso, now_iso),
                )

    def get_tenant_by_user_id(self, user_id: str) -> Tenant | None:
        """Lookup personal tenant by internal user UUID."""
        cursor = self._conn.execute(
            "SELECT id, owner_user_id, status, created_at FROM tenants WHERE owner_user_id = ?",
            (user_id,),
        )
        row = cursor.fetchone()
        if not row:
            return None
        return Tenant(
            id=row["id"],
            owner_user_id=row["owner_user_id"],
            status=TenantStatus(row["status"]),
            created_at=datetime.fromisoformat(row["created_at"]),
        )

    # ---------------------------------------------------------------------- #
    # Tenant-Scoped Chat Management
    # ---------------------------------------------------------------------- #

    def upsert_chat(self, context: TenantContext, chat: TelegramChat) -> TelegramChat:
        """Upsert a TelegramChat within the authenticated tenant boundary with versioned consent."""
        context.assert_ownership(chat.tenant_id)
        with self._conn:
            self._conn.execute(
                """
                INSERT INTO telegram_chats (
                    id, tenant_id, telegram_chat_id, title, chat_type,
                    selected_for_sync, consent_version, consent_granted_at, consent_revoked_at,
                    last_synced_at, status, created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(tenant_id, telegram_chat_id) DO UPDATE SET
                    title = excluded.title,
                    chat_type = excluded.chat_type,
                    selected_for_sync = excluded.selected_for_sync,
                    consent_version = CASE
                        WHEN telegram_chats.selected_for_sync != excluded.selected_for_sync
                        THEN telegram_chats.consent_version + 1
                        ELSE telegram_chats.consent_version
                    END,
                    consent_granted_at = CASE
                        WHEN excluded.selected_for_sync = 1 AND telegram_chats.selected_for_sync != 1
                        THEN excluded.updated_at
                        ELSE telegram_chats.consent_granted_at
                    END,
                    consent_revoked_at = CASE
                        WHEN excluded.selected_for_sync = 0 AND telegram_chats.selected_for_sync != 0
                        THEN excluded.updated_at
                        ELSE telegram_chats.consent_revoked_at
                    END,
                    last_synced_at = excluded.last_synced_at,
                    status = excluded.status,
                    updated_at = excluded.updated_at
                """,
                (
                    chat.id,
                    context.tenant_id,
                    chat.telegram_chat_id,
                    chat.title,
                    chat.chat_type.value,
                    1 if chat.selected_for_sync else 0,
                    chat.consent_version,
                    _dt_to_iso(chat.consent_granted_at),
                    _dt_to_iso(chat.consent_revoked_at),
                    _dt_to_iso(chat.last_synced_at),
                    chat.status.value,
                    chat.created_at.isoformat(),
                    datetime.now(UTC).isoformat(),
                ),
            )
        return self.get_chat(context, chat.id) or chat

    def _row_to_telegram_chat(self, row: sqlite3.Row) -> TelegramChat:
        cols = row.keys()
        return TelegramChat(
            id=row["id"],
            tenant_id=row["tenant_id"],
            telegram_chat_id=row["telegram_chat_id"],
            title=row["title"],
            chat_type=ChatType(row["chat_type"]),
            selected_for_sync=bool(row["selected_for_sync"]),
            last_synced_at=_iso_to_dt(row["last_synced_at"]),
            status=ChatSyncStatus(row["status"]),
            created_at=datetime.fromisoformat(row["created_at"]),
            updated_at=datetime.fromisoformat(row["updated_at"]),
            consent_version=row["consent_version"] if "consent_version" in cols else 1,
            consent_granted_at=_iso_to_dt(row["consent_granted_at"]) if "consent_granted_at" in cols else None,
            consent_revoked_at=_iso_to_dt(row["consent_revoked_at"]) if "consent_revoked_at" in cols else None,
        )

    def list_chats(self, context: TenantContext, selected_only: bool = False) -> list[TelegramChat]:
        """List Telegram chats owned by the authenticated tenant."""
        sql = "SELECT * FROM telegram_chats WHERE tenant_id = ?"
        params: list[Any] = [context.tenant_id]
        if selected_only:
            sql += " AND selected_for_sync = 1"
        sql += " ORDER BY title ASC"

        cursor = self._conn.execute(sql, params)
        return [self._row_to_telegram_chat(row) for row in cursor.fetchall()]

    def set_chat_selection(
        self,
        context: TenantContext,
        chat_ids: list[str],
        selected: bool,
    ) -> int:
        """
        Update selected_for_sync status for chats owned by the tenant.
        Increments consent_version monotonically when selection state actually changes (idempotent).
        """
        if not chat_ids:
            return 0
        now_iso = datetime.now(UTC).isoformat()
        new_val = 1 if selected else 0
        placeholders = ",".join("?" for _ in chat_ids)
        with self._write_transaction():
            cursor = self._conn.execute(
                f"""
                UPDATE telegram_chats
                SET selected_for_sync = ?,
                    consent_version = consent_version + 1,
                    consent_granted_at = CASE WHEN ? = 1 THEN ? ELSE consent_granted_at END,
                    consent_revoked_at = CASE WHEN ? = 0 THEN ? ELSE NULL END,
                    updated_at = ?
                WHERE tenant_id = ? AND id IN ({placeholders}) AND selected_for_sync != ?
                """,
                [new_val, new_val, now_iso, new_val, now_iso, now_iso, context.tenant_id, *chat_ids, new_val],
            )
            updated_count = cursor.rowcount
            if not selected and updated_count > 0:
                # Consent revoked: retire vector identities for messages in these chats
                msg_cur = self._conn.execute(
                    f"SELECT id FROM telegram_messages WHERE tenant_id = ? AND chat_id IN ({placeholders})",
                    [context.tenant_id, *chat_ids],
                )
                msg_ids = [r["id"] for r in msg_cur.fetchall()]
                if msg_ids:
                    self._retire_vector_identities_locked(context.tenant_id, msg_ids, reason="consent_revoked", now_iso=now_iso)
            return updated_count

    def get_chat(self, context: TenantContext, chat_id: str) -> TelegramChat | None:
        """Retrieve a specific chat owned by the tenant by internal UUID."""
        cursor = self._conn.execute(
            "SELECT * FROM telegram_chats WHERE id = ? AND tenant_id = ?",
            (chat_id, context.tenant_id),
        )
        row = cursor.fetchone()
        if not row:
            return None
        return self._row_to_telegram_chat(row)

    def get_chat_by_telegram_id(self, context: TenantContext, telegram_chat_id: int) -> TelegramChat | None:
        """Retrieve a specific chat owned by the tenant by Telegram numeric chat ID."""
        cursor = self._conn.execute(
            "SELECT * FROM telegram_chats WHERE telegram_chat_id = ? AND tenant_id = ?",
            (telegram_chat_id, context.tenant_id),
        )
        row = cursor.fetchone()
        if not row:
            return None
        return self._row_to_telegram_chat(row)

    # ---------------------------------------------------------------------- #
    # Tenant-Scoped Message Management
    # ---------------------------------------------------------------------- #

    def _row_to_telegram_message(self, row: sqlite3.Row) -> TelegramMessage:
        keys = row.keys()
        return TelegramMessage(
            id=row["id"],
            tenant_id=row["tenant_id"],
            chat_id=row["chat_id"],
            telegram_message_id=row["telegram_message_id"],
            text=row["text"],
            normalized_text=row["normalized_text"],
            message_date=datetime.fromisoformat(row["message_date"]),
            sender_id=row["sender_id"],
            original_link=row["original_link"],
            content_hash=row["content_hash"],
            created_at=datetime.fromisoformat(row["created_at"]),
            updated_at=datetime.fromisoformat(row["updated_at"]),
            message_revision=row["message_revision"] if "message_revision" in keys else 1,
        )

    def upsert_messages(
        self,
        context: TenantContext,
        messages: list[TelegramMessage],
    ) -> int:
        """Batch upsert messages scoped strictly to the authenticated tenant."""
        if not messages:
            return 0

        for msg in messages:
            context.assert_ownership(msg.tenant_id)

        now_iso = datetime.now(UTC).isoformat()
        rows = [
            (
                m.id,
                context.tenant_id,
                m.chat_id,
                m.telegram_message_id,
                m.text,
                m.normalized_text,
                m.message_date.isoformat(),
                m.sender_id,
                m.original_link,
                m.content_hash,
                m.created_at.isoformat(),
                now_iso,
                1,
            )
            for m in messages
        ]

        with self._write_transaction():
            cursor = self._conn.executemany(
                """
                INSERT INTO telegram_messages (
                    id, tenant_id, chat_id, telegram_message_id,
                    text, normalized_text, message_date, sender_id,
                    original_link, content_hash, created_at, updated_at, message_revision
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(tenant_id, chat_id, telegram_message_id) DO UPDATE SET
                    text = excluded.text,
                    normalized_text = excluded.normalized_text,
                    message_date = excluded.message_date,
                    sender_id = excluded.sender_id,
                    original_link = excluded.original_link,
                    content_hash = excluded.content_hash,
                    updated_at = excluded.updated_at,
                    message_revision = telegram_messages.message_revision + 1
                """,
                rows,
            )

            # Synchronize FTS5 and Outbox atomically
            msg_ids_placeholders = ",".join("?" for _ in messages)
            cur = self._conn.execute(
                f"""
                SELECT id, chat_id, message_revision, text
                FROM telegram_messages
                WHERE tenant_id = ? AND telegram_message_id IN ({msg_ids_placeholders})
                """,
                [context.tenant_id, *[m.telegram_message_id for m in messages]],
            )
            persisted = cur.fetchall()
            fts_rows = []
            outbox_rows = []
            for p in persisted:
                p_id = p["id"]
                p_rev = p["message_revision"]
                p_text = p["text"]
                p_chat_id = p["chat_id"]

                # Synchronize tenant-isolated FTS5 and Outbox atomically (ARCH-9D-02)
                tenant_fts_table = self._get_or_create_tenant_fts_table(context.tenant_id)
                self._conn.execute(
                    f"DELETE FROM {tenant_fts_table} WHERE message_id = ?",
                    (p_id,),
                )
                self._conn.execute(
                    "DELETE FROM telegram_messages_fts WHERE message_id = ? AND tenant_id = ?",
                    (p_id, context.tenant_id),
                )
                fts_rows.append((p_id, context.tenant_id, p_text))

                self._conn.execute(
                    """
                    UPDATE indexing_outbox
                    SET status = 'superseded', updated_at = ?
                    WHERE tenant_id = ? AND message_id = ? AND status IN ('pending', 'running')
                    """,
                    (now_iso, context.tenant_id, p_id),
                )
                from backend.app.core.config import get_settings
                _prof = get_settings().embedding_provider
                outbox_rows.append((
                    str(uuid.uuid4()),
                    context.tenant_id,
                    p_id,
                    p_chat_id,
                    p_rev,
                    _prof,
                    "upsert_vector",
                    "pending",
                    0,
                    now_iso,
                    now_iso,
                ))

            if fts_rows:
                # Insert into tenant-isolated FTS5 virtual table (ARCH-9D-02)
                self._conn.executemany(
                    f"INSERT INTO {tenant_fts_table} (message_id, text) VALUES (?, ?)",
                    [(p[0], p[2]) for p in fts_rows],
                )
                self._conn.executemany(
                    "INSERT INTO telegram_messages_fts (message_id, tenant_id, text) VALUES (?, ?, ?)",
                    fts_rows,
                )
            if outbox_rows:
                self._conn.executemany(
                    """
                    INSERT INTO indexing_outbox (
                        id, tenant_id, message_id, chat_id, target_revision,
                        embedding_profile, operation_type, status, attempt_count,
                        created_at, updated_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    outbox_rows,
                )

            return cursor.rowcount

    def get_message(
        self,
        context: TenantContext,
        message_id: str,
    ) -> TelegramMessage | None:
        """Retrieve a single message, strictly verifying tenant ownership."""
        cursor = self._conn.execute(
            "SELECT * FROM telegram_messages WHERE id = ? AND tenant_id = ?",
            (message_id, context.tenant_id),
        )
        row = cursor.fetchone()
        if not row:
            return None
        return self._row_to_telegram_message(row)

    def list_messages(
        self,
        context: TenantContext,
        chat_id: str | None = None,
        limit: int = 50,
        offset: int = 0,
    ) -> list[TelegramMessage]:
        """List messages strictly filtered to the authenticated tenant."""
        sql = "SELECT * FROM telegram_messages WHERE tenant_id = ?"
        params: list[Any] = [context.tenant_id]

        if chat_id:
            sql += " AND chat_id = ?"
            params.append(chat_id)

        sql += " ORDER BY message_date DESC LIMIT ? OFFSET ?"
        params.extend([limit, offset])

        cursor = self._conn.execute(sql, params)
        return [self._row_to_telegram_message(r) for r in cursor.fetchall()]

    def delete_messages(
        self,
        context: TenantContext,
        message_ids: list[str],
    ) -> int:
        """Delete specific messages belonging to the tenant."""
        if not message_ids:
            return 0
        placeholders = ",".join("?" for _ in message_ids)
        now_iso = datetime.now(UTC).isoformat()
        with self._write_transaction():
            # 1. Clean up FTS5 (both shared legacy and tenant-isolated)
            self._conn.execute(
                f"DELETE FROM telegram_messages_fts WHERE tenant_id = ? AND message_id IN ({placeholders})",
                [context.tenant_id, *message_ids],
            )
            tenant_fts_table = self._get_or_create_tenant_fts_table(context.tenant_id)
            self._conn.execute(
                f"DELETE FROM {tenant_fts_table} WHERE message_id IN ({placeholders})",
                message_ids,
            )
            # 2. Mark pending/running outbox events superseded
            self._conn.execute(
                f"""
                UPDATE indexing_outbox
                SET status = 'superseded', updated_at = ?
                WHERE tenant_id = ? AND message_id IN ({placeholders}) AND status IN ('pending', 'running')
                """,
                [now_iso, context.tenant_id, *message_ids],
            )
            # 3. Clean up message_index_state and retire vector identities
            self._retire_vector_identities_locked(context.tenant_id, message_ids, reason="message_deleted", now_iso=now_iso)
            self._conn.execute(
                f"DELETE FROM message_index_state WHERE tenant_id = ? AND message_id IN ({placeholders})",
                [context.tenant_id, *message_ids],
            )
            # 4. Delete messages
            cursor = self._conn.execute(
                f"DELETE FROM telegram_messages WHERE tenant_id = ? AND id IN ({placeholders})",
                [context.tenant_id, *message_ids],
            )
            return cursor.rowcount

    def count_messages(self, context: TenantContext, chat_id: str | None = None) -> int:
        """Count total messages belonging strictly to the tenant, optionally for a chat."""
        sql = "SELECT COUNT(*) FROM telegram_messages WHERE tenant_id = ?"
        params: list[Any] = [context.tenant_id]
        if chat_id:
            sql += " AND chat_id = ?"
            params.append(chat_id)
        cursor = self._conn.execute(sql, params)
        row = cursor.fetchone()
        return row[0] if row else 0

    # ---------------------------------------------------------------------- #
    # Tenant-Scoped Sync Jobs
    # ---------------------------------------------------------------------- #

    def _row_to_sync_job(self, row: sqlite3.Row) -> SyncJob:
        cols = row.keys()
        return SyncJob(
            id=row["id"],
            tenant_id=row["tenant_id"],
            status=SyncJobStatus(row["status"]),
            started_at=datetime.fromisoformat(row["started_at"]),
            finished_at=_iso_to_dt(row["finished_at"]),
            checkpoint_json=row["checkpoint_json"],
            error_code=row["error_code"],
            created_at=datetime.fromisoformat(row["created_at"]),
            next_retry_at=_iso_to_dt(row["next_retry_at"]) if "next_retry_at" in cols else None,
            retry_count=row["retry_count"] if "retry_count" in cols else 0,
            worker_id=row["worker_id"] if "worker_id" in cols else None,
            claim_token=row["claim_token"] if "claim_token" in cols else None,
            claimed_at=_iso_to_dt(row["claimed_at"]) if "claimed_at" in cols else None,
            selected_chat_count=row["selected_chat_count"] if "selected_chat_count" in cols else 0,
            completed_chat_count=row["completed_chat_count"] if "completed_chat_count" in cols else 0,
            committed_message_count=row["committed_message_count"] if "committed_message_count" in cols else 0,
            updated_at=_iso_to_dt(row["updated_at"]) if "updated_at" in cols else None,
            flood_retry_count=row["flood_retry_count"] if "flood_retry_count" in cols else 0,
            transient_retry_count=row["transient_retry_count"] if "transient_retry_count" in cols else 0,
            first_failure_at=_iso_to_dt(row["first_failure_at"]) if "first_failure_at" in cols else None,
            retry_window_expires_at=_iso_to_dt(row["retry_window_expires_at"]) if "retry_window_expires_at" in cols else None,
            max_retries=row["max_retries"] if "max_retries" in cols else 5,
            lease_expires_at=_iso_to_dt(row["lease_expires_at"]) if "lease_expires_at" in cols else None,
            last_heartbeat_at=_iso_to_dt(row["last_heartbeat_at"]) if "last_heartbeat_at" in cols else None,
            recovery_count=row["recovery_count"] if "recovery_count" in cols else 0,
        )

    def create_sync_job(
        self,
        context: TenantContext,
        checkpoint_json: str | None = None,
    ) -> SyncJob:
        """Create a new sync job record for the tenant, checking active uniqueness."""
        return self.create_sync_job_with_chats(context, chat_ids=[], checkpoint_json=checkpoint_json)

    def create_sync_job_with_chats(
        self,
        context: TenantContext,
        chat_ids: list[str] | None = None,
        checkpoint_json: str | None = None,
    ) -> SyncJob:
        """
        Atomically create a persistent PENDING sync job and snapshot authorized consent versions.
        Enforces at most one active job per tenant via SQLite constraint (CONC-9C-05).
        """
        # If chat_ids not explicitly provided, snapshot all currently selected chats
        if chat_ids is None or len(chat_ids) == 0:
            cursor = self._conn.execute(
                "SELECT id FROM telegram_chats WHERE tenant_id = ? AND selected_for_sync = 1",
                (context.tenant_id,),
            )
            target_chat_ids = [row["id"] for row in cursor.fetchall()]
        else:
            target_chat_ids = list(chat_ids)

        now = datetime.now(UTC)
        now_iso = now.isoformat()
        job = SyncJob.create(
            tenant_id=context.tenant_id,
            checkpoint_json=checkpoint_json,
            selected_chat_count=len(target_chat_ids),
        )
        try:
            with self._write_transaction():
                # 1. Insert sync_jobs row (raises sqlite3.IntegrityError if active job already exists)
                self._conn.execute(
                    """
                    INSERT INTO sync_jobs (
                        id, tenant_id, status, started_at, finished_at, checkpoint_json,
                        error_code, next_retry_at, retry_count, worker_id, claim_token,
                        claimed_at, selected_chat_count, completed_chat_count,
                        committed_message_count, created_at, updated_at,
                        flood_retry_count, transient_retry_count, first_failure_at,
                        retry_window_expires_at, max_retries, lease_expires_at,
                        last_heartbeat_at, recovery_count
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        job.id,
                        context.tenant_id,
                        job.status.value,
                        job.started_at.isoformat(),
                        _dt_to_iso(job.finished_at),
                        job.checkpoint_json,
                        job.error_code,
                        _dt_to_iso(job.next_retry_at),
                        job.retry_count,
                        job.worker_id,
                        job.claim_token,
                        _dt_to_iso(job.claimed_at),
                        len(target_chat_ids),
                        0,
                        0,
                        job.created_at.isoformat(),
                        now_iso,
                        job.flood_retry_count,
                        job.transient_retry_count,
                        _dt_to_iso(job.first_failure_at),
                        _dt_to_iso(job.retry_window_expires_at),
                        job.max_retries,
                        _dt_to_iso(job.lease_expires_at),
                        _dt_to_iso(job.last_heartbeat_at),
                        job.recovery_count,
                    ),
                )

                # 2. Snapshot authorized consent versions for each chat (SEC-9C-01)
                for cid in target_chat_ids:
                    cursor = self._conn.execute(
                        "SELECT consent_version, selected_for_sync FROM telegram_chats WHERE id = ? AND tenant_id = ?",
                        (cid, context.tenant_id),
                    )
                    row = cursor.fetchone()
                    if not row or not row["selected_for_sync"]:
                        continue
                    c_version = row["consent_version"]
                    initial_msg_id = 0
                    initial_synced = 0
                    if checkpoint_json:
                        try:
                            cp_data = json.loads(checkpoint_json)
                            c_cp = cp_data.get("chats", {}).get(cid, {})
                            initial_msg_id = c_cp.get("last_processed_message_id", 0)
                            initial_synced = c_cp.get("synced_count", 0)
                        except Exception:
                            pass

                    self._conn.execute(
                        """
                        INSERT INTO sync_job_chats (
                            job_id, tenant_id, chat_id, authorized_consent_version,
                            status, last_processed_message_id, synced_count, created_at, updated_at
                        ) VALUES (?, ?, ?, ?, 'pending', ?, ?, ?, ?)
                        """,
                        (job.id, context.tenant_id, cid, c_version, initial_msg_id, initial_synced, now_iso, now_iso),
                    )

        except sqlite3.IntegrityError as exc:
            # Active job conflict
            active = self.get_active_job(context)
            raise ActiveSyncJobConflictError(
                tenant_id=context.tenant_id,
                existing_job_id=active.id if active else None,
            ) from exc

        return self.get_sync_job(context, job.id) or job

    def get_sync_job(self, context: TenantContext, job_id: str) -> SyncJob | None:
        """Retrieve a sync job record, ensuring it belongs to the tenant."""
        cursor = self._conn.execute(
            "SELECT * FROM sync_jobs WHERE id = ? AND tenant_id = ?",
            (job_id, context.tenant_id),
        )
        row = cursor.fetchone()
        if not row:
            return None
        return self._row_to_sync_job(row)

    def get_sync_job_by_id(self, job_id: str) -> SyncJob | None:
        """Retrieve a sync job record by ID across tenants (for background worker)."""
        cursor = self._conn.execute("SELECT * FROM sync_jobs WHERE id = ?", (job_id,))
        row = cursor.fetchone()
        if not row:
            return None
        return self._row_to_sync_job(row)

    def get_active_job(self, context: TenantContext) -> SyncJob | None:
        """Return the currently active sync job for the tenant, if any."""
        cursor = self._conn.execute(
            """
            SELECT * FROM sync_jobs
            WHERE tenant_id = ?
              AND status IN ('pending', 'running', 'waiting_rate_limit', 'waiting_retry', 'cancelling')
            LIMIT 1
            """,
            (context.tenant_id,),
        )
        row = cursor.fetchone()
        if not row:
            return None
        return self._row_to_sync_job(row)

    def list_sync_jobs(self, context: TenantContext, limit: int = 20) -> list[SyncJob]:
        """List sync jobs strictly for the authenticated tenant."""
        cursor = self._conn.execute(
            "SELECT * FROM sync_jobs WHERE tenant_id = ? ORDER BY started_at DESC LIMIT ?",
            (context.tenant_id, limit),
        )
        return [self._row_to_sync_job(row) for row in cursor.fetchall()]

    def update_sync_job(
        self,
        context: TenantContext,
        job_id: str,
        status: SyncJobStatus,
        checkpoint_json: str | None = None,
        error_code: str | None = None,
        finished_at: datetime | None = None,
    ) -> SyncJob | None:
        """Update status, checkpoint, and completion for a tenant's sync job."""
        now_iso = datetime.now(UTC).isoformat()
        with self._write_transaction():
            cursor = self._conn.execute(
                """
                UPDATE sync_jobs
                SET status = ?,
                    checkpoint_json = COALESCE(?, checkpoint_json),
                    error_code = COALESCE(?, error_code),
                    finished_at = COALESCE(?, finished_at),
                    updated_at = ?
                WHERE id = ? AND tenant_id = ?
                """,
                (
                    status.value,
                    checkpoint_json,
                    error_code,
                    _dt_to_iso(finished_at),
                    now_iso,
                    job_id,
                    context.tenant_id,
                ),
            )
            if cursor.rowcount == 0:
                return None
        return self.get_sync_job(context, job_id)

    def claim_next_eligible_job(
        self,
        worker_id: str,
        claim_token: str,
        now: datetime,
        lease_duration_seconds: float = 60.0,
    ) -> SyncJob | None:
        """
        Atomically find and claim an eligible job (pending or waiting_rate_limit / waiting_retry where next_retry_at <= now).
        Acquires persistent worker lease with bounded lease_duration_seconds (CONC-9C-05, REL-9C-04, NEW-ARCH-9C-02).
        Guarantees that two workers cannot claim the same job.
        """
        now_iso = now.isoformat()
        lease_expires_iso = (now + timedelta(seconds=lease_duration_seconds)).isoformat()
        with self._write_transaction():
            cursor = self._conn.execute(
                """
                SELECT id FROM sync_jobs
                WHERE status = 'pending'
                   OR (status IN ('waiting_rate_limit', 'waiting_retry') AND next_retry_at IS NOT NULL AND next_retry_at <= ?)
                ORDER BY started_at ASC
                LIMIT 1
                """,
                (now_iso,),
            )
            row = cursor.fetchone()
            if not row:
                return None

            job_id = row["id"]
            claim_cursor = self._conn.execute(
                """
                UPDATE sync_jobs
                SET status = 'running',
                    worker_id = ?,
                    claim_token = ?,
                    claimed_at = ?,
                    last_heartbeat_at = ?,
                    lease_expires_at = ?,
                    updated_at = ?
                WHERE id = ? AND (
                    status = 'pending'
                    OR (status IN ('waiting_rate_limit', 'waiting_retry') AND next_retry_at IS NOT NULL AND next_retry_at <= ?)
                )
                """,
                (worker_id, claim_token, now_iso, now_iso, lease_expires_iso, now_iso, job_id, now_iso),
            )
            if claim_cursor.rowcount == 0:
                return None

        return self.get_sync_job_by_id(job_id)

    def renew_worker_lease(
        self,
        job_id: str,
        worker_id: str,
        claim_token: str,
        now: datetime,
        lease_duration_seconds: float = 60.0,
    ) -> bool:
        """
        Renew an active job lease and refresh last_heartbeat_at (NEW-ARCH-9C-02).
        Fails if claim_token is stale or job is no longer running.
        """
        now_iso = now.isoformat()
        lease_expires_iso = (now + timedelta(seconds=lease_duration_seconds)).isoformat()
        with self._write_transaction():
            cursor = self._conn.execute(
                """
                UPDATE sync_jobs
                SET last_heartbeat_at = ?,
                    lease_expires_at = ?,
                    updated_at = ?
                WHERE id = ? AND worker_id = ? AND claim_token = ? AND status = 'running'
                """,
                (now_iso, lease_expires_iso, now_iso, job_id, worker_id, claim_token),
            )
            return cursor.rowcount > 0

    def recover_abandoned_jobs(
        self,
        now: datetime,
        max_recoveries: int = 3,
    ) -> list[str]:
        """
        Detect and atomically recover or fail abandoned RUNNING jobs whose worker lease expired (NEW-ARCH-9C-02).
        If recovery_count >= max_recoveries, transition to terminal FAILED (SYNC_RECOVERY_EXHAUSTED).
        Otherwise, increment recovery_count and transition to 'pending' to allow re-claiming.
        Returns list of recovered job IDs.
        """
        now_iso = now.isoformat()
        recovered_ids: list[str] = []
        with self._write_transaction():
            cursor = self._conn.execute(
                """
                SELECT id, recovery_count FROM sync_jobs
                WHERE status = 'running'
                  AND lease_expires_at IS NOT NULL
                  AND lease_expires_at <= ?
                """,
                (now_iso,),
            )
            abandoned = cursor.fetchall()
            for row in abandoned:
                job_id = row["id"]
                current_recoveries = row["recovery_count"]
                if current_recoveries >= max_recoveries:
                    self._conn.execute(
                        """
                        UPDATE sync_jobs
                        SET status = 'failed',
                            finished_at = ?,
                            error_code = 'SYNC_RECOVERY_EXHAUSTED',
                            worker_id = NULL,
                            claim_token = NULL,
                            lease_expires_at = NULL,
                            updated_at = ?
                        WHERE id = ? AND status = 'running'
                        """,
                        (now_iso, now_iso, job_id),
                    )
                    logger.warning("Job %s exceeded max crash recoveries (%d); marked FAILED", job_id, max_recoveries)
                else:
                    self._conn.execute(
                        """
                        UPDATE sync_jobs
                        SET status = 'pending',
                            recovery_count = recovery_count + 1,
                            worker_id = NULL,
                            claim_token = NULL,
                            lease_expires_at = NULL,
                            updated_at = ?
                        WHERE id = ? AND status = 'running'
                        """,
                        (now_iso, job_id),
                    )
                    logger.info("Recovered abandoned job %s (recovery attempt %d/%d)", job_id, current_recoveries + 1, max_recoveries)
                recovered_ids.append(job_id)
        return recovered_ids

    def get_sync_job_chats(self, job_id: str) -> list[SyncJobChat]:
        """Retrieve assigned chats and authorized consent snapshots for a job."""
        cursor = self._conn.execute(
            "SELECT * FROM sync_job_chats WHERE job_id = ? ORDER BY created_at ASC",
            (job_id,),
        )
        results: list[SyncJobChat] = []
        for row in cursor.fetchall():
            results.append(
                SyncJobChat(
                    job_id=row["job_id"],
                    tenant_id=row["tenant_id"],
                    chat_id=row["chat_id"],
                    authorized_consent_version=row["authorized_consent_version"],
                    status=row["status"],
                    last_processed_message_id=row["last_processed_message_id"],
                    last_processed_message_date=_iso_to_dt(row["last_processed_message_date"]),
                    synced_count=row["synced_count"],
                    created_at=datetime.fromisoformat(row["created_at"]),
                    updated_at=datetime.fromisoformat(row["updated_at"]),
                )
            )
        return results

    def commit_authorized_batch(
        self,
        context: TenantContext,
        job_id: str,
        worker_claim_token: str,
        chat_id: str,
        authorized_consent_version: int,
        messages: list[TelegramMessage],
        next_message_id: int,
        next_message_date: datetime | None,
        is_chat_completed: bool,
    ) -> tuple[bool, str]:
        """
        Atomically validate consent, verify worker claim, upsert messages, and advance checkpoint.
        Runs under a single write transaction (BEGIN IMMEDIATE serialization) (SEC-9C-01, REL-9C-03).
        If consent was revoked or version changed, aborts message writes and marks chat revoked.
        """
        for m in messages:
            context.assert_ownership(m.tenant_id)

        now_iso = datetime.now(UTC).isoformat()
        with self._write_transaction():
            # 1. Verify job claim ownership and cancellation state
            cursor = self._conn.execute(
                "SELECT status, claim_token, checkpoint_json FROM sync_jobs WHERE id = ? AND tenant_id = ?",
                (job_id, context.tenant_id),
            )
            job_row = cursor.fetchone()
            if not job_row:
                return False, "job_not_found"

            current_status = job_row["status"]
            if current_status in (SyncJobStatus.CANCELLED.value, SyncJobStatus.CANCELLING.value):
                return False, "job_cancelled"

            if job_row["claim_token"] != worker_claim_token:
                return False, "stale_claim_token"

            # 2. Transactionally verify consent on the chat (SEC-9C-01)
            cursor = self._conn.execute(
                "SELECT selected_for_sync, consent_version FROM telegram_chats WHERE id = ? AND tenant_id = ?",
                (chat_id, context.tenant_id),
            )
            chat_row = cursor.fetchone()
            if not chat_row:
                return False, "chat_not_found"

            if not chat_row["selected_for_sync"] or chat_row["consent_version"] != authorized_consent_version:
                # Consent was revoked or re-authorized with newer version: reject writes!
                self._conn.execute(
                    """
                    UPDATE sync_job_chats
                    SET status = 'revoked', updated_at = ?
                    WHERE job_id = ? AND chat_id = ?
                    """,
                    (now_iso, job_id, chat_id),
                )
                return False, "consent_revoked"

            # 3. Upsert messages
            if messages:
                rows = [
                    (
                        m.id,
                        context.tenant_id,
                        m.chat_id,
                        m.telegram_message_id,
                        m.text,
                        m.normalized_text,
                        m.message_date.isoformat(),
                        m.sender_id,
                        m.original_link,
                        m.content_hash,
                        m.created_at.isoformat(),
                        now_iso,
                        1,
                    )
                    for m in messages
                ]
                self._conn.executemany(
                    """
                    INSERT INTO telegram_messages (
                        id, tenant_id, chat_id, telegram_message_id,
                        text, normalized_text, message_date, sender_id,
                        original_link, content_hash, created_at, updated_at, message_revision
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    ON CONFLICT(tenant_id, chat_id, telegram_message_id) DO UPDATE SET
                        text = excluded.text,
                        normalized_text = excluded.normalized_text,
                        message_date = excluded.message_date,
                        sender_id = excluded.sender_id,
                        original_link = excluded.original_link,
                        content_hash = excluded.content_hash,
                        updated_at = excluded.updated_at,
                        message_revision = telegram_messages.message_revision + 1
                    """,
                    rows,
                )

                # Synchronize tenant-isolated FTS5 and Outbox atomically (ARCH-9D-02)
                tenant_fts_table = self._get_or_create_tenant_fts_table(context.tenant_id)
                msg_ids_placeholders = ",".join("?" for _ in messages)
                cur = self._conn.execute(
                    f"""
                    SELECT id, chat_id, message_revision, text
                    FROM telegram_messages
                    WHERE tenant_id = ? AND chat_id = ? AND telegram_message_id IN ({msg_ids_placeholders})
                    """,
                    [context.tenant_id, chat_id, *[m.telegram_message_id for m in messages]],
                )
                persisted = cur.fetchall()
                fts_rows = []
                outbox_rows = []
                for p in persisted:
                    p_id = p["id"]
                    p_rev = p["message_revision"]
                    p_text = p["text"]
                    p_chat_id = p["chat_id"]

                    # Remove from tenant-specific FTS5 table
                    self._conn.execute(
                        f"DELETE FROM {tenant_fts_table} WHERE message_id = ?",
                        (p_id,),
                    )
                    # Also maintain legacy shared FTS5 for backward compatibility
                    self._conn.execute(
                        "DELETE FROM telegram_messages_fts WHERE message_id = ? AND tenant_id = ?",
                        (p_id, context.tenant_id),
                    )
                    fts_rows.append((p_id, context.tenant_id, p_text))

                    self._conn.execute(
                        """
                        UPDATE indexing_outbox
                        SET status = 'superseded', updated_at = ?
                        WHERE tenant_id = ? AND message_id = ? AND status IN ('pending', 'running')
                        """,
                        (now_iso, context.tenant_id, p_id),
                    )
                    from backend.app.core.config import get_settings
                    _prof = get_settings().embedding_provider
                    outbox_rows.append((
                        str(uuid.uuid4()),
                        context.tenant_id,
                        p_id,
                        p_chat_id,
                        p_rev,
                        _prof,
                        "upsert_vector",
                        "pending",
                        0,
                        now_iso,
                        now_iso,
                    ))

                if fts_rows:
                    # Insert into tenant-isolated FTS5 virtual table
                    self._conn.executemany(
                        f"INSERT INTO {tenant_fts_table} (message_id, text) VALUES (?, ?)",
                        [(p[0], p[2]) for p in fts_rows],
                    )
                    # Insert into legacy shared table
                    self._conn.executemany(
                        "INSERT INTO telegram_messages_fts (message_id, tenant_id, text) VALUES (?, ?, ?)",
                        fts_rows,
                    )
                if outbox_rows:
                    self._conn.executemany(
                        """
                        INSERT INTO indexing_outbox (
                            id, tenant_id, message_id, chat_id, target_revision,
                            embedding_profile, operation_type, status, attempt_count,
                            created_at, updated_at
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                        """,
                        outbox_rows,
                    )

            # 4. Advance chat checkpoint
            chat_status = "synced" if is_chat_completed else "syncing"
            self._conn.execute(
                """
                UPDATE sync_job_chats
                SET last_processed_message_id = ?,
                    last_processed_message_date = ?,
                    synced_count = synced_count + ?,
                    status = ?,
                    updated_at = ?
                WHERE job_id = ? AND chat_id = ?
                """,
                (
                    next_message_id,
                    _dt_to_iso(next_message_date),
                    len(messages),
                    chat_status,
                    now_iso,
                    job_id,
                    chat_id,
                ),
            )

            # 5. Advance overall job progress counters and maintain checkpoint_json
            cp = {}
            if job_row["checkpoint_json"]:
                try:
                    cp = json.loads(job_row["checkpoint_json"])
                except Exception:
                    pass
            cp_chats = cp.setdefault("chats", {})
            c_entry = cp_chats.setdefault(chat_id, {})
            c_entry["last_processed_message_id"] = next_message_id
            c_entry["last_processed_message_date"] = _dt_to_iso(next_message_date)
            c_entry["completed"] = is_chat_completed
            c_entry["synced_count"] = c_entry.get("synced_count", 0) + len(messages)
            cp["total_messages_synced"] = cp.get("total_messages_synced", 0) + len(messages)
            new_cp_json = json.dumps(cp)

            self._conn.execute(
                """
                UPDATE sync_jobs
                SET committed_message_count = committed_message_count + ?,
                    completed_chat_count = completed_chat_count + (CASE WHEN ? = 1 THEN 1 ELSE 0 END),
                    checkpoint_json = ?,
                    updated_at = ?
                WHERE id = ? AND tenant_id = ?
                """,
                (
                    len(messages),
                    1 if is_chat_completed else 0,
                    new_cp_json,
                    now_iso,
                    job_id,
                    context.tenant_id,
                ),
            )

            if is_chat_completed:
                self._conn.execute(
                    """
                    UPDATE telegram_chats
                    SET last_synced_at = ?, status = 'synced', updated_at = ?
                    WHERE id = ? AND tenant_id = ?
                    """,
                    (now_iso, now_iso, chat_id, context.tenant_id),
                )

        return True, "committed"

    def mark_job_rate_limited(
        self,
        job_id: str,
        worker_claim_token: str,
        retry_deadline: datetime,
        retry_after_seconds: int,
        now: datetime | None = None,
        max_flood_retries: int = 5,
        max_total_retries: int = 8,
        retry_window_seconds: int = 86400,
    ) -> tuple[bool, str]:
        """
        Evaluate retry budget and mark job as waiting_rate_limit or terminal FAILED if exhausted (NEW-REL-9C-01).
        Releases worker claim and lease.
        Returns (success, new_status_or_error_code).
        """
        now = now or datetime.now(UTC)
        now_iso = now.isoformat()
        with self._write_transaction():
            cur = self._conn.execute(
                """
                SELECT retry_count, flood_retry_count, first_failure_at, retry_window_expires_at, checkpoint_json
                FROM sync_jobs WHERE id = ? AND claim_token = ?
                """,
                (job_id, worker_claim_token),
            )
            row = cur.fetchone()
            if not row:
                return False, "stale_claim_or_job_not_found"

            current_total_retries = row["retry_count"]
            current_flood_retries = row["flood_retry_count"]
            first_fail = _iso_to_dt(row["first_failure_at"])
            window_expires = _iso_to_dt(row["retry_window_expires_at"])

            if first_fail is None:
                first_fail = now
                window_expires = now + timedelta(seconds=retry_window_seconds)

            # Check if retry window expired
            if window_expires and now > window_expires:
                self._conn.execute(
                    """
                    UPDATE sync_jobs
                    SET status = 'failed',
                        finished_at = ?,
                        error_code = 'SYNC_RETRY_WINDOW_EXPIRED',
                        worker_id = NULL,
                        claim_token = NULL,
                        lease_expires_at = NULL,
                        updated_at = ?
                    WHERE id = ? AND claim_token = ?
                    """,
                    (now_iso, now_iso, job_id, worker_claim_token),
                )
                return False, "SYNC_RETRY_WINDOW_EXPIRED"

            # Check if flood or total retries exhausted
            new_flood = current_flood_retries + 1
            new_total = current_total_retries + 1
            if new_flood > max_flood_retries or new_total > max_total_retries:
                self._conn.execute(
                    """
                    UPDATE sync_jobs
                    SET status = 'failed',
                        finished_at = ?,
                        error_code = 'SYNC_FLOODWAIT_RETRY_EXHAUSTED',
                        flood_retry_count = ?,
                        retry_count = ?,
                        worker_id = NULL,
                        claim_token = NULL,
                        lease_expires_at = NULL,
                        updated_at = ?
                    WHERE id = ? AND claim_token = ?
                    """,
                    (now_iso, new_flood, new_total, now_iso, job_id, worker_claim_token),
                )
                return False, "SYNC_FLOODWAIT_RETRY_EXHAUSTED"

            # Within budget: transition to waiting_rate_limit
            cp = {}
            if row["checkpoint_json"]:
                try:
                    cp = json.loads(row["checkpoint_json"])
                except Exception:
                    pass
            cp["rate_limited"] = True
            cp["retry_after_seconds"] = retry_after_seconds
            new_cp_json = json.dumps(cp)

            self._conn.execute(
                """
                UPDATE sync_jobs
                SET status = 'waiting_rate_limit',
                    next_retry_at = ?,
                    retry_count = ?,
                    flood_retry_count = ?,
                    first_failure_at = ?,
                    retry_window_expires_at = ?,
                    checkpoint_json = ?,
                    error_code = ?,
                    worker_id = NULL,
                    claim_token = NULL,
                    lease_expires_at = NULL,
                    updated_at = ?
                WHERE id = ? AND claim_token = ?
                """,
                (
                    retry_deadline.isoformat(),
                    new_total,
                    new_flood,
                    first_fail.isoformat(),
                    window_expires.isoformat(),
                    new_cp_json,
                    f"FLOOD_WAIT_{retry_after_seconds}S",
                    now_iso,
                    job_id,
                    worker_claim_token,
                ),
            )
            return True, "waiting_rate_limit"

    def mark_job_transient_error(
        self,
        job_id: str,
        worker_claim_token: str,
        error_message: str,
        next_retry_at: datetime,
        now: datetime | None = None,
        max_transient_retries: int = 3,
        max_total_retries: int = 8,
        retry_window_seconds: int = 86400,
    ) -> tuple[bool, str]:
        """
        Evaluate transient retry budget and mark job as waiting_retry or terminal FAILED if exhausted (NEW-REL-9C-01).
        Releases worker claim and lease.
        """
        now = now or datetime.now(UTC)
        now_iso = now.isoformat()
        with self._write_transaction():
            cur = self._conn.execute(
                """
                SELECT retry_count, transient_retry_count, first_failure_at, retry_window_expires_at
                FROM sync_jobs WHERE id = ? AND claim_token = ?
                """,
                (job_id, worker_claim_token),
            )
            row = cur.fetchone()
            if not row:
                return False, "stale_claim_or_job_not_found"

            current_total = row["retry_count"]
            current_transient = row["transient_retry_count"]
            first_fail = _iso_to_dt(row["first_failure_at"])
            window_expires = _iso_to_dt(row["retry_window_expires_at"])

            if first_fail is None:
                first_fail = now
                window_expires = now + timedelta(seconds=retry_window_seconds)

            if window_expires and now > window_expires:
                self._conn.execute(
                    """
                    UPDATE sync_jobs
                    SET status = 'failed',
                        finished_at = ?,
                        error_code = 'SYNC_RETRY_WINDOW_EXPIRED',
                        worker_id = NULL,
                        claim_token = NULL,
                        lease_expires_at = NULL,
                        updated_at = ?
                    WHERE id = ? AND claim_token = ?
                    """,
                    (now_iso, now_iso, job_id, worker_claim_token),
                )
                return False, "SYNC_RETRY_WINDOW_EXPIRED"

            new_transient = current_transient + 1
            new_total = current_total + 1
            if new_transient > max_transient_retries or new_total > max_total_retries:
                self._conn.execute(
                    """
                    UPDATE sync_jobs
                    SET status = 'failed',
                        finished_at = ?,
                        error_code = 'SYNC_TRANSIENT_RETRY_EXHAUSTED',
                        transient_retry_count = ?,
                        retry_count = ?,
                        worker_id = NULL,
                        claim_token = NULL,
                        lease_expires_at = NULL,
                        updated_at = ?
                    WHERE id = ? AND claim_token = ?
                    """,
                    (now_iso, new_transient, new_total, now_iso, job_id, worker_claim_token),
                )
                return False, "SYNC_TRANSIENT_RETRY_EXHAUSTED"

            self._conn.execute(
                """
                UPDATE sync_jobs
                SET status = 'waiting_retry',
                    next_retry_at = ?,
                    retry_count = ?,
                    transient_retry_count = ?,
                    first_failure_at = ?,
                    retry_window_expires_at = ?,
                    error_code = ?,
                    worker_id = NULL,
                    claim_token = NULL,
                    lease_expires_at = NULL,
                    updated_at = ?
                WHERE id = ? AND claim_token = ?
                """,
                (
                    next_retry_at.isoformat(),
                    new_total,
                    new_transient,
                    first_fail.isoformat(),
                    window_expires.isoformat(),
                    error_message[:100],
                    now_iso,
                    job_id,
                    worker_claim_token,
                ),
            )
            return True, "waiting_retry"

    def mark_job_finished(
        self,
        job_id: str,
        worker_claim_token: str,
        terminal_status: SyncJobStatus,
        error_code: str | None = None,
    ) -> bool:
        """Mark job as finished with a terminal status, releasing claim and lease."""
        now_iso = datetime.now(UTC).isoformat()
        with self._write_transaction():
            cursor = self._conn.execute(
                """
                UPDATE sync_jobs
                SET status = ?,
                    finished_at = ?,
                    error_code = COALESCE(?, error_code),
                    worker_id = NULL,
                    claim_token = NULL,
                    lease_expires_at = NULL,
                    updated_at = ?
                WHERE id = ? AND claim_token = ?
                """,
                (
                    terminal_status.value,
                    now_iso,
                    error_code,
                    now_iso,
                    job_id,
                    worker_claim_token,
                ),
            )
            return cursor.rowcount > 0

    def request_job_cancellation(
        self,
        context: TenantContext,
        job_id: str,
    ) -> SyncJob | None:
        """
        Request cancellation of a job.
        If pending or waiting, cancels immediately and releases claim/lease.
        If running, sets status to 'cancelling'.
        """
        now = datetime.now(UTC)
        now_iso = now.isoformat()
        with self._write_transaction():
            cursor = self._conn.execute(
                """
                UPDATE sync_jobs
                SET status = CASE
                        WHEN status IN ('pending', 'waiting_rate_limit', 'waiting_retry') THEN 'cancelled'
                        WHEN status = 'running' THEN 'cancelling'
                        ELSE status
                    END,
                    finished_at = CASE
                        WHEN status IN ('pending', 'waiting_rate_limit', 'waiting_retry') THEN ?
                        ELSE finished_at
                    END,
                    worker_id = CASE
                        WHEN status IN ('pending', 'waiting_rate_limit', 'waiting_retry') THEN NULL
                        ELSE worker_id
                    END,
                    claim_token = CASE
                        WHEN status IN ('pending', 'waiting_rate_limit', 'waiting_retry') THEN NULL
                        ELSE claim_token
                    END,
                    lease_expires_at = CASE
                        WHEN status IN ('pending', 'waiting_rate_limit', 'waiting_retry') THEN NULL
                        ELSE lease_expires_at
                    END,
                    updated_at = ?
                WHERE id = ? AND tenant_id = ?
                """,
                (now_iso, now_iso, job_id, context.tenant_id),
            )
        return self.get_sync_job(context, job_id)

    # ---------------------------------------------------------------------- #
    # Tenant-Scoped Complete Data Deletion (Cascade)
    # ---------------------------------------------------------------------- #

    def delete_tenant_data(self, context: TenantContext) -> dict[str, int]:
        """
        Cascade delete all relational data belonging to the authenticated tenant.
        Leaves other tenants completely unaffected.
        """
        counts: dict[str, int] = {}
        with self._write_transaction():
            # 0.00 Record tombstone and mark tenant deleted (FIND-9E-03)
            now_iso = datetime.now(UTC).isoformat()
            self._conn.execute(
                """
                INSERT INTO tenant_deletion_tombstones (tenant_id, deleted_at, reason)
                VALUES (?, ?, 'user_requested_deletion')
                ON CONFLICT(tenant_id) DO UPDATE SET deleted_at = excluded.deleted_at
                """,
                (context.tenant_id, now_iso),
            )
            self._conn.execute(
                "UPDATE tenants SET status = 'deleted' WHERE id = ?",
                (context.tenant_id,),
            )
            self._conn.execute(
                "DELETE FROM message_publication_highwater WHERE tenant_id = ?",
                (context.tenant_id,),
            )

            # 0. indexing_outbox
            c = self._conn.execute("DELETE FROM indexing_outbox WHERE tenant_id = ?", (context.tenant_id,))
            counts["indexing_outbox"] = c.rowcount

            # 0.01 vector_lifecycle and vector_cleanup_obligations (CONS-9D-01)
            c = self._conn.execute("DELETE FROM vector_lifecycle WHERE tenant_id = ?", (context.tenant_id,))
            counts["vector_lifecycle"] = c.rowcount
            c = self._conn.execute("DELETE FROM vector_cleanup_obligations WHERE tenant_id = ?", (context.tenant_id,))
            counts["vector_cleanup_obligations"] = c.rowcount

            # 0.1 telegram_messages_fts
            c = self._conn.execute("DELETE FROM telegram_messages_fts WHERE tenant_id = ?", (context.tenant_id,))
            counts["telegram_messages_fts"] = c.rowcount

            # 0.2 Dedicated tenant FTS5 table (ARCH-9D-02)
            try:
                row = self._conn.execute(
                    "SELECT table_name FROM tenant_fts_registry WHERE tenant_id = ?",
                    (context.tenant_id,),
                ).fetchone()
                if row:
                    tbl_name = row["table_name"]
                    if re.match(r"^tenant_fts_[a-zA-Z0-9_]+$", tbl_name):
                        self._conn.execute(f"DROP TABLE IF EXISTS {tbl_name}")
                    self._conn.execute("DELETE FROM tenant_fts_registry WHERE tenant_id = ?", (context.tenant_id,))
                    counts["tenant_fts_table_dropped"] = 1
            except Exception as exc:
                logger.warning("Error dropping tenant fts table during delete_tenant_data: %s", exc)

            # 1. message_index_state
            c = self._conn.execute("DELETE FROM message_index_state WHERE tenant_id = ?", (context.tenant_id,))
            counts["message_index_state"] = c.rowcount

            # 2. telegram_messages
            c = self._conn.execute("DELETE FROM telegram_messages WHERE tenant_id = ?", (context.tenant_id,))
            counts["telegram_messages"] = c.rowcount

            # 3. sync_job_chats
            c = self._conn.execute("DELETE FROM sync_job_chats WHERE tenant_id = ?", (context.tenant_id,))
            counts["sync_job_chats"] = c.rowcount

            # 4. sync_jobs
            c = self._conn.execute("DELETE FROM sync_jobs WHERE tenant_id = ?", (context.tenant_id,))
            counts["sync_jobs"] = c.rowcount

            # 5. telegram_chats
            c = self._conn.execute("DELETE FROM telegram_chats WHERE tenant_id = ?", (context.tenant_id,))
            counts["telegram_chats"] = c.rowcount

        logger.info("Purged tenant data for %s: %s", context.tenant_id, counts)
        return counts

    # ---------------------------------------------------------------------- #
    # Indexing Outbox and Lifecycle Operations
    # ---------------------------------------------------------------------- #

    def _row_to_indexing_outbox_event(self, row: sqlite3.Row) -> IndexingOutboxEvent:
        return IndexingOutboxEvent(
            id=row["id"],
            tenant_id=row["tenant_id"],
            message_id=row["message_id"],
            chat_id=row["chat_id"],
            target_revision=row["target_revision"],
            embedding_profile=row["embedding_profile"],
            operation_type=row["operation_type"],
            status=row["status"],
            attempt_count=row["attempt_count"],
            created_at=datetime.fromisoformat(row["created_at"]),
            updated_at=datetime.fromisoformat(row["updated_at"]),
            next_retry_at=_iso_to_dt(row["next_retry_at"]),
            worker_id=row["worker_id"],
            claim_token=row["claim_token"],
            lease_expires_at=_iso_to_dt(row["lease_expires_at"]),
        )

    def reconcile_outbox_profiles(self, target_profile: str) -> int:
        """
        Safely reconciles incorrectly labeled pending outbox events to the target embedding profile.
        Only updates pending events to ensure strict profile isolation during claiming.
        """
        with self._write_transaction():
            cur = self._conn.execute(
                """
                UPDATE indexing_outbox
                SET embedding_profile = ?, updated_at = ?
                WHERE status = 'pending' AND embedding_profile != ?
                """,
                (target_profile, datetime.now(UTC).isoformat(), target_profile),
            )
            return cur.rowcount

    def claim_indexing_batch(
        self,
        worker_id: str,
        claim_token: str,
        limit: int = 50,
        lease_duration_seconds: int = 60,
        embedding_profile: str = "fake",
        tenant_id: str | None = None,
        now: datetime | None = None,
    ) -> list[IndexingOutboxEvent]:
        """
        Atomically claim up to `limit` pending outbox events across tenants or for a specific tenant.
        Uses BEGIN IMMEDIATE serialization.
        """
        current_time = now or datetime.now(UTC)
        now_iso = current_time.isoformat()
        lease_expires_iso = (current_time + timedelta(seconds=lease_duration_seconds)).isoformat()

        with self._write_transaction():
            where_clauses = [
                "status = 'pending'",
                "(next_retry_at IS NULL OR next_retry_at <= ?)",
            ]
            params: list[Any] = [now_iso]
            if embedding_profile:
                where_clauses.append("embedding_profile = ?")
                params.append(embedding_profile)
            if tenant_id:
                where_clauses.append("tenant_id = ?")
                params.append(tenant_id)

            where_sql = " AND ".join(where_clauses)
            cursor = self._conn.execute(
                f"""
                SELECT id FROM indexing_outbox
                WHERE {where_sql}
                ORDER BY created_at ASC
                LIMIT ?
                """,
                [*params, limit],
            )
            event_ids = [row["id"] for row in cursor.fetchall()]
            if not event_ids:
                return []

            placeholders = ",".join("?" for _ in event_ids)
            self._conn.execute(
                f"""
                UPDATE indexing_outbox
                SET status = 'running',
                    worker_id = ?,
                    claim_token = ?,
                    lease_expires_at = ?,
                    attempt_count = attempt_count + 1,
                    updated_at = ?
                WHERE id IN ({placeholders})
                """,
                [worker_id, claim_token, lease_expires_iso, now_iso, *event_ids],
            )

            cursor = self._conn.execute(
                f"SELECT * FROM indexing_outbox WHERE id IN ({placeholders})",
                event_ids,
            )
            return [self._row_to_indexing_outbox_event(r) for r in cursor.fetchall()]

    def renew_indexing_lease(
        self,
        worker_id: str,
        claim_token: str,
        event_ids: list[str],
        lease_duration_seconds: int = 60,
        now: datetime | None = None,
    ) -> int:
        """Renew active lease for running outbox events owned by worker."""
        if not event_ids:
            return 0
        current_time = now or datetime.now(UTC)
        lease_expires_iso = (current_time + timedelta(seconds=lease_duration_seconds)).isoformat()
        now_iso = current_time.isoformat()
        placeholders = ",".join("?" for _ in event_ids)

        with self._write_transaction():
            cursor = self._conn.execute(
                f"""
                UPDATE indexing_outbox
                SET lease_expires_at = ?, updated_at = ?
                WHERE id IN ({placeholders}) AND worker_id = ? AND claim_token = ? AND status = 'running'
                """,
                [lease_expires_iso, now_iso, *event_ids, worker_id, claim_token],
            )
            return cursor.rowcount

    def mark_indexing_completed(
        self,
        worker_id: str,
        claim_token: str,
        completed_event_ids: list[str],
        vector_ids: dict[str, str] | None = None,
        now: datetime | None = None,
    ) -> int:
        """Atomically transition running outbox events to completed and update message_index_state."""
        if not completed_event_ids:
            return 0
        current_time = now or datetime.now(UTC)
        now_iso = current_time.isoformat()
        placeholders = ",".join("?" for _ in completed_event_ids)

        with self._write_transaction():
            cursor = self._conn.execute(
                f"""
                SELECT id, tenant_id, message_id, target_revision, embedding_profile
                FROM indexing_outbox
                WHERE id IN ({placeholders}) AND worker_id = ? AND claim_token = ? AND status = 'running'
                """,
                [*completed_event_ids, worker_id, claim_token],
            )
            events = cursor.fetchall()
            if not events:
                return 0

            valid_ids = [e["id"] for e in events]
            valid_placeholders = ",".join("?" for _ in valid_ids)

            self._conn.execute(
                f"""
                UPDATE indexing_outbox
                SET status = 'completed', updated_at = ?
                WHERE id IN ({valid_placeholders})
                """,
                [now_iso, *valid_ids],
            )

            for e in events:
                vid = vector_ids.get(e["id"]) if vector_ids else f"vec_{e['tenant_id']}_{e['message_id']}_r{e['target_revision']}"
                self._conn.execute(
                    """
                    INSERT INTO message_index_state (
                        id, tenant_id, message_id, embedding_model_version,
                        vector_id, keyword_index_status, embedding_status, updated_at
                    ) VALUES (?, ?, ?, ?, ?, 'indexed', 'indexed', ?)
                    ON CONFLICT(tenant_id, message_id) DO UPDATE SET
                        embedding_model_version = excluded.embedding_model_version,
                        vector_id = excluded.vector_id,
                        keyword_index_status = 'indexed',
                        embedding_status = 'indexed',
                        updated_at = excluded.updated_at
                    """,
                    (str(uuid.uuid4()), e["tenant_id"], e["message_id"], e["embedding_profile"], vid, now_iso),
                )

            return len(valid_ids)

    def mark_indexing_failed(
        self,
        worker_id: str,
        claim_token: str,
        failed_event_ids: list[str],
        error_message: str,
        retry_delay_seconds: int = 10,
        max_attempts: int = 5,
        now: datetime | None = None,
    ) -> int:
        """Mark outbox events failed or schedule retry with backoff if attempts remain."""
        if not failed_event_ids:
            return 0
        current_time = now or datetime.now(UTC)
        now_iso = current_time.isoformat()
        retry_iso = (current_time + timedelta(seconds=retry_delay_seconds)).isoformat()
        placeholders = ",".join("?" for _ in failed_event_ids)

        with self._write_transaction():
            cursor = self._conn.execute(
                f"""
                SELECT id, attempt_count FROM indexing_outbox
                WHERE id IN ({placeholders}) AND worker_id = ? AND claim_token = ? AND status = 'running'
                """,
                [*failed_event_ids, worker_id, claim_token],
            )
            rows = cursor.fetchall()
            updated = 0
            for r in rows:
                ev_id = r["id"]
                attempts = r["attempt_count"]
                if attempts >= max_attempts:
                    self._conn.execute(
                        "UPDATE indexing_outbox SET status = 'failed', updated_at = ? WHERE id = ?",
                        (now_iso, ev_id),
                    )
                else:
                    self._conn.execute(
                        """
                        UPDATE indexing_outbox
                        SET status = 'pending', worker_id = NULL, claim_token = NULL,
                            lease_expires_at = NULL, next_retry_at = ?, updated_at = ?
                        WHERE id = ?
                        """,
                        (retry_iso, now_iso, ev_id),
                    )
                updated += 1
            return updated

    def recover_abandoned_indexing_events(
        self,
        now: datetime | None = None,
        max_attempts: int = 5,
    ) -> int:
        """Recover running outbox events whose leases have expired."""
        current_time = now or datetime.now(UTC)
        now_iso = current_time.isoformat()

        with self._write_transaction():
            cursor = self._conn.execute(
                """
                SELECT id, attempt_count FROM indexing_outbox
                WHERE status = 'running' AND lease_expires_at < ?
                """,
                (now_iso,),
            )
            rows = cursor.fetchall()
            recovered = 0
            for r in rows:
                ev_id = r["id"]
                if r["attempt_count"] >= max_attempts:
                    self._conn.execute(
                        "UPDATE indexing_outbox SET status = 'failed', updated_at = ? WHERE id = ?",
                        (now_iso, ev_id),
                    )
                else:
                    self._conn.execute(
                        """
                        UPDATE indexing_outbox
                        SET status = 'pending', worker_id = NULL, claim_token = NULL,
                            lease_expires_at = NULL, updated_at = ?
                        WHERE id = ?
                        """,
                        (now_iso, ev_id),
                    )
                recovered += 1
            return recovered

    def get_indexing_status(self, context: TenantContext) -> IndexingStatus:
        """Calculate aggregate indexing metrics for the authenticated tenant."""
        cursor = self._conn.execute(
            "SELECT COUNT(*) FROM telegram_messages WHERE tenant_id = ?",
            (context.tenant_id,),
        )
        total_messages = cursor.fetchone()[0]

        fts_tbl = self._get_or_create_tenant_fts_table(context.tenant_id)
        cursor = self._conn.execute(f"SELECT COUNT(*) FROM {fts_tbl}")
        keyword_indexed = cursor.fetchone()[0]

        cursor = self._conn.execute(
            """
            SELECT COUNT(*) FROM message_index_state
            WHERE tenant_id = ? AND embedding_status = 'indexed'
            """,
            (context.tenant_id,),
        )
        semantic_indexed = cursor.fetchone()[0]

        cursor = self._conn.execute(
            """
            SELECT
                COALESCE(SUM(CASE WHEN status IN ('pending', 'running') THEN 1 ELSE 0 END), 0),
                COALESCE(SUM(CASE WHEN status = 'failed' THEN 1 ELSE 0 END), 0),
                COALESCE(SUM(CASE WHEN status = 'running' THEN 1 ELSE 0 END), 0)
            FROM indexing_outbox
            WHERE tenant_id = ?
            """,
            (context.tenant_id,),
        )
        row = cursor.fetchone()
        pending = row[0] or 0
        failed = row[1] or 0
        is_indexing = (row[2] or 0) > 0

        return IndexingStatus(
            total_messages=total_messages,
            keyword_indexed=keyword_indexed,
            semantic_indexed=semantic_indexed,
            pending_outbox=pending,
            failed_outbox=failed,
            is_indexing=is_indexing,
        )

    def get_messages_by_ids(
        self,
        context: TenantContext,
        message_ids: list[str],
    ) -> list[TelegramMessage]:
        """Fetch multiple messages belonging to tenant by internal ID."""
        if not message_ids:
            return []
        placeholders = ",".join("?" for _ in message_ids)
        cursor = self._conn.execute(
            f"SELECT * FROM telegram_messages WHERE tenant_id = ? AND id IN ({placeholders})",
            [context.tenant_id, *message_ids],
        )
        return [self._row_to_telegram_message(r) for r in cursor.fetchall()]

    # ---------------------------------------------------------------------- #
    # Durable Vector Publication Lifecycle & Exact Cleanup (CONS-9D-01)
    # ---------------------------------------------------------------------- #

    def allocate_vector_identity(
        self,
        tenant_id: str,
        message_id: str,
        target_revision: int,
        embedding_profile: str,
        indexing_event_id: str,
        claim_token: str,
        worker_id: str,
        collection_name: str,
        consent_generation: int = 1,
        now: datetime | None = None,
    ) -> VectorLifecycleRecord:
        """
        Allocate a unique, canonical versioned vector identity prior to external write.
        Pub generation is incremented monotonically per (tenant_id, message_id).
        """
        current_time = now or datetime.now(UTC)
        now_iso = current_time.isoformat()
        allocation_id = f"alloc_{uuid.uuid4().hex}"

        with self._write_transaction():
            cur = self._conn.execute(
                "SELECT COALESCE(MAX(publication_generation), 0) FROM vector_lifecycle WHERE tenant_id = ? AND message_id = ?",
                (tenant_id, message_id),
            )
            row = cur.fetchone()
            current_pub_gen = row[0] if row else 0
            pub_gen = current_pub_gen + 1

            vector_id = build_vector_id_v2(
                tenant_id=tenant_id,
                message_id=message_id,
                revision=target_revision,
                pub_gen=pub_gen,
                allocation_id=allocation_id,
                profile=embedding_profile,
            )

            self._conn.execute(
                """
                INSERT INTO vector_lifecycle (
                    allocation_id, vector_id, tenant_id, message_id,
                    target_revision, embedding_profile, consent_generation,
                    publication_generation, indexing_event_id, claim_token,
                    worker_id, status, created_at, collection_name
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    allocation_id,
                    vector_id,
                    tenant_id,
                    message_id,
                    target_revision,
                    embedding_profile,
                    consent_generation,
                    pub_gen,
                    indexing_event_id,
                    claim_token,
                    worker_id,
                    VectorLifecycleStatus.ALLOCATED.value,
                    now_iso,
                    collection_name,
                ),
            )

            return VectorLifecycleRecord(
                allocation_id=allocation_id,
                vector_id=vector_id,
                tenant_id=tenant_id,
                message_id=message_id,
                target_revision=target_revision,
                embedding_profile=embedding_profile,
                consent_generation=consent_generation,
                publication_generation=pub_gen,
                indexing_event_id=indexing_event_id,
                claim_token=claim_token,
                worker_id=worker_id,
                status=VectorLifecycleStatus.ALLOCATED.value,
                created_at=current_time,
                collection_name=collection_name,
            )

    def validate_pre_write_claim(
        self,
        allocation_id: str,
        claim_token: str,
        now: datetime | None = None,
    ) -> bool:
        """
        Validate worker claim ownership and lease viability immediately before external vector write.
        Advances lifecycle state to WRITING if valid.
        """
        current_time = now or datetime.now(UTC)
        now_iso = current_time.isoformat()

        with self._write_transaction():
            cur = self._conn.execute(
                """
                SELECT vl.status AS lifecycle_status, vl.claim_token AS alloc_claim,
                       o.status AS outbox_status, o.claim_token AS outbox_claim,
                       o.lease_expires_at
                FROM vector_lifecycle vl
                LEFT JOIN indexing_outbox o ON vl.indexing_event_id = o.id
                WHERE vl.allocation_id = ?
                """,
                (allocation_id,),
            )
            row = cur.fetchone()
            if not row:
                return False

            if row["lifecycle_status"] not in (
                VectorLifecycleStatus.ALLOCATED.value,
                VectorLifecycleStatus.WRITING.value,
            ):
                return False

            if row["alloc_claim"] != claim_token:
                return False

            if row["outbox_status"] is not None:
                if row["outbox_status"] != "running" or row["outbox_claim"] != claim_token:
                    return False
                if row["lease_expires_at"] and row["lease_expires_at"] <= now_iso:
                    return False

            self._conn.execute(
                "UPDATE vector_lifecycle SET status = ?, external_written_at = ? WHERE allocation_id = ?",
                (VectorLifecycleStatus.WRITING.value, now_iso, allocation_id),
            )
            return True

    def publish_allocated_vector(
        self,
        allocation_id: str,
        claim_token: str,
        now: datetime | None = None,
    ) -> bool:
        """
        Atomically publish the vector identity to SQLite index state:
        1. Validates claim_token and active lease on outbox event.
        2. Retires previous published vectors for this message and schedules exact cleanup.
        3. Updates vector_lifecycle to PUBLISHED.
        4. Updates message_index_state to point to vector_id.
        """
        current_time = now or datetime.now(UTC)
        now_iso = current_time.isoformat()

        with self._write_transaction():
            cur = self._conn.execute(
                """
                SELECT vl.*, o.status AS outbox_status, o.claim_token AS outbox_claim, o.lease_expires_at
                FROM vector_lifecycle vl
                LEFT JOIN indexing_outbox o ON vl.indexing_event_id = o.id
                WHERE vl.allocation_id = ?
                """,
                (allocation_id,),
            )
            row = cur.fetchone()
            if not row:
                return False

            if row["status"] == VectorLifecycleStatus.PUBLISHED.value:
                # Idempotent re-publish check: verify claim and highwater published state
                if row["claim_token"] == claim_token:
                    hw_cur = self._conn.execute(
                        "SELECT highwater_generation, published_vector_id FROM message_publication_highwater WHERE tenant_id = ? AND message_id = ?",
                        (row["tenant_id"], row["message_id"]),
                    )
                    hw = hw_cur.fetchone()
                    if hw and hw["published_vector_id"] == row["vector_id"]:
                        return True
                return False

            if row["status"] not in (
                VectorLifecycleStatus.ALLOCATED.value,
                VectorLifecycleStatus.WRITING.value,
                VectorLifecycleStatus.WRITTEN.value,
            ):
                return False

            if row["claim_token"] != claim_token:
                return False

            if row["outbox_status"] is not None:
                if row["outbox_status"] != "running" or row["outbox_claim"] != claim_token:
                    return False
                if row["lease_expires_at"] and row["lease_expires_at"] <= now_iso:
                    return False

            tenant_id = row["tenant_id"]
            message_id = row["message_id"]
            vector_id = row["vector_id"]
            embedding_profile = row["embedding_profile"]
            collection_name = row["collection_name"]
            publication_gen = row["publication_generation"]

            # Monotonicity check against message_publication_highwater (CONF-9E-02)
            hw_cur = self._conn.execute(
                """
                SELECT highwater_generation, published_vector_id
                FROM message_publication_highwater
                WHERE tenant_id = ? AND message_id = ?
                """,
                (tenant_id, message_id),
            )
            hw = hw_cur.fetchone()
            if hw is not None:
                hw_gen = hw["highwater_generation"]
                if publication_gen < hw_gen:
                    # Stale worker allocation: reject publication, retire this allocation, enqueue exact cleanup
                    self._conn.execute(
                        """
                        UPDATE vector_lifecycle
                        SET status = ?, retired_at = ?, retirement_reason = 'rejected_superseded_by_newer_publication'
                        WHERE allocation_id = ?
                        """,
                        (VectorLifecycleStatus.RETIRED.value, now_iso, allocation_id),
                    )
                    self._conn.execute(
                        """
                        INSERT INTO vector_cleanup_obligations (
                            id, vector_id, tenant_id, collection_name,
                            status, attempt_count, recovery_count, max_attempts,
                            created_at, updated_at
                        ) VALUES (?, ?, ?, ?, ?, 0, 0, 5, ?, ?)
                        """,
                        (
                            str(uuid.uuid4()),
                            vector_id,
                            tenant_id,
                            collection_name,
                            VectorCleanupStatus.PENDING.value,
                            now_iso,
                            now_iso,
                        ),
                    )
                    return False
                elif publication_gen == hw_gen:
                    if hw["published_vector_id"] == vector_id:
                        # Idempotent re-publish of current vector
                        return True
                    else:
                        # Conflicting publication at same generation: reject
                        return False

            # Update or insert publication highwater
            self._conn.execute(
                """
                INSERT INTO message_publication_highwater (
                    tenant_id, message_id, highwater_generation, published_vector_id, updated_at
                ) VALUES (?, ?, ?, ?, ?)
                ON CONFLICT(tenant_id, message_id) DO UPDATE SET
                    highwater_generation = excluded.highwater_generation,
                    published_vector_id = excluded.published_vector_id,
                    updated_at = excluded.updated_at
                """,
                (tenant_id, message_id, publication_gen, vector_id, now_iso),
            )

            # Retire any previously published vector for this message
            prev_cur = self._conn.execute(
                """
                SELECT allocation_id, vector_id, collection_name
                FROM vector_lifecycle
                WHERE tenant_id = ? AND message_id = ? AND status = ? AND allocation_id != ?
                """,
                (tenant_id, message_id, VectorLifecycleStatus.PUBLISHED.value, allocation_id),
            )
            prev_rows = prev_cur.fetchall()
            for prev in prev_rows:
                self._conn.execute(
                    """
                    UPDATE vector_lifecycle
                    SET status = ?, retired_at = ?, retirement_reason = 'superseded_by_newer_publication'
                    WHERE allocation_id = ?
                    """,
                    (VectorLifecycleStatus.RETIRED.value, now_iso, prev["allocation_id"]),
                )
                self._conn.execute(
                    """
                    INSERT INTO vector_cleanup_obligations (
                        id, vector_id, tenant_id, collection_name,
                        status, attempt_count, recovery_count, max_attempts,
                        created_at, updated_at
                    ) VALUES (?, ?, ?, ?, ?, 0, 0, 5, ?, ?)
                    """,
                    (
                        str(uuid.uuid4()),
                        prev["vector_id"],
                        tenant_id,
                        prev["collection_name"],
                        VectorCleanupStatus.PENDING.value,
                        now_iso,
                        now_iso,
                    ),
                )

            self._conn.execute(
                """
                UPDATE vector_lifecycle
                SET status = ?, published_at = ?
                WHERE allocation_id = ?
                """,
                (VectorLifecycleStatus.PUBLISHED.value, now_iso, allocation_id),
            )

            self._conn.execute(
                """
                INSERT INTO message_index_state (
                    id, tenant_id, message_id, embedding_model_version,
                    vector_id, keyword_index_status, embedding_status, updated_at
                ) VALUES (?, ?, ?, ?, ?, 'indexed', 'indexed', ?)
                ON CONFLICT(tenant_id, message_id) DO UPDATE SET
                    embedding_model_version = excluded.embedding_model_version,
                    vector_id = excluded.vector_id,
                    keyword_index_status = 'indexed',
                    embedding_status = 'indexed',
                    updated_at = excluded.updated_at
                """,
                (str(uuid.uuid4()), tenant_id, message_id, embedding_profile, vector_id, now_iso),
            )

            return True

    def retire_vector_identities(
        self,
        context: TenantContext,
        message_ids: list[str] | None = None,
        reason: str = "consent_revoked",
        now: datetime | None = None,
    ) -> list[str]:
        """Retire active or published vectors for tenant messages and create cleanup obligations."""
        current_time = now or datetime.now(UTC)
        now_iso = current_time.isoformat()
        with self._write_transaction():
            return self._retire_vector_identities_locked(
                tenant_id=context.tenant_id,
                message_ids=message_ids,
                reason=reason,
                now_iso=now_iso,
            )

    def _retire_vector_identities_locked(
        self,
        tenant_id: str,
        message_ids: list[str] | None,
        reason: str,
        now_iso: str,
    ) -> list[str]:
        clauses = ["tenant_id = ?", "status IN ('allocated', 'writing', 'written', 'published')"]
        params: list[Any] = [tenant_id]
        if message_ids:
            placeholders = ",".join("?" for _ in message_ids)
            clauses.append(f"message_id IN ({placeholders})")
            params.extend(message_ids)

        where_sql = " AND ".join(clauses)
        cur = self._conn.execute(
            f"SELECT allocation_id, vector_id, status, collection_name FROM vector_lifecycle WHERE {where_sql}",
            params,
        )
        rows = cur.fetchall()
        if not rows:
            return []

        retired_vector_ids: list[str] = []
        for r in rows:
            self._conn.execute(
                """
                UPDATE vector_lifecycle
                SET status = ?, retired_at = ?, retirement_reason = ?
                WHERE allocation_id = ?
                """,
                (VectorLifecycleStatus.RETIRED.value, now_iso, reason, r["allocation_id"]),
            )
            self._conn.execute(
                """
                INSERT INTO vector_cleanup_obligations (
                    id, vector_id, tenant_id, collection_name,
                    status, attempt_count, recovery_count, max_attempts,
                    created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, 0, 0, 5, ?, ?)
                """,
                (
                    str(uuid.uuid4()),
                    r["vector_id"],
                    tenant_id,
                    r["collection_name"],
                    VectorCleanupStatus.PENDING.value,
                    now_iso,
                    now_iso,
                ),
            )
            retired_vector_ids.append(r["vector_id"])

        if message_ids:
            for mid in message_ids:
                self._conn.execute(
                    """
                    INSERT INTO message_index_state (
                        id, tenant_id, message_id, embedding_model_version,
                        vector_id, keyword_index_status, embedding_status, updated_at
                    ) VALUES (?, ?, ?, 'none', NULL, 'none', 'revoked', ?)
                    ON CONFLICT(tenant_id, message_id) DO UPDATE SET
                        embedding_status = 'revoked', updated_at = excluded.updated_at
                    """,
                    (str(uuid.uuid4()), tenant_id, mid, now_iso),
                )
        else:
            self._conn.execute(
                "UPDATE message_index_state SET embedding_status = 'revoked', updated_at = ? WHERE tenant_id = ?",
                (now_iso, tenant_id),
            )

        return retired_vector_ids

    def claim_cleanup_batch(
        self,
        worker_id: str,
        claim_token: str,
        limit: int = 50,
        lease_duration_seconds: int = 60,
        tenant_id: str | None = None,
        now: datetime | None = None,
    ) -> list[VectorCleanupObligation]:
        """Claim a batch of pending vector cleanup obligations."""
        current_time = now or datetime.now(UTC)
        now_iso = current_time.isoformat()
        lease_expires_iso = (current_time + timedelta(seconds=lease_duration_seconds)).isoformat()

        with self._write_transaction():
            where_clauses = [
                "status IN ('pending', 'waiting_retry')",
                "(next_retry_at IS NULL OR next_retry_at <= ?)",
            ]
            params: list[Any] = [now_iso]
            if tenant_id:
                where_clauses.append("tenant_id = ?")
                params.append(tenant_id)

            where_sql = " AND ".join(where_clauses)
            cur = self._conn.execute(
                f"SELECT id FROM vector_cleanup_obligations WHERE {where_sql} ORDER BY created_at ASC LIMIT ?",
                [*params, limit],
            )
            ids = [r["id"] for r in cur.fetchall()]
            if not ids:
                return []

            placeholders = ",".join("?" for _ in ids)
            self._conn.execute(
                f"""
                UPDATE vector_cleanup_obligations
                SET status = 'running',
                    worker_id = ?,
                    claim_token = ?,
                    lease_expires_at = ?,
                    attempt_count = attempt_count + 1,
                    updated_at = ?
                WHERE id IN ({placeholders})
                """,
                [worker_id, claim_token, lease_expires_iso, now_iso, *ids],
            )

            cur = self._conn.execute(
                f"SELECT * FROM vector_cleanup_obligations WHERE id IN ({placeholders})",
                ids,
            )
            return [
                VectorCleanupObligation(
                    id=row["id"],
                    vector_id=row["vector_id"],
                    tenant_id=row["tenant_id"],
                    collection_name=row["collection_name"],
                    status=row["status"],
                    attempt_count=row["attempt_count"],
                    recovery_count=row["recovery_count"],
                    max_attempts=row["max_attempts"],
                    created_at=datetime.fromisoformat(row["created_at"]),
                    updated_at=datetime.fromisoformat(row["updated_at"]),
                    next_retry_at=_iso_to_dt(row["next_retry_at"]),
                    retry_window_expires_at=_iso_to_dt(row["retry_window_expires_at"]),
                    claim_token=row["claim_token"],
                    worker_id=row["worker_id"],
                    lease_expires_at=_iso_to_dt(row["lease_expires_at"]),
                    last_error=row["last_error"],
                    completed_at=_iso_to_dt(row["completed_at"]),
                )
                for row in cur.fetchall()
            ]

    def complete_cleanup_obligation(
        self,
        obligation_id: str,
        claim_token: str,
        now: datetime | None = None,
    ) -> bool:
        """Mark a cleanup obligation successfully completed."""
        current_time = now or datetime.now(UTC)
        now_iso = current_time.isoformat()
        with self._write_transaction():
            cur = self._conn.execute(
                """
                UPDATE vector_cleanup_obligations
                SET status = 'completed', completed_at = ?, updated_at = ?
                WHERE id = ? AND claim_token = ? AND status = 'running'
                """,
                (now_iso, now_iso, obligation_id, claim_token),
            )
            return cur.rowcount > 0

    def fail_cleanup_obligation(
        self,
        obligation_id: str,
        claim_token: str,
        error_message: str,
        retry_delay_seconds: int = 10,
        max_attempts: int = 5,
        now: datetime | None = None,
    ) -> bool:
        """Fail a cleanup obligation or schedule retry if attempts remain."""
        current_time = now or datetime.now(UTC)
        now_iso = current_time.isoformat()
        retry_iso = (current_time + timedelta(seconds=retry_delay_seconds)).isoformat()
        with self._write_transaction():
            cur = self._conn.execute(
                "SELECT attempt_count FROM vector_cleanup_obligations WHERE id = ? AND claim_token = ?",
                (obligation_id, claim_token),
            )
            row = cur.fetchone()
            if not row:
                return False
            attempts = row["attempt_count"]
            if attempts >= max_attempts:
                self._conn.execute(
                    """
                    UPDATE vector_cleanup_obligations
                    SET status = 'failed', last_error = ?, updated_at = ?
                    WHERE id = ?
                    """,
                    (error_message, now_iso, obligation_id),
                )
            else:
                self._conn.execute(
                    """
                    UPDATE vector_cleanup_obligations
                    SET status = 'waiting_retry', next_retry_at = ?, last_error = ?,
                        worker_id = NULL, claim_token = NULL, lease_expires_at = NULL, updated_at = ?
                    WHERE id = ?
                    """,
                    (retry_iso, error_message, now_iso, obligation_id),
                )
            return True

    def recover_abandoned_cleanup_obligations(
        self,
        now: datetime | None = None,
        max_attempts: int = 5,
    ) -> int:
        """Recover running cleanup obligations whose leases have expired."""
        current_time = now or datetime.now(UTC)
        now_iso = current_time.isoformat()
        with self._write_transaction():
            cur = self._conn.execute(
                """
                SELECT id, attempt_count FROM vector_cleanup_obligations
                WHERE status = 'running' AND lease_expires_at IS NOT NULL AND lease_expires_at <= ?
                """,
                (now_iso,),
            )
            expired = cur.fetchall()
            recovered = 0
            for r in expired:
                ob_id = r["id"]
                attempts = r["attempt_count"]
                if attempts >= max_attempts:
                    self._conn.execute(
                        "UPDATE vector_cleanup_obligations SET status = 'failed', updated_at = ? WHERE id = ?",
                        (now_iso, ob_id),
                    )
                else:
                    self._conn.execute(
                        """
                        UPDATE vector_cleanup_obligations
                        SET status = 'waiting_retry', recovery_count = recovery_count + 1,
                            worker_id = NULL, claim_token = NULL, lease_expires_at = NULL,
                            next_retry_at = ?, updated_at = ?
                        WHERE id = ?
                        """,
                        (now_iso, now_iso, ob_id),
                    )
                recovered += 1
            return recovered

    def get_message_index_state(
        self,
        context: TenantContext,
        message_id: str,
    ) -> dict[str, Any] | None:
        """Retrieve the persisted message index state."""
        cur = self._conn.execute(
            "SELECT * FROM message_index_state WHERE tenant_id = ? AND message_id = ?",
            (context.tenant_id, message_id),
        )
        row = cur.fetchone()
        return dict(row) if row else None

    def get_authoritative_duplicate_counts(
        self,
        context: TenantContext,
        content_hashes: list[str],
        chat_id: str | None = None,
        start_date: datetime | None = None,
        end_date: datetime | None = None,
    ) -> dict[str, int]:
        """
        Compute authoritative duplicate counts for a set of content hashes
        across the tenant's active, consented messages respecting filters (FIND-9E-04).
        Returns a dict mapping content_hash -> total_count (including the representative).
        """
        if not content_hashes:
            return {}

        valid_hashes = [h for h in set(content_hashes) if h]
        if not valid_hashes:
            return {}

        placeholders = ",".join("?" for _ in valid_hashes)
        conditions = [
            "m.tenant_id = ?",
            "c.consent_revoked_at IS NULL",
            f"m.content_hash IN ({placeholders})",
        ]
        params: list[Any] = [context.tenant_id, *valid_hashes]

        if chat_id:
            conditions.append("m.chat_id = ?")
            params.append(chat_id)
        if start_date:
            conditions.append("m.message_date >= ?")
            params.append(start_date.isoformat() if hasattr(start_date, "isoformat") else str(start_date))
        if end_date:
            conditions.append("m.message_date <= ?")
            params.append(end_date.isoformat() if hasattr(end_date, "isoformat") else str(end_date))

        sql = f"""
            SELECT m.content_hash, COUNT(*) AS count
            FROM telegram_messages m
            JOIN telegram_chats c ON m.chat_id = c.id AND m.tenant_id = c.tenant_id
            WHERE {" AND ".join(conditions)}
            GROUP BY m.content_hash
        """
        cur = self._conn.execute(sql, params)
        return {row["content_hash"]: row["count"] for row in cur.fetchall()}


