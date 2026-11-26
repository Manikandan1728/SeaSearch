"""
backend/app/indexing/reconciliation.py — Tenant Index Reconciliation.

Reconciles relational messages in SQLite with FTS5 keyword index and vector store:
- Backfills missing FTS5 keyword entries.
- Detects messages missing from outbox and enqueues indexing events.
- Cleans up stale or unauthorized vectors for revoked chats or deleted messages.
"""

from __future__ import annotations

import logging
from typing import Any
import uuid

from backend.app.tenants.context import TenantContext
from backend.app.tenants.repository import SQLiteTenantRepository
from backend.app.tenants.vector_store import ITenantVectorStore

logger = logging.getLogger(__name__)


def reconcile_tenant_indexing(
    context: TenantContext,
    repository: SQLiteTenantRepository,
    vector_store: ITenantVectorStore,
    embedding_profile: str = "fake",
) -> dict[str, int]:
    """
    Perform reconciliation of full-text search entries, vector outbox events,
    and vector store consistency for a specific tenant.
    """
    counts = {
        "reconciled_fts": 0,
        "enqueued_outbox": 0,
        "cleaned_vectors": 0,
    }

    # 1. Backfill missing FTS5 entries (ARCH-9D-02)
    with repository._write_transaction():
        tenant_fts_table = repository._get_or_create_tenant_fts_table(context.tenant_id)
        cursor_dedicated = repository._conn.execute(
            f"""
            INSERT INTO {tenant_fts_table} (message_id, text)
            SELECT m.id, m.text
            FROM telegram_messages m
            WHERE m.tenant_id = ?
              AND NOT EXISTS (
                  SELECT 1 FROM {tenant_fts_table} f
                  WHERE f.message_id = m.id
              )
            """,
            (context.tenant_id,),
        )
        counts["reconciled_fts"] = cursor_dedicated.rowcount

        # Maintain legacy shared table for backwards compatibility
        repository._conn.execute(
            """
            INSERT INTO telegram_messages_fts (message_id, tenant_id, text)
            SELECT m.id, m.tenant_id, m.text
            FROM telegram_messages m
            WHERE m.tenant_id = ?
              AND NOT EXISTS (
                  SELECT 1 FROM telegram_messages_fts f
                  WHERE f.message_id = m.id AND f.tenant_id = m.tenant_id
              )
            """,
            (context.tenant_id,),
        )

    # 2. Find messages that have no pending/completed outbox event
    with repository._write_transaction():
        cursor = repository._conn.execute(
            """
            SELECT m.id, m.chat_id, m.message_revision
            FROM telegram_messages m
            JOIN telegram_chats c ON m.chat_id = c.id AND m.tenant_id = c.tenant_id
            WHERE m.tenant_id = ?
              AND c.selected_for_sync = 1
              AND c.consent_revoked_at IS NULL
              AND NOT EXISTS (
                  SELECT 1 FROM indexing_outbox o
                  WHERE o.tenant_id = m.tenant_id
                    AND o.message_id = m.id
                    AND o.status IN ('pending', 'running')
              )
              AND NOT EXISTS (
                  SELECT 1 FROM vector_lifecycle vl
                  WHERE vl.tenant_id = m.tenant_id
                    AND vl.message_id = m.id
                    AND vl.status = 'published'
              )
            """,
            (context.tenant_id,),
        )
        missing_rows = cursor.fetchall()

        if missing_rows:
            from datetime import UTC, datetime
            now_iso = datetime.now(UTC).isoformat()
            outbox_rows = [
                (
                    str(uuid.uuid4()),
                    context.tenant_id,
                    r["id"],
                    r["chat_id"],
                    r["message_revision"],
                    embedding_profile,
                    "upsert_vector",
                    "pending",
                    0,
                    now_iso,
                    now_iso,
                )
                for r in missing_rows
            ]
            repository._conn.executemany(
                """
                INSERT INTO indexing_outbox (
                    id, tenant_id, message_id, chat_id, target_revision,
                    embedding_profile, operation_type, status, attempt_count,
                    created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                outbox_rows,
            )
            counts["enqueued_outbox"] = len(outbox_rows)

    # 3. Detect messages in revoked chats whose vectors should be retired and cleaned (CONS-9D-01)
    cursor = repository._conn.execute(
        """
        SELECT m.id
        FROM telegram_messages m
        JOIN telegram_chats c ON m.chat_id = c.id AND m.tenant_id = c.tenant_id
        WHERE m.tenant_id = ?
          AND (c.selected_for_sync = 0 OR c.consent_revoked_at IS NOT NULL)
        """,
        (context.tenant_id,),
    )
    revoked_msg_ids = [r["id"] for r in cursor.fetchall()]
    if revoked_msg_ids:
        retired_ids = repository.retire_vector_identities(
            context,
            message_ids=revoked_msg_ids,
            reason="reconciliation_consent_revoked",
        )
        if retired_ids:
            deleted_count = vector_store.delete_exact_vector_ids(context, retired_ids)
            counts["cleaned_vectors"] = deleted_count

    # 4. Process any pending cleanup obligations for this tenant
    cleanup_claim = str(uuid.uuid4())
    obligations = repository.claim_cleanup_batch(
        worker_id="reconciliation-worker",
        claim_token=cleanup_claim,
        limit=100,
        tenant_id=context.tenant_id,
    )
    for ob in obligations:
        try:
            vector_store.delete_exact_vector_ids(context, [ob.vector_id])
            repository.complete_cleanup_obligation(ob.id, cleanup_claim)
            counts["cleaned_vectors"] = counts.get("cleaned_vectors", 0) + 1
        except Exception as exc:
            logger.warning("Error completing cleanup obligation %s: %s", ob.id, exc)
            repository.fail_cleanup_obligation(ob.id, cleanup_claim, str(exc))

    return counts
