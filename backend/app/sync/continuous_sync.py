"""
backend/app/sync/continuous_sync.py — Managed Continuous Telegram Event Ingestion Service.

Maintains authorized Telethon client connections and listens for live Telegram events:
- New incoming & outgoing messages (telethon.events.NewMessage)
- Edited messages (telethon.events.MessageEdited)
- Deleted messages (telethon.events.MessageDeleted)

Atomically routes live updates to:
  Telegram Update -> SQLite (telegram_messages & FTS5) -> Indexing Outbox -> Real BGE-M3 embedding -> ChromaDB
"""

from __future__ import annotations

import asyncio
from datetime import UTC, datetime
import logging
import threading
from typing import Any
import uuid

from telethon import events
from telethon.tl.types import Message

from backend.app.sync.normalization import compute_content_hash, normalize_message
from backend.app.tenants.context import TenantContext
from backend.app.tenants.models import TelegramMessage
from backend.app.tenants.repository import SQLiteTenantRepository

logger = logging.getLogger(__name__)


class ContinuousSyncManager:
    """
    Manages continuous live event handlers across active authorized tenant accounts.
    Avoids duplicate listeners and safely detaches on tenant deletion or logout.
    """

    def __init__(self, db_path: str) -> None:
        self._db_path = db_path
        self._active_listeners: dict[int, Any] = {}
        self._lock = threading.Lock()

    def register_client_handlers(self, account_id: int, client: Any, tenant_id: str) -> None:
        """Attach live update listeners to an authorized Telethon client if not already registered."""
        with self._lock:
            if account_id in self._active_listeners:
                return
            self._active_listeners[account_id] = client

        loop = client.loop if hasattr(client, "loop") else asyncio.get_event_loop()

        @client.on(events.NewMessage)
        async def on_new_message(event: Any) -> None:
            try:
                msg: Message = event.message
                if not isinstance(msg, Message):
                    return
                tg_chat_id = event.chat_id
                if not tg_chat_id:
                    return

                # Route to dedicated thread for SQLite persistence
                await loop.run_in_executor(
                    None,
                    self._persist_live_message,
                    tenant_id,
                    account_id,
                    tg_chat_id,
                    msg,
                    False,
                )
            except Exception as exc:
                logger.warning("Error processing live NewMessage for account %d: %s", account_id, exc)

        @client.on(events.MessageEdited)
        async def on_message_edited(event: Any) -> None:
            try:
                msg: Message = event.message
                if not isinstance(msg, Message):
                    return
                tg_chat_id = event.chat_id
                if not tg_chat_id:
                    return

                await loop.run_in_executor(
                    None,
                    self._persist_live_message,
                    tenant_id,
                    account_id,
                    tg_chat_id,
                    msg,
                    True,
                )
            except Exception as exc:
                logger.warning("Error processing live MessageEdited for account %d: %s", account_id, exc)

        @client.on(events.MessageDeleted)
        async def on_message_deleted(event: Any) -> None:
            try:
                deleted_ids = event.deleted_ids
                if not deleted_ids:
                    return
                tg_chat_id = event.chat_id
                await loop.run_in_executor(
                    None,
                    self._handle_deleted_messages,
                    tenant_id,
                    account_id,
                    tg_chat_id,
                    deleted_ids,
                )
            except Exception as exc:
                logger.warning("Error processing live MessageDeleted for account %d: %s", account_id, exc)

        logger.info("Attached continuous live event handlers for Telegram account %d (tenant %s)", account_id, tenant_id)

    def _persist_live_message(
        self,
        tenant_id: str,
        account_id: int,
        tg_chat_id: int,
        msg: Message,
        is_edit: bool,
    ) -> None:
        from backend.app.storage.database import get_connection

        conn = get_connection(self._db_path)
        repo = SQLiteTenantRepository(conn)
        try:
            # Check tenant deletion tombstone
            cur = conn.execute("SELECT 1 FROM tenant_deletion_tombstones WHERE tenant_id = ?", (tenant_id,))
            if cur.fetchone():
                return

            context = TenantContext(
                tenant_id=tenant_id,
                user_id=tenant_id,
                telegram_user_id=account_id,
                is_authenticated=True,
            )

            # Look up or resolve chat
            chat = repo.get_chat_by_telegram_id(context, tg_chat_id)
            if not chat or not chat.selected_for_sync:
                # If chat not selected, check if account-wide consent is granted
                consent_info = repo.get_account_consent(tenant_id)
                if consent_info.get("account_wide_granted"):
                    # Auto-register chat under account consent
                    if not chat:
                        from backend.app.tenants.models import ChatType, TelegramChat
                        chat = TelegramChat.create(
                            tenant_id=tenant_id,
                            telegram_chat_id=tg_chat_id,
                            title=getattr(getattr(msg, "chat", None), "title", f"Chat {tg_chat_id}") or f"Chat {tg_chat_id}",
                            chat_type=ChatType.GROUP,
                            selected_for_sync=True,
                        )
                        chat = repo.upsert_chat(context, chat)
                    else:
                        chat.selected_for_sync = True
                        chat = repo.upsert_chat(context, chat)
                else:
                    return

            text = msg.message or ""
            caption = text if msg.media and text else None
            normalized = normalize_message(text, caption)
            c_hash = compute_content_hash(text, caption, msg.sender_id, msg.date or datetime.now(UTC))

            domain_msg = TelegramMessage.create(
                tenant_id=tenant_id,
                chat_id=chat.id,
                telegram_message_id=msg.id,
                text=text,
                normalized_text=normalized,
                message_date=msg.date if msg.date else datetime.now(UTC),
                sender_id=msg.sender_id,
                content_hash=c_hash,
            )

            # Atomically commit message and trigger outbox
            repo.commit_authorized_batch(
                context=context,
                job_id="live_stream",
                worker_claim_token="stream_token",
                chat_id=chat.id,
                authorized_consent_version=chat.consent_version,
                messages=[domain_msg],
                next_message_id=msg.id,
                next_message_date=msg.date,
                is_chat_completed=False,
            )
            logger.info("Persisted live message %d for chat %s (edit=%s)", msg.id, chat.id, is_edit)
        finally:
            conn.close()

    def _handle_deleted_messages(
        self,
        tenant_id: str,
        account_id: int,
        tg_chat_id: int | None,
        deleted_tg_ids: list[int],
    ) -> None:
        from backend.app.storage.database import get_connection

        conn = get_connection(self._db_path)
        repo = SQLiteTenantRepository(conn)
        try:
            context = TenantContext(
                tenant_id=tenant_id,
                user_id=tenant_id,
                telegram_user_id=account_id,
                is_authenticated=True,
            )
            placeholders = ",".join("?" for _ in deleted_tg_ids)
            sql = f"SELECT id FROM telegram_messages WHERE tenant_id = ? AND telegram_message_id IN ({placeholders})"
            cur = conn.execute(sql, [tenant_id, *deleted_tg_ids])
            internal_ids = [r["id"] for r in cur.fetchall()]
            if internal_ids:
                repo.delete_messages(context, internal_ids)
                logger.info("Purged %d locally deleted messages for tenant %s", len(internal_ids), tenant_id)
        finally:
            conn.close()

    def unregister(self, account_id: int) -> None:
        with self._lock:
            self._active_listeners.pop(account_id, None)
