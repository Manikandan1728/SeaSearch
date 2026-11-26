"""
backend/app/telegram/telethon_source.py — Production-Oriented Telethon MTProto Data Source.

Implements ITelegramDataSource using Telethon MTProto client sessions.
Retrieves authorized chats (dialogs) and message history via TelethonClient instances,
enforcing:
- Authenticated decryption of Telethon StringSession from encrypted storage using AAD.
- Single dedicated background event-loop affinity via TelethonEventLoopWorker.
- Chat filtering and mapping into DiscoveredChat.
- Message fetching with text/caption extraction, pagination (min_id), safe links,
  and FloodWait error propagation.
- Pure fail-closed execution without network calls unless authorized.
"""

from __future__ import annotations

from datetime import UTC, datetime
import logging
from typing import Any

from telethon.errors import FloodWaitError as TelethonFloodWaitError
from telethon.tl.types import Channel, Chat, Message, User

from backend.app.auth.crypto import IEncryptedSessionStorage, SessionNotStoredError
from backend.app.auth.telethon_provider import (
    DefaultTelethonClientFactory,
    ITelegramClient,
    ITelegramClientFactory,
    TelethonEventLoopWorker,
)
from backend.app.telegram.data_source import (
    DiscoveredChat,
    DiscoveredMessage,
    FakeFloodWaitError,
    ITelegramDataSource,
)

logger = logging.getLogger(__name__)


class TelethonTelegramDataSource(ITelegramDataSource):
    """
    MTProto Telegram data source backed by Telethon.
    Coordinates with TelethonEventLoopWorker for thread-safe asynchronous Telegram calls.
    """

    def __init__(
        self,
        client_factory: ITelegramClientFactory,
        encrypted_storage: IEncryptedSessionStorage,
        event_loop_worker: TelethonEventLoopWorker | None = None,
    ) -> None:
        self.client_factory = client_factory
        self.encrypted_storage = encrypted_storage
        self.event_loop_worker = event_loop_worker or TelethonEventLoopWorker(
            thread_name="TelethonDataSourceLoop"
        )
        self._active_clients: dict[int, ITelegramClient] = {}

    def _get_session_string(self, account_id: int) -> str:
        """Retrieve and decrypt the Telethon StringSession for the user."""
        user_id = f"usr_{account_id}"
        try:
            return self.encrypted_storage.retrieve_session(user_id)
        except SessionNotStoredError:
            # Also try plain account_id or string
            try:
                return self.encrypted_storage.retrieve_session(str(account_id))
            except Exception as exc:
                raise RuntimeError(
                    f"No active encrypted MTProto session found for Telegram account {account_id}."
                ) from exc

    async def _get_or_create_client(self, account_id: int) -> ITelegramClient:
        """Create and connect a Telethon client using the user's decrypted StringSession."""
        if account_id in self._active_clients:
            client = self._active_clients[account_id]
            if await client.is_user_authorized():
                return client

        session_string = self._get_session_string(account_id)
        client = self.client_factory.create_client(session=session_string)
        await client.connect()
        if not await client.is_user_authorized():
            await client.disconnect()
            raise RuntimeError(
                f"MTProto session for Telegram account {account_id} is no longer authorized."
            )
        self._active_clients[account_id] = client

        # Attach continuous event listeners if continuous sync is active
        try:
            from backend.app.core.config import get_settings
            from backend.app.sync.continuous_sync import ContinuousSyncManager
            settings = get_settings()
            if not hasattr(self, "_continuous_mgr"):
                self._continuous_mgr = ContinuousSyncManager(settings.sqlite_db_path)
            self._continuous_mgr.register_client_handlers(
                account_id=account_id,
                client=client,
                tenant_id=f"tenant_{account_id}",
            )
        except Exception as exc:
            logger.info("Continuous event listener hook: %s", exc)

        return client

    def list_chats(self, account_id: int) -> list[DiscoveredChat]:
        """
        Discover accessible chats (dialogs) for the Telegram account.
        Maps dialog entities into DiscoveredChat (channel, supergroup, group, private).
        """
        return self.event_loop_worker.run(self._list_chats_async(account_id))

    async def _list_chats_async(self, account_id: int) -> list[DiscoveredChat]:
        client = await self._get_or_create_client(account_id)
        discovered: list[DiscoveredChat] = []

        try:
            dialogs = await client.get_dialogs(limit=None)
            seen_ids: set[int] = set()
            for d in dialogs:
                entity = d.entity
                if entity is None:
                    continue

                tg_chat_id = entity.id
                if tg_chat_id in seen_ids:
                    continue
                seen_ids.add(tg_chat_id)

                raw_title = d.name or getattr(entity, "title", None) or getattr(entity, "first_name", None)
                if not raw_title or not raw_title.strip():
                    raw_title = getattr(entity, "username", None) or f"Chat {tg_chat_id}"

                is_self = getattr(entity, "is_self", False) or (tg_chat_id == account_id)
                if is_self:
                    title = "Saved Messages"
                    chat_type = "private"
                elif isinstance(entity, Channel):
                    chat_type = "channel" if getattr(entity, "broadcast", False) else "supergroup"
                    title = raw_title.strip()
                elif isinstance(entity, Chat):
                    chat_type = "group"
                    title = raw_title.strip()
                elif isinstance(entity, User):
                    chat_type = "private"
                    title = raw_title.strip()
                else:
                    chat_type = "group"
                    title = raw_title.strip()

                discovered.append(
                    DiscoveredChat(
                        telegram_chat_id=tg_chat_id,
                        title=title if title else f"Chat {tg_chat_id}",
                        chat_type=chat_type,
                    )
                )
        except TelethonFloodWaitError as exc:
            logger.warning("Telegram FloodWait encountered during list_chats: wait %ds", exc.seconds)
            raise FakeFloodWaitError(retry_after_seconds=exc.seconds) from exc
        except Exception as exc:
            logger.exception("Failed to discover chats for account %d", account_id)
            raise

        return discovered

    def fetch_messages(
        self,
        account_id: int,
        telegram_chat_id: int,
        min_id: int = 0,
        max_id: int = 0,
        limit: int = 100,
        reverse: bool = True,
    ) -> list[DiscoveredMessage]:
        """
        Fetch messages for an authorized chat.
        - reverse=True: order ascending by ID (useful for forward sync starting after min_id).
        - reverse=False: order descending by ID (useful for recent messages and historical backfill older than max_id).
        Only retrieves text and caption content (no media binary downloads).
        """
        return self.event_loop_worker.run(
            self._fetch_messages_async(
                account_id=account_id,
                telegram_chat_id=telegram_chat_id,
                min_id=min_id,
                max_id=max_id,
                limit=limit,
                reverse=reverse,
            )
        )

    async def _fetch_messages_async(
        self,
        account_id: int,
        telegram_chat_id: int,
        min_id: int = 0,
        max_id: int = 0,
        limit: int = 100,
        reverse: bool = True,
    ) -> list[DiscoveredMessage]:
        client = await self._get_or_create_client(account_id)
        messages: list[DiscoveredMessage] = []

        try:
            # If telegram_chat_id matches the account, route to 'me' for Saved Messages
            target = "me" if (telegram_chat_id == account_id or telegram_chat_id == 0) else telegram_chat_id
            iter_kwargs: dict[str, Any] = {
                "limit": limit,
                "reverse": reverse,
            }
            if min_id > 0:
                iter_kwargs["min_id"] = min_id
            if max_id > 0:
                iter_kwargs["max_id"] = max_id

            async for msg in client.iter_messages(target, **iter_kwargs):
                if not isinstance(msg, Message):
                    continue

                # Extract text and optional caption
                text = msg.message or ""
                caption = None
                # If message has media and text, Telethon populates message as the caption
                if msg.media and text:
                    caption = text

                # Format safe deep link if possible
                original_link = None
                chat_entity = getattr(msg, "chat", None)
                username = getattr(chat_entity, "username", None) if chat_entity else None
                if username:
                    original_link = f"https://t.me/{username}/{msg.id}"
                elif telegram_chat_id:
                    # Private/channel without username link format
                    clean_cid = str(abs(telegram_chat_id))
                    if clean_cid.startswith("100"):
                        clean_cid = clean_cid[3:]
                    original_link = f"https://t.me/c/{clean_cid}/{msg.id}"

                date_val = msg.date if msg.date else datetime.now(UTC)
                if date_val.tzinfo is None:
                    date_val = date_val.replace(tzinfo=UTC)

                messages.append(
                    DiscoveredMessage(
                        telegram_message_id=msg.id,
                        chat_id=telegram_chat_id,
                        text=text,
                        caption=caption,
                        date=date_val,
                        sender_id=msg.sender_id,
                        original_link=original_link,
                    )
                )
        except TelethonFloodWaitError as exc:
            logger.warning(
                "Telegram FloodWait encountered during fetch_messages on chat %d: wait %ds",
                telegram_chat_id,
                exc.seconds,
            )
            raise FakeFloodWaitError(retry_after_seconds=exc.seconds) from exc
        except Exception as exc:
            logger.exception("Failed to fetch messages for chat %d", telegram_chat_id)
            raise

        return messages

    def close(self) -> None:
        """Disconnect all active client connections and shut down worker loop."""
        if self.event_loop_worker.is_running():
            async def _disconnect_all():
                for client in self._active_clients.values():
                    try:
                        await client.disconnect()
                    except Exception:
                        pass
                self._active_clients.clear()

            try:
                self.event_loop_worker.run(_disconnect_all(), timeout=5.0)
            except Exception:
                pass
            self.event_loop_worker.stop()
