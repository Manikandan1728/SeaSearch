"""
SeaSearch — Concrete Telethon Message Collector.

Implements ITelegramMessageCollector for bounded, text-only ingestion from
public Telegram broadcast channels via MTProto.

Safety & Integrity Invariants:
  1. Public broadcast channels ONLY (rejects private groups, user chats, and megagroups).
  2. Text-only ingestion (extracts message text / captions; ZERO binary media downloads).
  3. Skips service messages (MessageService actions like pins, joins, photo changes).
  4. Preserves full Unicode fidelity and line breaks.
  5. Forces UTC timestamp normalization.
  6. Resilient FloodWait handling with bounded exponential sleep.
  7. Bounded execution timeouts and explicit connection lifecycle management.
  8. Zero automatic channel joining (never calls JoinChannelRequest).
  9. Zero credentials or secret tokens logged.
"""

from __future__ import annotations

import asyncio
import logging
from collections.abc import AsyncGenerator
from typing import Any

from telethon import TelegramClient
from telethon.errors import FloodWaitError
from telethon.errors.rpcerrorlist import (
    ChannelPrivateError,
    UsernameInvalidError,
    UsernameNotOccupiedError,
)
from telethon.tl.types import MessageService

from backend.app.core.config import Settings, get_settings
from backend.app.ingestion.schemas import CanonicalMessage
from backend.app.ingestion.telethon_boundary import (
    ITelegramMessageCollector,
    TelegramChannelContext,
    TelethonMessageAdapter,
)

logger = logging.getLogger(__name__)


class TelegramCollectorError(Exception):
    """Base exception for Telethon collector operations."""


class ChannelInaccessibleError(TelegramCollectorError):
    """Raised when a channel username is invalid, unallocated, or forbidden."""


class ChannelNotBroadcastError(TelegramCollectorError):
    """Raised when an entity is a user, private group, or non-broadcast megagroup."""


class FloodWaitExceededError(TelegramCollectorError):
    """Raised when a FloodWait error exceeds the configured acceptable threshold."""


class CollectorTimeoutError(TelegramCollectorError):
    """Raised when a network operation exceeds the configured timeout."""


class TelegramLiveCollector(ITelegramMessageCollector):
    """
    Concrete MTProto message collector for public Telegram broadcast channels.
    """

    def __init__(
        self,
        client: TelegramClient | Any | None = None,
        settings: Settings | None = None,
        max_flood_wait_seconds: int = 300,
        request_timeout_seconds: float = 30.0,
        max_retries: int = 3,
        manage_client_lifecycle: bool | None = None,
    ) -> None:
        """
        Initialize the collector.

        Args:
            client: Optional pre-configured TelegramClient or mock client.
            settings: Optional application settings.
            max_flood_wait_seconds: Maximum tolerable FloodWait sleep in seconds.
            request_timeout_seconds: Timeout for individual network requests.
            max_retries: Maximum retries for transient network failures.
            manage_client_lifecycle: If True, collector connects/disconnects client.
                                    Defaults to True if client was not passed in.
        """
        self._settings = settings or get_settings()
        self._external_client = client is not None
        self._client = client
        self.max_flood_wait_seconds = max_flood_wait_seconds
        self.request_timeout_seconds = request_timeout_seconds
        self.max_retries = max_retries
        self._manage_lifecycle = (
            manage_client_lifecycle
            if manage_client_lifecycle is not None
            else not self._external_client
        )

    def _get_or_create_client(self) -> TelegramClient | Any:
        """Lazily initialize client if not provided via constructor."""
        if self._client is not None:
            return self._client

        if not self._settings.has_telegram_credentials:
            raise TelegramCollectorError(
                "Cannot initialize TelegramClient: TELEGRAM_API_ID or TELEGRAM_API_HASH is missing."
            )

        api_id = self._settings.telegram_api_id
        api_hash = (
            self._settings.telegram_api_hash.get_secret_value()
            if self._settings.telegram_api_hash
            else None
        )
        session_path = self._settings.telegram_session_path

        self._client = TelegramClient(session_path, api_id, api_hash)
        return self._client

    async def connect(self) -> None:
        """Connect the underlying client if lifecycle management is enabled."""
        client = self._get_or_create_client()
        if hasattr(client, "is_connected") and not client.is_connected():
            logger.info("Connecting to Telegram MTProto servers...")
            await asyncio.wait_for(client.connect(), timeout=self.request_timeout_seconds)

    async def disconnect(self) -> None:
        """Safely disconnect the client if lifecycle management is enabled."""
        if self._client is not None and hasattr(self._client, "is_connected"):
            if self._client.is_connected():
                logger.info("Disconnecting Telegram client...")
                await self._client.disconnect()

    async def __aenter__(self) -> TelegramLiveCollector:
        if self._manage_lifecycle:
            await self.connect()
        return self

    async def __aexit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        if self._manage_lifecycle:
            await self.disconnect()

    async def _execute_with_retry(self, coro_func: Any, *args: Any, **kwargs: Any) -> Any:
        """
        Execute an async callable with timeout and FloodWait backoff handling.
        """
        attempts = 0
        while attempts <= self.max_retries:
            attempts += 1
            try:
                return await asyncio.wait_for(
                    coro_func(*args, **kwargs),
                    timeout=self.request_timeout_seconds,
                )
            except FloodWaitError as e:
                seconds = int(getattr(e, "seconds", 0))
                logger.warning("Telegram FloodWaitError: required to wait %d seconds.", seconds)
                if seconds > self.max_flood_wait_seconds:
                    raise FloodWaitExceededError(
                        f"Telegram FloodWait of {seconds}s exceeds maximum allowed ({self.max_flood_wait_seconds}s)."
                    ) from e
                logger.info("Sleeping for %d seconds as requested by Telegram...", seconds)
                await asyncio.sleep(seconds)
            except TimeoutError as e:
                logger.warning(
                    "Telegram request timed out after %.1fs (attempt %d/%d).",
                    self.request_timeout_seconds,
                    attempts,
                    self.max_retries + 1,
                )
                if attempts > self.max_retries:
                    raise CollectorTimeoutError(
                        f"Request timed out after {self.max_retries + 1} attempts."
                    ) from e
            except (ChannelPrivateError, UsernameInvalidError, UsernameNotOccupiedError):
                # Permanent channel errors should not be retried
                raise
            except Exception as e:
                logger.warning(
                    "Transient error during Telegram RPC (attempt %d/%d): %s",
                    attempts,
                    self.max_retries + 1,
                    type(e).__name__,
                )
                if attempts > self.max_retries:
                    raise
                await asyncio.sleep(1.0 * attempts)

    async def resolve_channel_context(
        self,
        channel_identifier: str,
        source_dataset: str = "telegram_pilot",
    ) -> tuple[Any, TelegramChannelContext]:
        """
        Resolve a public channel entity and construct its validated channel context.

        Validates:
          - Channel exists and username is valid.
          - Entity is a public broadcast channel (not a group, megagroup, or user).
          - Channel has a public @username.

        Returns:
            Tuple of (telethon_entity, TelegramChannelContext)
        """
        clean_handle = channel_identifier.strip().lstrip("@")
        if not clean_handle:
            raise ChannelInaccessibleError("Channel identifier cannot be empty.")

        client = self._get_or_create_client()

        try:
            entity = await self._execute_with_retry(client.get_entity, clean_handle)
        except (FloodWaitExceededError, CollectorTimeoutError):
            raise
        except (UsernameInvalidError, UsernameNotOccupiedError) as e:
            raise ChannelInaccessibleError(
                f"Channel '@{clean_handle}' does not exist or username is invalid."
            ) from e
        except ChannelPrivateError as e:
            raise ChannelInaccessibleError(
                f"Channel '@{clean_handle}' is private or inaccessible without an invitation."
            ) from e
        except Exception as e:
            raise ChannelInaccessibleError(
                f"Failed to resolve channel '@{clean_handle}': {e}"
            ) from e

        # Validate entity type: Must be a broadcast channel
        # 1. Reject users
        if hasattr(entity, "first_name") and not hasattr(entity, "broadcast"):
            raise ChannelNotBroadcastError(
                f"Entity '@{clean_handle}' is a user account, not a public broadcast channel."
            )

        # 2. Reject megagroups / supergroups (we want broadcast channels only)
        if getattr(entity, "megagroup", False):
            raise ChannelNotBroadcastError(
                f"Entity '@{clean_handle}' is a discussion group/megagroup, not a public broadcast channel."
            )

        # 3. Reject if not broadcast
        if not getattr(entity, "broadcast", False):
            raise ChannelNotBroadcastError(f"Entity '@{clean_handle}' is not a broadcast channel.")

        # 4. Must have a public username
        public_username = getattr(entity, "username", None)
        if not public_username:
            # Check for multiple usernames in modern MTProto entities (collectible usernames)
            usernames = getattr(entity, "usernames", None)
            if usernames:
                for u in usernames:
                    uname = getattr(u, "username", None)
                    if getattr(u, "active", True) and uname:
                        if uname.lower() == clean_handle.lower():
                            public_username = uname
                            break
                        if public_username is None:
                            public_username = uname

        if not public_username:
            raise ChannelNotBroadcastError(
                f"Channel '@{clean_handle}' lacks a public username and cannot be indexed publicly."
            )

        channel_id = str(entity.id)
        title = getattr(entity, "title", None) or clean_handle

        context = TelegramChannelContext(
            channel_id=channel_id,
            title=title,
            username=public_username,
            source_dataset=source_dataset,
        )

        return entity, context

    async def fetch_channel_messages(
        self,
        context: TelegramChannelContext,
        limit: int = 100,
        min_id: int = 0,
        max_id: int = 0,
        channel_entity: Any | None = None,
    ) -> AsyncGenerator[CanonicalMessage, None]:
        """
        Stream validated, text-only canonical messages from a public channel.

        Rules:
          - Skips MessageService (pins, joins, photo changes).
          - Skips empty posts and media-only posts without text captions.
          - Never initiates binary media downloads.
          - Enforces limit strictly.
        """
        async for canonical, _raw_id in self.stream_channel_messages(
            context=context,
            limit=limit,
            min_id=min_id,
            max_id=max_id,
            channel_entity=channel_entity,
        ):
            if canonical is not None:
                yield canonical

    async def stream_channel_messages(
        self,
        context: TelegramChannelContext,
        limit: int = 100,
        min_id: int = 0,
        max_id: int = 0,
        channel_entity: Any | None = None,
    ) -> AsyncGenerator[tuple[CanonicalMessage | None, int], None]:
        """
        Stream Telegram messages yielding tuples of (CanonicalMessage | None, raw_message_id).

        Enables callers to maintain exact progress checkpoints over all seen messages
        without losing position when non-text or service messages are filtered.
        """
        client = self._get_or_create_client()
        adapter = TelethonMessageAdapter(context)

        # If entity not pre-resolved, resolve it
        entity = channel_entity
        if entity is None:
            target = context.username or context.channel_id
            entity, _ = await self.resolve_channel_context(target, context.source_dataset)

        count = 0

        # Build kwargs for Telethon iter_messages
        iter_kwargs: dict[str, Any] = {"limit": limit}
        if min_id > 0:
            iter_kwargs["min_id"] = min_id
        if max_id > 0:
            iter_kwargs["max_id"] = max_id

        async for raw_msg in client.iter_messages(entity, **iter_kwargs):
            msg_id = getattr(raw_msg, "id", 0)
            if not isinstance(msg_id, int):
                try:
                    msg_id = int(msg_id)
                except (ValueError, TypeError):
                    msg_id = 0

            # 1. Skip service messages
            if isinstance(raw_msg, MessageService) or (
                hasattr(raw_msg, "action") and raw_msg.action is not None
            ):
                yield None, msg_id
                continue

            # 2. Transform using adapter (enforces text presence, UTC time, NFKC normalization)
            # ZERO binary media download is attempted here
            canonical = adapter.transform(raw_msg)
            if canonical is None:
                yield None, msg_id
                continue

            yield canonical, msg_id
            count += 1
            if count >= limit:
                break
