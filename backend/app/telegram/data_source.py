"""
backend/app/telegram/data_source.py — Telegram Data Source Abstraction and Offline Fake Client.

Strictly offline: Provides ITelegramDataSource protocol and FakeTelegramDataSource
with deterministic multi-account synthetic chat and message fixtures, pagination,
simulated FloodWait rate limiting, and cancellation support.
Does NOT make any real network or Telegram MTProto connections.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
import hashlib
from typing import Protocol, runtime_checkable


@dataclass(frozen=True)
class DiscoveredChat:
    """Synthetic representation of an accessible Telegram chat."""

    telegram_chat_id: int
    title: str
    chat_type: str  # "channel", "supergroup", "group", "private"


@dataclass(frozen=True)
class DiscoveredMessage:
    """Synthetic representation of a Telegram message fetched from the source."""

    telegram_message_id: int
    chat_id: int
    text: str
    caption: str | None
    date: datetime
    sender_id: int | None
    original_link: str | None


class FakeFloodWaitError(Exception):
    """Raised when synthetic rate limiting (FloodWait) is simulated."""

    def __init__(self, retry_after_seconds: int = 30) -> None:
        super().__init__(f"Simulated FloodWait: retry after {retry_after_seconds}s")
        self.retry_after_seconds = retry_after_seconds


@runtime_checkable
class ITelegramDataSource(Protocol):
    """Protocol for fetching Telegram chat and message data."""

    def list_chats(self, account_id: int) -> list[DiscoveredChat]:
        """Discover chats accessible by the specified numeric Telegram account."""
        ...

    def fetch_messages(
        self,
        account_id: int,
        telegram_chat_id: int,
        min_id: int = 0,
        limit: int = 100,
        max_id: int = 0,
        reverse: bool = True,
    ) -> list[DiscoveredMessage]:
        """Fetch messages for a chat starting after min_id, ordered by ID ascending."""
        ...

    def close(self) -> None:
        """Release any client resources."""
        ...


class FakeTelegramDataSource:
    """
    Offline synthetic Telegram data source.
    Generates reproducible multi-user synthetic fixtures with distinct chats and messages.
    Supports pagination checkpoints, cancellation hooks, and controllable FloodWait.
    """

    def __init__(
        self,
        simulate_flood_wait: bool = False,
        flood_wait_chat_id: int | None = None,
        flood_wait_seconds: int = 30,
    ) -> None:
        self.simulate_flood_wait = simulate_flood_wait
        self.flood_wait_chat_id = flood_wait_chat_id
        self.flood_wait_seconds = flood_wait_seconds
        self._closed = False

        # In-memory store for synthetic messages per (account_id, chat_id)
        self._messages_store: dict[tuple[int, int], list[DiscoveredMessage]] = {}
        self._chats_store: dict[int, list[DiscoveredChat]] = {}
        self._init_default_fixtures()

    def _init_default_fixtures(self) -> None:
        """Initialize deterministic synthetic chats and messages for known accounts."""
        base_time = datetime(2026, 11, 20, 10, 0, 0, tzinfo=UTC)

        # -------------------------------------------------------------
        # Account 1001 (Alice / Mock Auth User)
        # -------------------------------------------------------------
        alice_chats = [
            DiscoveredChat(
                telegram_chat_id=-1001111111111,
                title="Engineering & Architecture Announcements",
                chat_type="channel",
            ),
            DiscoveredChat(
                telegram_chat_id=-1001222222222,
                title="Python Backend & Systems Discussion",
                chat_type="supergroup",
            ),
            DiscoveredChat(
                telegram_chat_id=-1001333333333,
                title="Security & Infrastructure Operations",
                chat_type="channel",
            ),
            DiscoveredChat(
                telegram_chat_id=100144444,
                title="Saved Notes & Snippets",
                chat_type="private",
            ),
        ]
        self._chats_store[1001] = alice_chats

        # Populate messages for Alice's chats
        self._populate_chat_messages(
            1001,
            -1001111111111,
            count=30,
            title_prefix="Eng Announcement",
            base_time=base_time,
            sender_id=100101,
        )
        self._populate_chat_messages(
            1001,
            -1001222222222,
            count=40,
            title_prefix="Python Tech Discussion",
            base_time=base_time,
            sender_id=100102,
        )
        self._populate_chat_messages(
            1001,
            -1001333333333,
            count=25,
            title_prefix="Infra Security Alert",
            base_time=base_time,
            sender_id=100103,
        )
        self._populate_chat_messages(
            1001,
            100144444,
            count=15,
            title_prefix="Personal Memo",
            base_time=base_time,
            sender_id=1001,
        )

        # -------------------------------------------------------------
        # Account 2002 (Bob / Isolation Test User)
        # -------------------------------------------------------------
        bob_chats = [
            DiscoveredChat(
                telegram_chat_id=-1002222222222,
                title="Bob Research Lab & Papers",
                chat_type="channel",
            ),
            DiscoveredChat(
                telegram_chat_id=-1002333333333,
                title="Bob Quantitative Strategy Desk",
                chat_type="supergroup",
            ),
        ]
        self._chats_store[2002] = bob_chats

        self._populate_chat_messages(
            2002,
            -1002222222222,
            count=20,
            title_prefix="Research Summary",
            base_time=base_time,
            sender_id=200201,
        )
        self._populate_chat_messages(
            2002,
            -1002333333333,
            count=15,
            title_prefix="Strategy Signal",
            base_time=base_time,
            sender_id=200202,
        )

    def _populate_chat_messages(
        self,
        account_id: int,
        chat_id: int,
        count: int,
        title_prefix: str,
        base_time: datetime,
        sender_id: int,
    ) -> None:
        messages: list[DiscoveredMessage] = []
        for i in range(1, count + 1):
            msg_date = base_time + timedelta(hours=i)
            # Create varied content including technical keywords
            text = (
                f"[{title_prefix} #{i}] Detailed update on deployment pipeline, "
                f"database optimization, and retrieval algorithms. Indexing milestone {i}."
            )
            caption = f"Document reference #{i}" if i % 4 == 0 else None
            link = f"https://t.me/c/{abs(chat_id)}/{i}" if chat_id < 0 else None
            messages.append(
                DiscoveredMessage(
                    telegram_message_id=i,
                    chat_id=chat_id,
                    text=text,
                    caption=caption,
                    date=msg_date,
                    sender_id=sender_id,
                    original_link=link,
                )
            )
        self._messages_store[(account_id, chat_id)] = messages

    def list_chats(self, account_id: int) -> list[DiscoveredChat]:
        """Return discovered chats for the given account."""
        if self._closed:
            raise RuntimeError("FakeTelegramDataSource is closed.")

        if account_id in self._chats_store:
            return list(self._chats_store[account_id])

        # For unlisted accounts, generate a deterministic fallback set
        h = int(hashlib.md5(str(account_id).encode("utf-8")).hexdigest()[:8], 16)
        fallback_chat_1 = -1000000000000 - (h % 1000000)
        fallback_chat_2 = -1000000000000 - ((h + 7) % 1000000)
        chats = [
            DiscoveredChat(
                telegram_chat_id=fallback_chat_1,
                title=f"User {account_id} Public Feed",
                chat_type="channel",
            ),
            DiscoveredChat(
                telegram_chat_id=fallback_chat_2,
                title=f"User {account_id} Working Group",
                chat_type="supergroup",
            ),
        ]
        self._chats_store[account_id] = chats
        base_time = datetime(2026, 11, 20, 10, 0, 0, tzinfo=UTC)
        self._populate_chat_messages(account_id, fallback_chat_1, 10, "Feed", base_time, account_id)
        self._populate_chat_messages(account_id, fallback_chat_2, 10, "Group", base_time, account_id)
        return list(chats)

    def fetch_messages(
        self,
        account_id: int,
        telegram_chat_id: int,
        min_id: int = 0,
        limit: int = 100,
        max_id: int = 0,
        reverse: bool = True,
    ) -> list[DiscoveredMessage]:
        """
        Fetch messages for chat starting after min_id.
        Ordered strictly by telegram_message_id ascending.
        """
        if self._closed:
            raise RuntimeError("FakeTelegramDataSource is closed.")

        if self.simulate_flood_wait:
            if self.flood_wait_chat_id is None or self.flood_wait_chat_id == telegram_chat_id:
                raise FakeFloodWaitError(retry_after_seconds=self.flood_wait_seconds)

        key = (account_id, telegram_chat_id)
        if key not in self._messages_store:
            # Check if chat exists and initialize if so
            self.list_chats(account_id)

        all_msgs = self._messages_store.get(key, [])
        filtered = [m for m in all_msgs if (min_id == 0 or m.telegram_message_id > min_id) and (max_id == 0 or m.telegram_message_id < max_id)]
        filtered.sort(key=lambda m: m.telegram_message_id, reverse=not reverse)
        return filtered[:limit]

    def close(self) -> None:
        self._closed = True
