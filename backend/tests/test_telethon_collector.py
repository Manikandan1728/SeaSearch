"""
backend/tests/test_telethon_collector.py — Offline Unit Tests for TelegramLiveCollector.

Tests:
  - Public broadcast channel validation and attribute extraction.
  - Rejection of private channels, user accounts, and non-broadcast megagroups.
  - Error handling for invalid, unoccupied, or private usernames.
  - Text message extraction with Unicode preservation (emojis, multilingual text, line breaks).
  - Extraction of text captions from media messages.
  - Rejection of empty posts and media-only messages without text captions.
  - Skipping of Telegram service messages (pins, photo updates, join actions).
  - FloodWait handling: sleeping under threshold and raising above threshold.
  - Timeout and retry handling.
  - Context manager lifecycle (connect / disconnect).
  - Absolute guarantee that no binary media download is initiated.
"""

from __future__ import annotations

import asyncio
from datetime import UTC, datetime
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from telethon.errors import FloodWaitError
from telethon.errors.rpcerrorlist import (
    ChannelPrivateError,
    UsernameInvalidError,
    UsernameNotOccupiedError,
)

from backend.app.ingestion.telethon_boundary import TelegramChannelContext
from backend.app.ingestion.telethon_collector import (
    ChannelInaccessibleError,
    ChannelNotBroadcastError,
    CollectorTimeoutError,
    FloodWaitExceededError,
    TelegramLiveCollector,
)


class MockChannelEntity:
    """Mock Telethon Channel entity."""

    def __init__(
        self,
        channel_id: int = 123456,
        title: str = "Official News",
        username: str | None = "official_news",
        broadcast: bool = True,
        megagroup: bool = False,
        usernames: list[Any] | None = None,
    ) -> None:
        self.id = channel_id
        self.title = title
        self.username = username
        self.broadcast = broadcast
        self.megagroup = megagroup
        self.usernames = usernames


class MockUserEntity:
    """Mock Telethon User entity."""

    def __init__(
        self, user_id: int = 999999, first_name: str = "Alice", username: str = "alice"
    ) -> None:
        self.id = user_id
        self.first_name = first_name
        self.username = username


class MockTelethonMessage:
    """Mock Telethon message entity."""

    def __init__(
        self,
        msg_id: int,
        message: str | None,
        date: datetime | None = None,
        action: Any | None = None,
        forward: Any | None = None,
    ) -> None:
        self.id = msg_id
        self.message = message
        self.date = date or datetime(2024, 6, 1, 12, 0, 0, tzinfo=UTC)
        self.action = action
        self.forward = forward
        self.download_media = MagicMock(
            side_effect=RuntimeError("download_media should NEVER be called!")
        )


@pytest.fixture
def mock_client() -> MagicMock:
    """Create a mock TelethonClient."""
    client = MagicMock()
    client.is_connected = MagicMock(return_value=True)
    client.connect = AsyncMock()
    client.disconnect = AsyncMock()
    return client


class TestTelegramLiveCollectorChannelValidation:
    """Tests for public broadcast channel validation and error handling."""

    @pytest.mark.asyncio
    async def test_resolve_valid_public_broadcast_channel(self, mock_client: MagicMock) -> None:
        entity = MockChannelEntity(channel_id=1001, title="Telegram News", username="telegram")
        mock_client.get_entity = AsyncMock(return_value=entity)

        collector = TelegramLiveCollector(client=mock_client)
        resolved_entity, ctx = await collector.resolve_channel_context("@telegram")

        assert resolved_entity == entity
        assert ctx.channel_id == "1001"
        assert ctx.title == "Telegram News"
        assert ctx.username == "telegram"
        assert ctx.construct_message_url(42) == "https://t.me/telegram/42"

    @pytest.mark.asyncio
    async def test_resolve_collectible_usernames_channel(self, mock_client: MagicMock) -> None:
        """Test channel with collectible usernames list when username attribute is None."""
        u1 = MagicMock(username="durov", active=True)
        u2 = MagicMock(username="paul", active=True)
        entity = MockChannelEntity(
            channel_id=1002, title="Pavel Durov", username=None, usernames=[u1, u2]
        )
        mock_client.get_entity = AsyncMock(return_value=entity)

        collector = TelegramLiveCollector(client=mock_client)
        resolved_entity, ctx = await collector.resolve_channel_context("@durov")

        assert resolved_entity == entity
        assert ctx.channel_id == "1002"
        assert ctx.title == "Pavel Durov"
        assert ctx.username == "durov"
        assert ctx.construct_message_url(100) == "https://t.me/durov/100"

    @pytest.mark.asyncio
    async def test_reject_user_account(self, mock_client: MagicMock) -> None:
        user_entity = MockUserEntity()
        mock_client.get_entity = AsyncMock(return_value=user_entity)

        collector = TelegramLiveCollector(client=mock_client)
        with pytest.raises(ChannelNotBroadcastError, match="user account"):
            await collector.resolve_channel_context("@alice")

    @pytest.mark.asyncio
    async def test_reject_megagroup(self, mock_client: MagicMock) -> None:
        group_entity = MockChannelEntity(broadcast=False, megagroup=True, username="dev_chat")
        mock_client.get_entity = AsyncMock(return_value=group_entity)

        collector = TelegramLiveCollector(client=mock_client)
        with pytest.raises(ChannelNotBroadcastError, match="megagroup"):
            await collector.resolve_channel_context("@dev_chat")

    @pytest.mark.asyncio
    async def test_reject_non_broadcast_channel(self, mock_client: MagicMock) -> None:
        entity = MockChannelEntity(broadcast=False, megagroup=False, username="private_group")
        mock_client.get_entity = AsyncMock(return_value=entity)

        collector = TelegramLiveCollector(client=mock_client)
        with pytest.raises(ChannelNotBroadcastError, match="not a broadcast channel"):
            await collector.resolve_channel_context("@private_group")

    @pytest.mark.asyncio
    async def test_reject_channel_without_public_username(self, mock_client: MagicMock) -> None:
        entity = MockChannelEntity(broadcast=True, username=None)
        mock_client.get_entity = AsyncMock(return_value=entity)

        collector = TelegramLiveCollector(client=mock_client)
        with pytest.raises(ChannelNotBroadcastError, match="lacks a public username"):
            await collector.resolve_channel_context("123456")

    @pytest.mark.asyncio
    async def test_empty_identifier_raises_error(self, mock_client: MagicMock) -> None:
        collector = TelegramLiveCollector(client=mock_client)
        with pytest.raises(ChannelInaccessibleError, match="cannot be empty"):
            await collector.resolve_channel_context("   @  ")

    @pytest.mark.asyncio
    async def test_username_invalid_raises_inaccessible_error(self, mock_client: MagicMock) -> None:
        mock_client.get_entity = AsyncMock(side_effect=UsernameInvalidError(request=None))
        collector = TelegramLiveCollector(client=mock_client)
        with pytest.raises(ChannelInaccessibleError, match="does not exist or username is invalid"):
            await collector.resolve_channel_context("@invalid!!name")

    @pytest.mark.asyncio
    async def test_username_not_occupied_raises_inaccessible_error(
        self, mock_client: MagicMock
    ) -> None:
        mock_client.get_entity = AsyncMock(side_effect=UsernameNotOccupiedError(request=None))
        collector = TelegramLiveCollector(client=mock_client)
        with pytest.raises(ChannelInaccessibleError, match="does not exist"):
            await collector.resolve_channel_context("@non_existent_handle_1234")

    @pytest.mark.asyncio
    async def test_channel_private_raises_inaccessible_error(self, mock_client: MagicMock) -> None:
        mock_client.get_entity = AsyncMock(side_effect=ChannelPrivateError(request=None))
        collector = TelegramLiveCollector(client=mock_client)
        with pytest.raises(ChannelInaccessibleError, match="is private or inaccessible"):
            await collector.resolve_channel_context("@secret_channel")


class TestTelegramLiveCollectorMessageIteration:
    """Tests for message streaming, filtering, normalization, and FloodWait."""

    @pytest.mark.asyncio
    async def test_fetch_messages_with_unicode_and_formatting(self, mock_client: MagicMock) -> None:
        ctx = TelegramChannelContext(channel_id="1001", title="News", username="news")
        entity = MockChannelEntity(channel_id=1001, username="news")

        sample_text = (
            "🚀 Release Alert: SeaSearch v2.0 is live!\n\nSupports: 中文, русский, and العربية."
        )
        raw_msgs = [
            MockTelethonMessage(msg_id=1, message=sample_text),
            MockTelethonMessage(
                msg_id=2, message="Second update with https://seasearch.example.com"
            ),
        ]

        async def _iter_messages(*args: Any, **kwargs: Any):
            for m in raw_msgs:
                yield m

        mock_client.iter_messages = _iter_messages
        collector = TelegramLiveCollector(client=mock_client)

        collected = []
        async for msg in collector.fetch_channel_messages(ctx, limit=10, channel_entity=entity):
            collected.append(msg)

        assert len(collected) == 2
        assert collected[0].message_id == "1"
        assert "🚀 Release Alert" in collected[0].original_text
        assert "中文, русский, and العربية" in collected[0].normalized_text
        assert collected[1].message_id == "2"

        # Verify download_media was NEVER called
        for m in raw_msgs:
            m.download_media.assert_not_called()

    @pytest.mark.asyncio
    async def test_skip_service_messages(self, mock_client: MagicMock) -> None:
        ctx = TelegramChannelContext(channel_id="1001", title="News", username="news")
        entity = MockChannelEntity(channel_id=1001, username="news")

        service_msg = MockTelethonMessage(msg_id=1, message=None, action=object())
        real_msg = MockTelethonMessage(msg_id=2, message="Legitimate channel post.")

        async def _iter_messages(*args: Any, **kwargs: Any):
            yield service_msg
            yield real_msg

        mock_client.iter_messages = _iter_messages
        collector = TelegramLiveCollector(client=mock_client)

        collected = []
        async for msg in collector.fetch_channel_messages(ctx, limit=10, channel_entity=entity):
            collected.append(msg)

        assert len(collected) == 1
        assert collected[0].message_id == "2"

    @pytest.mark.asyncio
    async def test_skip_empty_and_media_only_messages(self, mock_client: MagicMock) -> None:
        ctx = TelegramChannelContext(channel_id="1001", title="News", username="news")
        entity = MockChannelEntity(channel_id=1001, username="news")

        raw_msgs = [
            MockTelethonMessage(msg_id=1, message=None),  # Photo/video without caption
            MockTelethonMessage(msg_id=2, message="   \n  "),  # Pure whitespace
            MockTelethonMessage(msg_id=3, message="Valid photo caption"),  # Photo with text caption
        ]

        async def _iter_messages(*args: Any, **kwargs: Any):
            for m in raw_msgs:
                yield m

        mock_client.iter_messages = _iter_messages
        collector = TelegramLiveCollector(client=mock_client)

        collected = []
        async for msg in collector.fetch_channel_messages(ctx, limit=10, channel_entity=entity):
            collected.append(msg)

        assert len(collected) == 1
        assert collected[0].message_id == "3"
        assert collected[0].original_text == "Valid photo caption"

    @pytest.mark.asyncio
    async def test_enforce_exact_limit(self, mock_client: MagicMock) -> None:
        ctx = TelegramChannelContext(channel_id="1001", title="News", username="news")
        entity = MockChannelEntity(channel_id=1001, username="news")

        raw_msgs = [MockTelethonMessage(msg_id=i, message=f"Post #{i}") for i in range(1, 20)]

        async def _iter_messages(*args: Any, **kwargs: Any):
            for m in raw_msgs:
                yield m

        mock_client.iter_messages = _iter_messages
        collector = TelegramLiveCollector(client=mock_client)

        collected = []
        async for msg in collector.fetch_channel_messages(ctx, limit=5, channel_entity=entity):
            collected.append(msg)

        assert len(collected) == 5

    @pytest.mark.asyncio
    async def test_flood_wait_below_threshold_sleeps_and_retries(
        self, mock_client: MagicMock
    ) -> None:
        entity = MockChannelEntity(channel_id=1001, username="news")
        flood_error = FloodWaitError(request=None)
        flood_error.seconds = 2

        call_count = 0

        async def _get_entity_flaky(handle: str):
            nonlocal call_count
            call_count += 1
            if call_count == 1:
                raise flood_error
            return entity

        mock_client.get_entity = _get_entity_flaky

        collector = TelegramLiveCollector(client=mock_client, max_flood_wait_seconds=10)
        with patch("asyncio.sleep", new_callable=AsyncMock) as mock_sleep:
            resolved_entity, _ = await collector.resolve_channel_context("@news")
            assert resolved_entity == entity
            assert call_count == 2
            mock_sleep.assert_awaited_once_with(2)

    @pytest.mark.asyncio
    async def test_flood_wait_above_threshold_raises_error(self, mock_client: MagicMock) -> None:
        flood_error = FloodWaitError(request=None)
        flood_error.seconds = 500  # Exceeds max_flood_wait_seconds=300

        mock_client.get_entity = AsyncMock(side_effect=flood_error)

        collector = TelegramLiveCollector(client=mock_client, max_flood_wait_seconds=300)
        with pytest.raises(FloodWaitExceededError, match="exceeds maximum allowed"):
            await collector.resolve_channel_context("@news")

    @pytest.mark.asyncio
    async def test_timeout_raises_collector_timeout_error(self, mock_client: MagicMock) -> None:
        async def _slow_rpc(*args: Any, **kwargs: Any):
            await asyncio.sleep(2.0)

        mock_client.get_entity = _slow_rpc

        collector = TelegramLiveCollector(
            client=mock_client,
            request_timeout_seconds=0.05,
            max_retries=1,
        )
        with pytest.raises(CollectorTimeoutError, match="timed out"):
            await collector.resolve_channel_context("@news")

    @pytest.mark.asyncio
    async def test_stream_channel_messages_yields_filtered_and_unfiltered_with_ids(
        self, mock_client: MagicMock
    ) -> None:
        ctx = TelegramChannelContext(channel_id="1001", title="News", username="news")
        entity = MockChannelEntity(channel_id=1001, username="news")

        raw_msgs = [
            MockTelethonMessage(msg_id=10, message="Text post 10"),
            MockTelethonMessage(msg_id=9, message=None, action=object()),  # Service msg
            MockTelethonMessage(msg_id=8, message="   "),                  # Empty msg
            MockTelethonMessage(msg_id=7, message="Text post 7"),
        ]

        async def _iter_messages(*args: Any, **kwargs: Any):
            for m in raw_msgs:
                yield m

        mock_client.iter_messages = _iter_messages
        collector = TelegramLiveCollector(client=mock_client)

        results = []
        async for canonical, raw_id in collector.stream_channel_messages(ctx, limit=10, channel_entity=entity):
            results.append((canonical, raw_id))

        assert len(results) == 4
        # Message 10: Canonical
        assert results[0][0] is not None
        assert results[0][1] == 10
        # Message 9: Service (filtered)
        assert results[1][0] is None
        assert results[1][1] == 9
        # Message 8: Empty (filtered)
        assert results[2][0] is None
        assert results[2][1] == 8
        # Message 7: Canonical
        assert results[3][0] is not None
        assert results[3][1] == 7

    @pytest.mark.asyncio
    async def test_lifecycle_context_manager(self, mock_client: MagicMock) -> None:
        connected = False

        async def _connect():
            nonlocal connected
            connected = True

        async def _disconnect():
            nonlocal connected
            connected = False

        mock_client.is_connected = MagicMock(side_effect=lambda: connected)
        mock_client.connect = AsyncMock(side_effect=_connect)
        mock_client.disconnect = AsyncMock(side_effect=_disconnect)

        collector = TelegramLiveCollector(client=mock_client, manage_client_lifecycle=True)

        async with collector:
            assert connected is True
            mock_client.connect.assert_awaited_once()

        assert connected is False
        mock_client.disconnect.assert_awaited_once()
