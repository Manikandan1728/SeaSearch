"""
backend/tests/test_telethon_boundary.py — Unit tests for TelethonMessageAdapter.
"""

from __future__ import annotations

from datetime import UTC, datetime
from unittest.mock import MagicMock

from backend.app.ingestion.telethon_boundary import (
    TelegramChannelContext,
    TelethonMessageAdapter,
)


class TestTelethonMessageAdapter:
    def test_url_construction(self) -> None:
        context = TelegramChannelContext(
            channel_id="12345678",
            title="Python News",
            username="python_news_feed",
        )
        url = context.construct_message_url(42)
        assert url == "https://t.me/python_news_feed/42"

    def test_url_construction_without_username(self) -> None:
        context = TelegramChannelContext(
            channel_id="12345678",
            title="Private Channel",
            username=None,
        )
        assert context.construct_message_url(42) is None

    def test_transform_telethon_mock_object(self) -> None:
        context = TelegramChannelContext(
            channel_id="999888",
            title="Dev Channel",
            username="dev_feed",
            source_dataset="tg_live_test",
        )
        adapter = TelethonMessageAdapter(context)

        # Mock a Telethon Message object
        mock_msg = MagicMock()
        mock_msg.id = 55
        mock_msg.message = "Breaking: Python 3.11 released with significant performance improvements!"
        mock_msg.date = datetime(2024, 5, 10, 11, 0, 0, tzinfo=UTC)
        mock_msg.forward = None

        canonical = adapter.transform(mock_msg)
        assert canonical is not None
        assert canonical.message_id == "55"
        assert canonical.channel_id == "999888"
        assert canonical.channel_title == "Dev Channel"
        assert canonical.message_url == "https://t.me/dev_feed/55"
        assert "Python 3.11" in canonical.normalized_text

    def test_transform_empty_telethon_message_returns_none(self) -> None:
        context = TelegramChannelContext(channel_id="101")
        adapter = TelethonMessageAdapter(context)

        mock_msg = MagicMock()
        mock_msg.id = 56
        mock_msg.message = "   "
        mock_msg.date = datetime.now(UTC)

        assert adapter.transform(mock_msg) is None
