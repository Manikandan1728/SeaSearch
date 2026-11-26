"""
Unit and integration tests for /api/v1/channels endpoint and MessageRepository.get_distinct_channels.
"""

from __future__ import annotations

import sqlite3
from datetime import UTC, datetime

import pytest
from fastapi.testclient import TestClient

from backend.app.ingestion.schemas import CanonicalMessage, SourceType
from backend.app.main import create_app
from backend.app.storage.database import configure_connection
from backend.app.storage.repository import MessageRepository
from backend.app.storage.schema import apply_migrations


@pytest.fixture
def memory_db():
    conn = sqlite3.connect(":memory:")
    configure_connection(conn)
    apply_migrations(conn)
    yield conn
    conn.close()


def _make_msg(
    msg_id: str = "1",
    text: str = "Sample message text",
    channel_id: str = "chan_1",
    channel_title: str | None = None,
    channel_username: str | None = None,
) -> CanonicalMessage:
    return CanonicalMessage(
        document_id=f"synthetic:test_ds:{channel_id}:{msg_id}",
        source_type=SourceType.SYNTHETIC,
        source_dataset="test_ds",
        channel_id=channel_id,
        message_id=msg_id,
        original_text=text,
        normalized_text=text,
        content_hash="d" * 64,
        published_at=datetime.now(UTC),
        channel_title=channel_title,
        channel_username=channel_username,
    )


def test_get_distinct_channels_empty(memory_db):
    repo = MessageRepository(memory_db)
    channels = repo.get_distinct_channels()
    assert channels == []


def test_get_distinct_channels_populated(memory_db):
    repo = MessageRepository(memory_db)
    msg1 = _make_msg("1", "Hello Python", "chan_python", "Python Channel", "python_hub")
    msg2 = _make_msg("2", "Asyncio tips", "chan_python", "Python Channel", "python_hub")
    msg3 = _make_msg("3", "Docker compose", "chan_devops", "DevOps Channel", "devops_hub")

    repo.insert_message(msg1)
    repo.insert_message(msg2)
    repo.insert_message(msg3)

    channels = repo.get_distinct_channels()
    assert len(channels) == 2
    # Ordered by message count descending
    assert channels[0]["channel_id"] == "chan_python"
    assert channels[0]["channel_title"] == "Python Channel"
    assert channels[0]["channel_username"] == "python_hub"
    assert channels[0]["message_count"] == 2

    assert channels[1]["channel_id"] == "chan_devops"
    assert channels[1]["channel_title"] == "DevOps Channel"
    assert channels[1]["message_count"] == 1


def test_api_channels_endpoint():
    app = create_app()
    client = TestClient(app)
    response = client.get("/api/v1/channels")
    assert response.status_code == 200
    data = response.json()
    assert "total_channels" in data
    assert "channels" in data
    assert isinstance(data["channels"], list)
    if data["channels"]:
        ch = data["channels"][0]
        assert "channel_id" in ch
        assert "channel_title" in ch
        assert "message_count" in ch
