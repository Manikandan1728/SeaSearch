"""
SeaSearch — Telethon Ingestion Boundary Interface.

Defines the contract and architectural boundary for future MTProto Telethon
ingestion (Phase 2 Task K).

Separation of Concerns:
  - Telethon client logic handles authentication, FloodWait exponential backoff,
    and raw message iteration.
  - This boundary interface translates raw Telethon message entities into the
    SeaSearch CanonicalMessage schema.
  - The IngestionService receives canonical records and guarantees idempotent
    SQLite and FTS5 persistence.

Note: In Phase 2, this module provides the protocol specification and
type adapters without initiating live network connections.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import AsyncGenerator
from datetime import UTC, datetime
from typing import Any

from backend.app.ingestion.normalization import (
    compute_content_hash,
    is_valid_message_text,
    normalize_text,
)
from backend.app.ingestion.schemas import CanonicalMessage, SourceType, generate_document_id


class RawTelegramMessage(ABC):
    """Protocol representing the subset of Telegram message attributes required by SeaSearch."""
    id: int
    date: datetime
    message: str | None
    edit_date: datetime | None
    forward: Any | None
    post_author: str | None


class TelegramChannelContext:
    """Metadata describing a target Telegram channel."""

    def __init__(
        self,
        channel_id: int | str,
        title: str | None = None,
        username: str | None = None,
        source_dataset: str = "telegram_live",
    ) -> None:
        self.channel_id = str(channel_id).strip()
        self.title = title
        self.username = username.lstrip("@") if username else None
        self.source_dataset = source_dataset

    def construct_message_url(self, message_id: int | str) -> str | None:
        """Construct public t.me link if public username is available."""
        if self.username:
            return f"https://t.me/{self.username}/{message_id}"
        return None


class TelethonMessageAdapter:
    """Converts raw Telethon message objects into CanonicalMessage records."""

    def __init__(self, context: TelegramChannelContext) -> None:
        self.context = context

    def transform(self, raw_msg: Any) -> CanonicalMessage | None:
        """
        Convert a Telethon message entity to CanonicalMessage.
        Returns None if message has no substantive text content.
        """
        # Safely extract text string from Telethon Message object or dict
        if hasattr(raw_msg, "message"):
            raw_text = raw_msg.message
        elif isinstance(raw_msg, dict):
            raw_text = raw_msg.get("text") or raw_msg.get("message")
        else:
            raw_text = str(raw_msg)

        if not raw_text or not is_valid_message_text(raw_text):
            return None

        # Extract message ID
        msg_id_val = getattr(raw_msg, "id", None)
        if msg_id_val is None and isinstance(raw_msg, dict):
            msg_id_val = raw_msg.get("id")
        if msg_id_val is None:
            return None
        msg_id = str(msg_id_val)

        # Extract timestamp
        pub_dt = getattr(raw_msg, "date", None)
        if pub_dt is None and isinstance(raw_msg, dict):
            pub_dt = raw_msg.get("date")
        if not isinstance(pub_dt, datetime):
            pub_dt = datetime.now(UTC)
        elif pub_dt.tzinfo is None:
            pub_dt = pub_dt.replace(tzinfo=UTC)
        else:
            pub_dt = pub_dt.astimezone(UTC)

        normalized = normalize_text(raw_text)
        content_hash = compute_content_hash(normalized)

        # Forward provenance
        fwd_title = None
        forward_obj = getattr(raw_msg, "forward", None)
        if forward_obj:
            fwd_title = getattr(forward_obj, "from_name", None) or "forwarded"

        doc_id = generate_document_id(
            SourceType.TELEGRAM_EXPORT,
            self.context.source_dataset,
            self.context.channel_id,
            msg_id,
        )

        message_url = self.context.construct_message_url(msg_id)

        return CanonicalMessage(
            document_id=doc_id,
            source_type=SourceType.TELEGRAM_EXPORT,
            source_dataset=self.context.source_dataset,
            channel_id=self.context.channel_id,
            message_id=msg_id,
            original_text=raw_text,
            normalized_text=normalized,
            content_hash=content_hash,
            published_at=pub_dt,
            channel_title=self.context.title,
            channel_username=self.context.username,
            message_url=message_url,
            language=None,
            forward_source=fwd_title,
            metadata={"telethon_entity": True},
        )


class ITelegramMessageCollector(ABC):
    """Abstract interface defining the contract for future live Telethon collectors."""

    @abstractmethod
    async def fetch_channel_messages(
        self,
        context: TelegramChannelContext,
        limit: int = 100,
        min_id: int = 0,
    ) -> AsyncGenerator[CanonicalMessage, None]:
        """Stream messages from an authorized channel starting after min_id."""
        pass
