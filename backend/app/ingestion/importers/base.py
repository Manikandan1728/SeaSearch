"""
SeaSearch — Abstract Base Importer and Common Extraction Utilities.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Generator
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from backend.app.ingestion.normalization import (
    compute_content_hash,
    is_valid_message_text,
    normalize_text,
)
from backend.app.ingestion.schemas import CanonicalMessage, SourceType, generate_document_id


def extract_text_from_telegram_field(raw_text: Any) -> str:
    """
    Telegram Desktop exports often store text as a string or as a list of
    mixed strings and entity dictionaries (e.g. bold, link, mentions).
    Extract and concatenate all textual content into a single string.
    """
    if isinstance(raw_text, str):
        return raw_text
    if isinstance(raw_text, list):
        parts = []
        for item in raw_text:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict) and "text" in item:
                parts.append(str(item["text"]))
        return "".join(parts)
    if raw_text is None:
        return ""
    return str(raw_text)


def parse_timestamp(raw_val: Any) -> datetime:
    """Parse various timestamp representations into timezone-aware UTC datetime."""
    if isinstance(raw_val, datetime):
        if raw_val.tzinfo is None:
            return raw_val.replace(tzinfo=UTC)
        return raw_val.astimezone(UTC)

    if isinstance(raw_val, (int, float)):
        # Epoch timestamp
        return datetime.fromtimestamp(raw_val, tz=UTC)

    if isinstance(raw_val, str):
        val_str = raw_val.strip()
        # Common ISO variations or Unix epoch string
        if val_str.isdigit():
            return datetime.fromtimestamp(int(val_str), tz=UTC)
        try:
            dt = datetime.fromisoformat(val_str)
            if dt.tzinfo is None:
                return dt.replace(tzinfo=UTC)
            return dt.astimezone(UTC)
        except ValueError:
            pass

    # Fallback to current UTC time if unparseable
    return datetime.now(UTC)


class BaseImporter(ABC):
    """Abstract base class for dataset importers."""

    def __init__(
        self,
        source_type: SourceType = SourceType.SYNTHETIC,
        source_dataset: str = "default",
        default_channel_id: str = "general",
    ) -> None:
        self.source_type = source_type
        self.source_dataset = source_dataset
        self.default_channel_id = default_channel_id

    @abstractmethod
    def iter_records(
        self, file_path: str | Path
    ) -> Generator[CanonicalMessage, None, None]:
        """Stream parsed and validated CanonicalMessage records from the file."""
        pass

    def build_canonical_message(
        self,
        raw_text: Any,
        message_id: Any,
        channel_id: Any | None = None,
        published_at: Any | None = None,
        channel_title: str | None = None,
        channel_username: str | None = None,
        message_url: str | None = None,
        language: str | None = None,
        forward_source: str | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> CanonicalMessage | None:
        """
        Validate, normalize, and construct a CanonicalMessage instance.
        Returns None if text is empty or invalid.
        """
        extracted_text = extract_text_from_telegram_field(raw_text)
        if not is_valid_message_text(extracted_text):
            return None

        normalized = normalize_text(extracted_text)
        content_hash = compute_content_hash(normalized)

        ch_id = str(channel_id).strip() if channel_id else self.default_channel_id
        msg_id = str(message_id).strip()
        pub_dt = parse_timestamp(published_at)

        doc_id = generate_document_id(
            self.source_type,
            self.source_dataset,
            ch_id,
            msg_id,
        )

        return CanonicalMessage(
            document_id=doc_id,
            source_type=self.source_type,
            source_dataset=self.source_dataset,
            channel_id=ch_id,
            message_id=msg_id,
            original_text=extracted_text,
            normalized_text=normalized,
            content_hash=content_hash,
            published_at=pub_dt,
            channel_title=channel_title,
            channel_username=channel_username,
            message_url=message_url,
            language=language,
            forward_source=forward_source,
            metadata=metadata or {},
        )
