"""
SeaSearch — Canonical Message Schema and Data Validation.

Defines Pydantic v2 data models for canonical message representations,
source ingestion types, and ingestion statistics.
"""

from __future__ import annotations

import re
from datetime import UTC, datetime
from enum import StrEnum
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator


class SourceType(StrEnum):
    """Source classification for message provenance."""
    SYNTHETIC = "synthetic"
    TELEGRAM_EXPORT = "telegram_export"
    LICENSED_DATASET = "licensed_dataset"


def generate_document_id(
    source_type: str | SourceType,
    source_dataset: str,
    channel_id: str,
    message_id: str,
) -> str:
    """
    Generate a deterministic, globally unique document identifier.

    Format: {source_type}:{source_dataset}:{channel_id}:{message_id}
    Sanitizes whitespace to prevent delimiter collisions.
    """
    st_val = source_type.value if isinstance(source_type, SourceType) else str(source_type).strip()
    ds_val = str(source_dataset).strip()
    ch_val = str(channel_id).strip()
    msg_val = str(message_id).strip()

    # Fallback to sanitized colon-separated key
    sanitized = f"{st_val}:{ds_val}:{ch_val}:{msg_val}"
    # Replace whitespace characters
    return re.sub(r"\s+", "_", sanitized)


class CanonicalMessage(BaseModel):
    """
    Canonical validated representation of a message in SeaSearch.

    Used across all ingestors, SQLite storage, FTS5 indexing, and future
    semantic embedding pipelines.
    """
    model_config = ConfigDict(frozen=True, extra="ignore")

    document_id: str = Field(
        ...,
        description="Deterministic document identifier.",
    )
    source_type: SourceType = Field(
        ...,
        description="Provenance classification (synthetic, telegram_export, licensed_dataset).",
    )
    source_dataset: str = Field(
        ...,
        min_length=1,
        description="Identifier of source dataset or batch.",
    )
    channel_id: str = Field(
        ...,
        min_length=1,
        description="Originating channel identifier.",
    )
    message_id: str = Field(
        ...,
        min_length=1,
        description="Message identifier within the source channel.",
    )
    original_text: str = Field(
        ...,
        min_length=1,
        description="Exact raw text content as received from source.",
    )
    normalized_text: str = Field(
        ...,
        min_length=1,
        description="Normalized text used for search indexing and retrieval.",
    )
    content_hash: str = Field(
        ...,
        min_length=64,
        max_length=64,
        description="SHA-256 hexadecimal hash of the normalized content for exact deduplication.",
    )
    published_at: datetime = Field(
        ...,
        description="Original publication timestamp in UTC.",
    )
    ingested_at: datetime = Field(
        default_factory=lambda: datetime.now(UTC),
        description="Timestamp when the message was ingested in UTC.",
    )
    channel_title: str | None = Field(
        default=None,
        description="Human-readable title of the channel.",
    )
    channel_username: str | None = Field(
        default=None,
        description="Public username of the channel without @ prefix.",
    )
    message_url: str | None = Field(
        default=None,
        description="Public URL to original Telegram message if available.",
    )
    language: str | None = Field(
        default=None,
        description="ISO 639-1 language code if detected or declared.",
    )
    forward_source: str | None = Field(
        default=None,
        description="Origin channel/user title if forwarded.",
    )
    metadata: dict[str, Any] = Field(
        default_factory=dict,
        description="Additional approved metadata attributes.",
    )

    @field_validator("published_at", "ingested_at", mode="before")
    @classmethod
    def _ensure_utc_datetime(cls, v: Any) -> datetime:
        """Parse string or naive datetime into a timezone-aware UTC datetime."""
        if isinstance(v, str):
            # Parse ISO formatted string
            try:
                dt = datetime.fromisoformat(v)
            except ValueError as exc:
                raise ValueError(f"Invalid datetime format: {v}") from exc
        elif isinstance(v, datetime):
            dt = v
        else:
            raise ValueError(f"Unsupported datetime type: {type(v)}")

        if dt.tzinfo is None:
            # Assume UTC for naive datetime
            return dt.replace(tzinfo=UTC)
        return dt.astimezone(UTC)

    @field_validator("channel_username", mode="before")
    @classmethod
    def _strip_at_prefix(cls, v: Any) -> str | None:
        if v is None:
            return None
        s = str(v).strip()
        if not s:
            return None
        return s.lstrip("@")

    @field_validator("channel_id", "message_id", mode="before")
    @classmethod
    def _ensure_string_id(cls, v: Any) -> str:
        s = str(v).strip()
        if not s:
            raise ValueError("ID field cannot be empty.")
        return s

    @model_validator(mode="after")
    def _verify_document_id(self) -> CanonicalMessage:
        """Verify that document_id matches the constituent identifiers."""
        expected_id = generate_document_id(
            self.source_type,
            self.source_dataset,
            self.channel_id,
            self.message_id,
        )
        if self.document_id != expected_id:
            object.__setattr__(self, "document_id", expected_id)
        return self


class IngestionStats(BaseModel):
    """Execution summary statistics for an ingestion job."""
    run_id: str
    source_dataset: str
    source_file: str | None = None
    started_at: datetime = Field(default_factory=lambda: datetime.now(UTC))
    completed_at: datetime | None = None
    status: str = "running"
    records_seen: int = 0
    records_inserted: int = 0
    records_updated: int = 0
    records_skipped: int = 0
    records_rejected: int = 0
    exact_duplicates_seen: int = 0
    errors: list[str] = Field(default_factory=list)

    def mark_completed(self, status: str = "completed") -> None:
        self.completed_at = datetime.now(UTC)
        self.status = status

    @property
    def duration_seconds(self) -> float:
        if not self.completed_at:
            return (datetime.now(UTC) - self.started_at).total_seconds()
        return (self.completed_at - self.started_at).total_seconds()

    @property
    def records_per_second(self) -> float:
        secs = self.duration_seconds
        if secs <= 0:
            return float(self.records_seen)
        return round(self.records_seen / secs, 2)
