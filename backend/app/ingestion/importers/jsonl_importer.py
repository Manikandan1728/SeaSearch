"""
SeaSearch — JSON Lines (JSONL) Stream Importer.

Efficiently streams line-delimited JSON records without loading the full
dataset into memory.
"""

from __future__ import annotations

import json
from collections.abc import Generator
from pathlib import Path

from backend.app.core.logging import get_logger
from backend.app.ingestion.importers.base import BaseImporter
from backend.app.ingestion.schemas import CanonicalMessage, SourceType

log = get_logger(__name__)


class JSONLImporter(BaseImporter):
    """Streams and transforms JSONL records into CanonicalMessage instances."""

    def __init__(
        self,
        source_type: SourceType = SourceType.SYNTHETIC,
        source_dataset: str = "jsonl_dataset",
        default_channel_id: str = "general",
    ) -> None:
        super().__init__(source_type, source_dataset, default_channel_id)

    def iter_records(
        self, file_path: str | Path
    ) -> Generator[CanonicalMessage, None, None]:
        path = Path(file_path)
        if not path.is_file():
            raise FileNotFoundError(f"JSONL file not found: {path}")

        line_num = 0
        with open(path, encoding="utf-8") as f:
            for line in f:
                line_num += 1
                stripped = line.strip()
                if not stripped:
                    continue

                try:
                    record = json.loads(stripped)
                except json.JSONDecodeError as exc:
                    log.warning("Skipping malformed JSON at %s:%d: %s", path.name, line_num, exc)
                    continue

                # Extract text
                raw_text = (
                    record.get("text")
                    or record.get("message")
                    or record.get("content")
                    or record.get("original_text")
                )

                # Extract IDs
                msg_id = (
                    record.get("message_id")
                    or record.get("id")
                    or str(line_num)
                )

                ch_id = (
                    record.get("channel_id")
                    or record.get("channel")
                    or self.default_channel_id
                )

                # Extract date
                pub_date = (
                    record.get("published_at")
                    or record.get("date")
                    or record.get("timestamp")
                )

                # Extract metadata
                channel_title = record.get("channel_title") or record.get("channel_name")
                channel_username = record.get("channel_username") or record.get("username")
                message_url = record.get("message_url") or record.get("url")
                language = record.get("language") or record.get("lang")
                forward_source = record.get("forward_source") or record.get("forwarded_from")

                metadata = record.get("metadata") or {}
                if not isinstance(metadata, dict):
                    metadata = {}

                # Include any custom fields in metadata
                extra_keys = set(record.keys()) - {
                    "text", "message", "content", "original_text", "normalized_text",
                    "message_id", "id", "channel_id", "channel", "published_at", "date",
                    "timestamp", "channel_title", "channel_name", "channel_username",
                    "username", "message_url", "url", "language", "lang", "forward_source",
                    "forwarded_from", "metadata", "content_hash", "document_id",
                    "source_type", "source_dataset", "ingested_at"
                }
                for k in extra_keys:
                    metadata[k] = record[k]

                canonical = self.build_canonical_message(
                    raw_text=raw_text,
                    message_id=msg_id,
                    channel_id=ch_id,
                    published_at=pub_date,
                    channel_title=channel_title,
                    channel_username=channel_username,
                    message_url=message_url,
                    language=language,
                    forward_source=forward_source,
                    metadata=metadata,
                )

                if canonical:
                    yield canonical
