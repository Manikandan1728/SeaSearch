"""
SeaSearch — CSV Stream Importer.

Streams CSV records and maps columns to CanonicalMessage schema.
"""

from __future__ import annotations

import csv
from collections.abc import Generator
from pathlib import Path

from backend.app.core.logging import get_logger
from backend.app.ingestion.importers.base import BaseImporter
from backend.app.ingestion.schemas import CanonicalMessage, SourceType

log = get_logger(__name__)


class CSVImporter(BaseImporter):
    """Streams and transforms CSV rows into CanonicalMessage instances."""

    def __init__(
        self,
        source_type: SourceType = SourceType.LICENSED_DATASET,
        source_dataset: str = "csv_dataset",
        default_channel_id: str = "general",
    ) -> None:
        super().__init__(source_type, source_dataset, default_channel_id)

    def iter_records(
        self, file_path: str | Path
    ) -> Generator[CanonicalMessage, None, None]:
        path = Path(file_path)
        if not path.is_file():
            raise FileNotFoundError(f"CSV file not found: {path}")

        row_num = 0
        with open(path, encoding="utf-8", errors="replace", newline="") as f:
            reader = csv.DictReader(f)
            if not reader.fieldnames:
                log.warning("Empty CSV file: %s", path.name)
                return

            for row in reader:
                row_num += 1

                # Locate text column
                raw_text = (
                    row.get("text")
                    or row.get("message")
                    or row.get("content")
                    or row.get("original_text")
                    or row.get("body")
                )

                # Locate ID columns
                msg_id = (
                    row.get("message_id")
                    or row.get("id")
                    or str(row_num)
                )

                ch_id = (
                    row.get("channel_id")
                    or row.get("channel")
                    or self.default_channel_id
                )

                # Locate date
                pub_date = (
                    row.get("published_at")
                    or row.get("date")
                    or row.get("timestamp")
                )

                channel_title = row.get("channel_title") or row.get("channel_name")
                channel_username = row.get("channel_username") or row.get("username")
                message_url = row.get("message_url") or row.get("url")
                language = row.get("language") or row.get("lang")
                forward_source = row.get("forward_source") or row.get("forwarded_from")

                metadata = {}
                for k, v in row.items():
                    if k and k not in {
                        "text", "message", "content", "original_text", "body",
                        "message_id", "id", "channel_id", "channel",
                        "published_at", "date", "timestamp", "channel_title",
                        "channel_name", "channel_username", "username",
                        "message_url", "url", "language", "lang",
                        "forward_source", "forwarded_from"
                    }:
                        metadata[k] = v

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
