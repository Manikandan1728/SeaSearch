"""
SeaSearch — Standard JSON and Telegram Desktop Export Importer.

Supports:
  1. Plain JSON list of records: `[ {...}, {...} ]`
  2. Official Telegram Desktop JSON export structure:
     `{"name": "...", "id": ..., "messages": [ {...}, ... ]}`
"""

from __future__ import annotations

import json
from collections.abc import Generator
from pathlib import Path

from backend.app.core.logging import get_logger
from backend.app.ingestion.importers.base import BaseImporter
from backend.app.ingestion.schemas import CanonicalMessage, SourceType

log = get_logger(__name__)


class JSONImporter(BaseImporter):
    """Parses JSON files and extracts CanonicalMessage instances."""

    def __init__(
        self,
        source_type: SourceType = SourceType.TELEGRAM_EXPORT,
        source_dataset: str = "json_export",
        default_channel_id: str = "general",
    ) -> None:
        super().__init__(source_type, source_dataset, default_channel_id)

    def iter_records(
        self, file_path: str | Path
    ) -> Generator[CanonicalMessage, None, None]:
        path = Path(file_path)
        if not path.is_file():
            raise FileNotFoundError(f"JSON file not found: {path}")

        with open(path, encoding="utf-8") as f:
            data = json.load(f)

        channel_title = None
        channel_id = self.default_channel_id

        # Check if this is a Telegram Desktop Export dictionary
        if isinstance(data, dict):
            channel_title = data.get("name")
            if "id" in data:
                channel_id = str(data["id"])

            messages_list = data.get("messages", [])
        elif isinstance(data, list):
            messages_list = data
        else:
            log.warning("Unrecognized JSON root structure in %s", path.name)
            return

        for idx, item in enumerate(messages_list, start=1):
            if not isinstance(item, dict):
                continue

            # Telegram Desktop export skips service notifications (e.g. action="pin_message")
            if item.get("type") == "service":
                continue

            raw_text = (
                item.get("text")
                or item.get("message")
                or item.get("content")
                or item.get("original_text")
            )

            msg_id = item.get("id") or item.get("message_id") or str(idx)
            rec_channel_id = item.get("channel_id") or channel_id
            pub_date = item.get("date") or item.get("published_at") or item.get("timestamp")

            rec_channel_title = item.get("channel_title") or channel_title
            channel_username = item.get("channel_username") or item.get("username")
            message_url = item.get("message_url") or item.get("url")
            language = item.get("language") or item.get("lang")
            forward_source = item.get("forward_source") or item.get("forwarded_from")

            metadata = item.get("metadata") or {}
            if not isinstance(metadata, dict):
                metadata = {}

            canonical = self.build_canonical_message(
                raw_text=raw_text,
                message_id=msg_id,
                channel_id=rec_channel_id,
                published_at=pub_date,
                channel_title=rec_channel_title,
                channel_username=channel_username,
                message_url=message_url,
                language=language,
                forward_source=forward_source,
                metadata=metadata,
            )

            if canonical:
                yield canonical
