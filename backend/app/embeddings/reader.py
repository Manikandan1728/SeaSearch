"""
SeaSearch — SQLite Message Reader for Batch Vector Indexing.

Implements memory-bounded keyset pagination over SQLite canonical messages.
"""

from __future__ import annotations

import logging
import sqlite3
from collections.abc import Generator

from backend.app.ingestion.schemas import CanonicalMessage
from backend.app.storage.repository import MessageRepository

logger = logging.getLogger(__name__)


class MessageReader:
    """
    Reads batches of canonical messages from SQLite using rowid keyset pagination.
    """

    def __init__(self, conn: sqlite3.Connection) -> None:
        self._repo = MessageRepository(conn)

    def iter_batches(
        self,
        batch_size: int = 100,
        start_rowid: int = 0,
        limit: int | None = None,
    ) -> Generator[list[tuple[int, CanonicalMessage]], None, None]:
        """
        Yield batches of (rowid, CanonicalMessage) until all messages or limit reached.
        """
        current_rowid = start_rowid
        total_yielded = 0

        while True:
            fetch_size = batch_size
            if limit is not None:
                remaining = limit - total_yielded
                if remaining <= 0:
                    break
                fetch_size = min(batch_size, remaining)

            batch = self._repo.get_messages_keyset(after_rowid=current_rowid, limit=fetch_size)
            if not batch:
                break

            yield batch
            total_yielded += len(batch)
            current_rowid = batch[-1][0]

            if limit is not None and total_yielded >= limit:
                break
