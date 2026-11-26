"""
SeaSearch — Isolated Pilot Storage and Checkpoint Adapter.

Provides strictly isolated persistence for real Telegram pilot data, ensuring
complete separation from production databases and vector stores.

Guarantees:
  1. Path Isolation: Explicitly refuses to connect if directed at the production database,
     enforcing Windows case-insensitivity, realpath resolution, and canonical pilot roots.
  2. Idempotency: Uses composite unique constraint (source_type, source_dataset, channel_id, message_id).
  3. FTS5 Sync: Uses existing database triggers (trg_messages_ai, trg_messages_ad, trg_messages_au).
  4. Dual-Track Checkpointing: Distinct semantic markers for forward-sync (newest_id) and
     historical backfill (oldest_id), preventing silent message skips during interrupted crawls.
  5. Transaction Safety: Checkpoints advance atomically in the same transaction as batch inserts.
"""

from __future__ import annotations

import logging
import os
import sqlite3
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field

from backend.app.core.config import Settings, get_settings
from backend.app.ingestion.schemas import CanonicalMessage, IngestionStats
from backend.app.storage.repository import MessageRepository
from backend.app.storage.schema import init_database

logger = logging.getLogger(__name__)


def validate_pilot_db_path(
    pilot_db_path: str | Path,
    settings: Settings | None = None,
) -> Path:
    """
    Validate that the pilot database path is strictly isolated from production.

    Rules:
      1. Memory databases (':memory:') are allowed for testing.
      2. Must be located under the canonical pilot storage root (default: C:\\Dev\\seasearch-data\\pilot)
         or within an isolated test directory containing 'pilot' in its path.
      3. Must not reside inside the production database directory or match the production path.
      4. Windows case-insensitivity, relative paths, path traversal (..), symlinks,
         and junctions are resolved and normalized via os.path.realpath.
      5. File name must NOT be 'seasearch.db'.

    Raises:
        ValueError: If any isolation invariant is violated.
    """
    if str(pilot_db_path) == ":memory:":
        return Path(":memory:")

    settings = settings or get_settings()

    try:
        raw_pilot = Path(pilot_db_path)
        resolved_pilot = Path(os.path.realpath(str(raw_pilot.resolve())))
    except Exception as e:
        raise ValueError(f"Invalid pilot database path '{pilot_db_path}': {e}") from e

    raw_prod = Path(settings.sqlite_db_path)
    resolved_prod = Path(os.path.realpath(str(raw_prod.resolve())))
    resolved_prod_dir = resolved_prod.parent

    pilot_str = str(resolved_pilot).casefold()
    prod_str = str(resolved_prod).casefold()
    prod_dir_str = str(resolved_prod_dir).casefold()

    # 1. Exact path collision check (case-insensitive)
    if pilot_str == prod_str:
        raise ValueError(
            f"CRITICAL SAFETY VIOLATION: Pilot database path '{resolved_pilot}' "
            f"matches the production database path '{resolved_prod}'. "
            "Real Telegram pilot ingestion must operate on an isolated database."
        )

    # 2. Production directory containment check
    if pilot_str.startswith(prod_dir_str + "\\") or pilot_str.startswith(prod_dir_str + "/"):
        raise ValueError(
            f"CRITICAL SAFETY VIOLATION: Pilot database cannot reside inside "
            f"the production database directory: '{resolved_pilot}'."
        )

    # 3. Disallow using production database filename
    if resolved_pilot.name.casefold() == "seasearch.db":
        raise ValueError(
            f"SAFETY VIOLATION: Pilot database cannot use production filename 'seasearch.db': '{resolved_pilot}'."
        )

    # 4. Mandatory pilot directory requirement
    canonical_pilot_root = r"C:\Dev\seasearch-data\pilot".casefold()
    is_under_canonical_root = pilot_str.startswith(
        canonical_pilot_root + "\\"
    ) or pilot_str.startswith(canonical_pilot_root + "/")
    is_test_pilot_dir = "pilot" in [part.casefold() for part in resolved_pilot.parts]

    if not (is_under_canonical_root or is_test_pilot_dir):
        raise ValueError(
            f"SAFETY VIOLATION: Pilot database must reside under the explicit pilot storage directory "
            f"('C:\\Dev\\seasearch-data\\pilot' or an isolated test directory with 'pilot' in path). "
            f"Received: '{resolved_pilot}'."
        )

    return resolved_pilot


def validate_pilot_chroma_path(
    pilot_chroma_path: str | Path,
    collection_name: str | None = None,
    settings: Settings | None = None,
) -> Path:
    """
    Validate that the pilot ChromaDB persistence directory and collection name
    are strictly isolated from production vector storage.

    Rules:
      1. pilot_chroma_path must be non-empty and non-whitespace.
      2. Must be located under the canonical pilot storage root (default: C:\\Dev\\seasearch-data\\pilot)
         or within an isolated test directory containing 'pilot' in its path.
      3. Must not match or reside inside the production ChromaDB directory (settings.chroma_persist_dir).
      4. Must not match or reside inside the production SQLite database directory.
      5. Windows case-insensitivity, relative paths, path traversal (..), symlinks,
         and junctions are resolved and normalized via os.path.realpath.
      6. If collection_name is provided:
         a. Must not match the production collection name (settings.chroma_collection, case-insensitive).
         b. Must be a valid non-empty Chroma collection name (alphanumeric, underscores, hyphens, length 3-63,
            must start and end with an alphanumeric character).
         c. Must contain 'pilot' to guarantee unambiguous pilot provenance.

    Raises:
        ValueError: If any isolation invariant is violated.
    """
    if pilot_chroma_path is None or not str(pilot_chroma_path).strip():
        raise ValueError("Pilot Chroma persistence directory cannot be empty.")

    settings = settings or get_settings()

    try:
        raw_pilot = Path(pilot_chroma_path)
        resolved_pilot = Path(os.path.realpath(str(raw_pilot.resolve())))
    except Exception as e:
        raise ValueError(f"Invalid pilot Chroma persistence path '{pilot_chroma_path}': {e}") from e

    raw_prod_chroma = Path(settings.chroma_persist_dir)
    resolved_prod_chroma = Path(os.path.realpath(str(raw_prod_chroma.resolve())))

    raw_prod_sqlite = Path(settings.sqlite_db_path)
    resolved_prod_sqlite = Path(os.path.realpath(str(raw_prod_sqlite.resolve())))
    resolved_prod_sqlite_dir = resolved_prod_sqlite.parent

    pilot_str = str(resolved_pilot).casefold()
    prod_chroma_str = str(resolved_prod_chroma).casefold()
    prod_sqlite_str = str(resolved_prod_sqlite).casefold()
    prod_sqlite_dir_str = str(resolved_prod_sqlite_dir).casefold()

    # 1. Exact path collision check with production Chroma directory
    if pilot_str == prod_chroma_str:
        raise ValueError(
            f"CRITICAL SAFETY VIOLATION: Pilot Chroma path '{resolved_pilot}' "
            f"matches the production Chroma directory '{resolved_prod_chroma}'. "
            "Real Telegram pilot vector indexing must operate in an isolated Chroma directory."
        )

    # 2. Production Chroma directory containment / overlap checks
    if pilot_str.startswith(prod_chroma_str + "\\") or pilot_str.startswith(prod_chroma_str + "/"):
        raise ValueError(
            f"CRITICAL SAFETY VIOLATION: Pilot Chroma directory cannot reside inside "
            f"the production Chroma directory: '{resolved_pilot}'."
        )
    if prod_chroma_str.startswith(pilot_str + "\\") or prod_chroma_str.startswith(pilot_str + "/"):
        raise ValueError(
            f"CRITICAL SAFETY VIOLATION: Pilot Chroma directory cannot encompass "
            f"the production Chroma directory: '{resolved_pilot}'."
        )

    # 3. Production SQLite directory containment / overlap checks
    if pilot_str == prod_sqlite_str or pilot_str == prod_sqlite_dir_str:
        raise ValueError(
            f"CRITICAL SAFETY VIOLATION: Pilot Chroma path '{resolved_pilot}' "
            f"matches the production SQLite storage path."
        )
    if pilot_str.startswith(prod_sqlite_dir_str + "\\") or pilot_str.startswith(
        prod_sqlite_dir_str + "/"
    ):
        raise ValueError(
            f"CRITICAL SAFETY VIOLATION: Pilot Chroma directory cannot reside inside "
            f"the production SQLite directory: '{resolved_pilot}'."
        )

    # 4. Mandatory pilot directory containment requirement
    canonical_pilot_root = r"C:\Dev\seasearch-data\pilot".casefold()
    is_under_canonical_root = (
        pilot_str.startswith(canonical_pilot_root + "\\")
        or pilot_str.startswith(canonical_pilot_root + "/")
        or pilot_str == canonical_pilot_root
    )
    is_test_pilot_dir = "pilot" in [part.casefold() for part in resolved_pilot.parts]

    if not (is_under_canonical_root or is_test_pilot_dir):
        raise ValueError(
            f"SAFETY VIOLATION: Pilot Chroma directory must reside under the explicit pilot storage directory "
            f"('C:\\Dev\\seasearch-data\\pilot' or an isolated test directory with 'pilot' in path). "
            f"Received: '{resolved_pilot}'."
        )

    # 5. Collection name safety validation
    if collection_name is not None:
        clean_name = collection_name.strip()
        if not clean_name:
            raise ValueError("Pilot collection name cannot be empty.")

        # Reject production collection name
        if clean_name.casefold() == settings.chroma_collection.casefold():
            raise ValueError(
                f"CRITICAL SAFETY VIOLATION: Pilot collection cannot use the production "
                f"collection name '{settings.chroma_collection}'."
            )

        # Standard Chroma collection name constraints
        if len(clean_name) < 3 or len(clean_name) > 63:
            raise ValueError(
                f"Invalid collection name '{clean_name}': length must be between 3 and 63 characters."
            )
        if not clean_name[0].isalnum() or not clean_name[-1].isalnum():
            raise ValueError(
                f"Invalid collection name '{clean_name}': must start and end with an alphanumeric character."
            )
        if not all(c.isalnum() or c in ("_", "-") for c in clean_name):
            raise ValueError(
                f"Invalid collection name '{clean_name}': can only contain alphanumeric characters, underscores, and hyphens."
            )
        if "pilot" not in clean_name.casefold():
            raise ValueError(
                f"SAFETY VIOLATION: Pilot collection name must contain 'pilot' to guarantee isolation. "
                f"Received: '{clean_name}'."
            )

    return resolved_pilot


class ChannelCheckpoint(BaseModel):
    """Tracks durable ingestion progress per channel and dataset."""

    channel_id: str = Field(description="Telegram channel entity ID.")
    source_dataset: str = Field(description="Dataset identifier tag.")
    newest_message_id: int = Field(default=0, description="Highest message ID seen/ingested.")
    oldest_message_id: int = Field(
        default=0, description="Lowest message ID seen/ingested (for backfill)."
    )
    last_seen_message_id: int = Field(
        default=0, description="Most recent message ID processed in stream."
    )
    messages_inserted: int = Field(default=0, description="Total messages committed to SQLite.")
    messages_seen: int = Field(
        default=0, description="Total messages examined (including filtered)."
    )
    last_crawled_at: datetime = Field(description="Timestamp of last successful crawl.")
    crawl_mode: str = Field(
        default="backfill", description="Crawl mode ('backfill' or 'forward_sync')."
    )


class PilotStorageManager:
    """
    Manages isolated SQLite persistence and telemetry for the Telegram pilot.
    """

    def __init__(
        self,
        db_path: str | Path,
        settings: Settings | None = None,
        auto_init: bool = True,
    ) -> None:
        """
        Initialize the pilot storage manager.

        Args:
            db_path: Path to the isolated SQLite file (or ':memory:').
            settings: Application settings for path validation.
            auto_init: Whether to initialize tables and FTS5 triggers immediately.
        """
        if str(db_path) != ":memory:":
            self.db_path = validate_pilot_db_path(db_path, settings)
            self.db_path.parent.mkdir(parents=True, exist_ok=True)
            self._conn = sqlite3.connect(str(self.db_path))
        else:
            self.db_path = Path(":memory:")
            self._conn = sqlite3.connect(":memory:")

        self._conn.row_factory = sqlite3.Row
        self._configure_connection()

        self._repo = MessageRepository(self._conn)

        if auto_init:
            self.ensure_schema()

    def _configure_connection(self) -> None:
        """Set optimal SQLite pragmas for pilot storage."""
        self._conn.execute("PRAGMA foreign_keys = ON;")
        self._conn.execute("PRAGMA journal_mode = WAL;")
        self._conn.execute("PRAGMA busy_timeout = 5000;")

    @property
    def conn(self) -> sqlite3.Connection:
        """Access underlying database connection."""
        return self._conn

    def ensure_schema(self) -> None:
        """Initialize standard tables, indexes, and FTS5 virtual tables with triggers."""
        init_database(self._conn)

    def get_channel_checkpoint(
        self,
        channel_id: str,
        source_dataset: str,
    ) -> ChannelCheckpoint | None:
        """Fetch durable checkpoint for a channel."""
        sql = """
        SELECT channel_id, source_dataset, newest_message_id, oldest_message_id,
               last_seen_message_id, messages_inserted, messages_seen, last_crawled_at, crawl_mode
        FROM channel_checkpoints
        WHERE channel_id = ? AND source_dataset = ?;
        """
        row = self._conn.execute(sql, (str(channel_id), source_dataset)).fetchone()
        if not row:
            return None

        return ChannelCheckpoint(
            channel_id=row["channel_id"],
            source_dataset=row["source_dataset"],
            newest_message_id=int(row["newest_message_id"]),
            oldest_message_id=int(row["oldest_message_id"]),
            last_seen_message_id=int(row["last_seen_message_id"]),
            messages_inserted=int(row["messages_inserted"]),
            messages_seen=int(row["messages_seen"]),
            last_crawled_at=datetime.fromisoformat(row["last_crawled_at"]),
            crawl_mode=row["crawl_mode"],
        )

    def insert_pilot_batch(
        self,
        messages: list[CanonicalMessage],
        channel_id: str,
        source_dataset: str,
        newest_seen: int = 0,
        oldest_seen: int = 0,
        seen_count: int = 0,
        crawl_mode: str = "backfill",
    ) -> tuple[int, int]:
        """
        Atomically insert a batch of canonical messages and advance channel checkpoint.

        Guarantee: Checkpoints advance ONLY after successful database commits.
        If insertion fails, both messages and checkpoints are rolled back together.

        Returns:
            Tuple of (inserted_count, skipped_count)
        """
        now_iso = datetime.now(UTC).isoformat()
        inserted_count = 0
        skipped_count = 0

        with self._conn:
            # 1. Insert message batch idempotently
            if messages:
                inserted_count, skipped_count = self._repo.insert_batch(messages)

            # 2. Advance checkpoint atomically
            if seen_count > 0 or newest_seen > 0 or oldest_seen > 0:
                checkpoint_sql = """
                INSERT INTO channel_checkpoints (
                    channel_id, source_dataset, newest_message_id, oldest_message_id,
                    last_seen_message_id, messages_inserted, messages_seen, last_crawled_at, crawl_mode
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(channel_id, source_dataset) DO UPDATE SET
                    newest_message_id = MAX(channel_checkpoints.newest_message_id, excluded.newest_message_id),
                    oldest_message_id = CASE
                        WHEN channel_checkpoints.oldest_message_id = 0 THEN excluded.oldest_message_id
                        WHEN excluded.oldest_message_id = 0 THEN channel_checkpoints.oldest_message_id
                        ELSE MIN(channel_checkpoints.oldest_message_id, excluded.oldest_message_id)
                    END,
                    last_seen_message_id = excluded.last_seen_message_id,
                    messages_inserted = channel_checkpoints.messages_inserted + excluded.messages_inserted,
                    messages_seen = channel_checkpoints.messages_seen + excluded.messages_seen,
                    last_crawled_at = excluded.last_crawled_at,
                    crawl_mode = excluded.crawl_mode;
                """
                self._conn.execute(
                    checkpoint_sql,
                    (
                        str(channel_id),
                        source_dataset,
                        newest_seen,
                        oldest_seen,
                        oldest_seen if crawl_mode == "backfill" else newest_seen,
                        inserted_count,
                        seen_count,
                        now_iso,
                        crawl_mode,
                    ),
                )

        return inserted_count, skipped_count

    def insert_messages(
        self,
        messages: list[CanonicalMessage],
    ) -> tuple[int, int]:
        """Insert batch of canonical messages without updating checkpoints."""
        return self._repo.insert_batch(messages)

    def record_run(self, stats: IngestionStats) -> None:
        """Record ingestion telemetry in ingestion_runs table."""
        self._repo.record_ingestion_run(stats)

    def count_messages(self, source_dataset: str | None = None) -> int:
        """Count total messages, optionally scoped to a dataset."""
        if source_dataset:
            sql = "SELECT COUNT(*) FROM messages WHERE source_dataset = ?;"
            return self._conn.execute(sql, (source_dataset,)).fetchone()[0]
        return self._repo.count_messages()

    def search_fts(self, query: str, limit: int = 10) -> list[tuple[CanonicalMessage, float]]:
        """Run BM25 lexical query on the pilot messages_fts table."""
        return self._repo.search_fts(query, limit=limit)

    def close(self) -> None:
        """Close database connection."""
        if self._conn:
            self._conn.close()

    def __enter__(self) -> PilotStorageManager:
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self.close()
