"""
SeaSearch — Database Schema, Migrations, and FTS5 Index Definitions.

Architecture Decision:
We implement an **external-content FTS5 table** backed by the `messages` table.
Trade-off:
  - External content eliminates duplicate text storage, reducing disk space consumption
    by ~40% while preserving SQLite rowid pointers.
  - Three database triggers (AFTER INSERT, AFTER UPDATE, AFTER DELETE) guarantee atomic,
    lossless synchronization between relational storage and the lexical search index.
"""

from __future__ import annotations

import sqlite3
from datetime import UTC, datetime
from typing import Any

from backend.app.core.logging import get_logger

log = get_logger(__name__)

# Current schema version
LATEST_SCHEMA_VERSION = 3


MIGRATIONS: list[tuple[int, str, str]] = [
    (
        1,
        "initial_schema_and_fts5",
        """
        -- 1. Migration metadata tracking
        CREATE TABLE IF NOT EXISTS schema_migrations (
            version INTEGER PRIMARY KEY,
            name TEXT NOT NULL,
            applied_at TEXT NOT NULL
        );

        -- 2. Core messages storage
        CREATE TABLE IF NOT EXISTS messages (
            rowid INTEGER PRIMARY KEY AUTOINCREMENT,
            document_id TEXT NOT NULL UNIQUE,
            source_type TEXT NOT NULL,
            source_dataset TEXT NOT NULL,
            channel_id TEXT NOT NULL,
            message_id TEXT NOT NULL,
            original_text TEXT NOT NULL,
            normalized_text TEXT NOT NULL,
            content_hash TEXT NOT NULL,
            published_at TEXT NOT NULL,
            ingested_at TEXT NOT NULL,
            channel_title TEXT,
            channel_username TEXT,
            message_url TEXT,
            language TEXT,
            forward_source TEXT,
            metadata_json TEXT DEFAULT '{}',
            CONSTRAINT uq_source_message UNIQUE (source_type, source_dataset, channel_id, message_id)
        );

        -- Relational indexes
        CREATE INDEX IF NOT EXISTS idx_messages_channel_id ON messages(channel_id);
        CREATE INDEX IF NOT EXISTS idx_messages_published_at ON messages(published_at);
        CREATE INDEX IF NOT EXISTS idx_messages_content_hash ON messages(content_hash);
        CREATE INDEX IF NOT EXISTS idx_messages_source_dataset ON messages(source_dataset);

        -- 3. Ingestion runs tracking
        CREATE TABLE IF NOT EXISTS ingestion_runs (
            run_id TEXT PRIMARY KEY,
            source_dataset TEXT NOT NULL,
            source_file TEXT,
            started_at TEXT NOT NULL,
            completed_at TEXT,
            status TEXT NOT NULL,
            records_seen INTEGER DEFAULT 0,
            records_inserted INTEGER DEFAULT 0,
            records_updated INTEGER DEFAULT 0,
            records_skipped INTEGER DEFAULT 0,
            records_rejected INTEGER DEFAULT 0,
            exact_duplicates_seen INTEGER DEFAULT 0,
            error_summary TEXT
        );

        -- 4. External-Content FTS5 Virtual Table
        CREATE VIRTUAL TABLE IF NOT EXISTS messages_fts USING fts5(
            normalized_text,
            content='messages',
            content_rowid='rowid',
            tokenize='unicode61 tokenchars ''-'''
        );

        -- Synchronization Triggers: Insert
        CREATE TRIGGER IF NOT EXISTS trg_messages_ai AFTER INSERT ON messages BEGIN
            INSERT INTO messages_fts(rowid, normalized_text)
            VALUES (new.rowid, new.normalized_text);
        END;

        -- Synchronization Triggers: Delete
        CREATE TRIGGER IF NOT EXISTS trg_messages_ad AFTER DELETE ON messages BEGIN
            INSERT INTO messages_fts(messages_fts, rowid, normalized_text)
            VALUES ('delete', old.rowid, old.normalized_text);
        END;

        -- Synchronization Triggers: Update
        CREATE TRIGGER IF NOT EXISTS trg_messages_au AFTER UPDATE ON messages BEGIN
            INSERT INTO messages_fts(messages_fts, rowid, normalized_text)
            VALUES ('delete', old.rowid, old.normalized_text);
            INSERT INTO messages_fts(rowid, normalized_text)
            VALUES (new.rowid, new.normalized_text);
        END;
        """,
    ),
    (
        2,
        "embedding_checkpoints",
        """
        -- 5. Embedding index checkpoints
        CREATE TABLE IF NOT EXISTS embedding_checkpoints (
            collection_name TEXT PRIMARY KEY,
            last_rowid INTEGER DEFAULT 0,
            last_document_id TEXT,
            fingerprint TEXT NOT NULL,
            total_indexed INTEGER DEFAULT 0,
            last_updated_at TEXT NOT NULL
        );
        """,
    ),
    (
        3,
        "channel_checkpoints",
        """
        -- 6. Telegram channel ingestion checkpoints
        CREATE TABLE IF NOT EXISTS channel_checkpoints (
            channel_id TEXT NOT NULL,
            source_dataset TEXT NOT NULL,
            newest_message_id INTEGER NOT NULL DEFAULT 0,
            oldest_message_id INTEGER NOT NULL DEFAULT 0,
            last_seen_message_id INTEGER NOT NULL DEFAULT 0,
            messages_inserted INTEGER NOT NULL DEFAULT 0,
            messages_seen INTEGER NOT NULL DEFAULT 0,
            last_crawled_at TEXT NOT NULL,
            crawl_mode TEXT NOT NULL DEFAULT 'backfill',
            PRIMARY KEY (channel_id, source_dataset)
        );
        """,
    ),
]


def get_applied_migrations(conn: sqlite3.Connection) -> dict[int, str]:
    """Return dictionary of applied migration versions and their names."""
    # Check if schema_migrations table exists
    has_table = conn.execute(
        "SELECT 1 FROM sqlite_master WHERE type='table' AND name='schema_migrations'"
    ).fetchone()

    if not has_table:
        return {}

    rows = conn.execute("SELECT version, name FROM schema_migrations ORDER BY version").fetchall()
    return {row[0]: row[1] for row in rows}


def apply_migrations(conn: sqlite3.Connection) -> int:
    """
    Apply any unapplied schema migrations in sequential order.

    Returns:
        Number of newly applied migrations.
    """
    applied = get_applied_migrations(conn)
    newly_applied = 0

    for version, name, ddl_script in MIGRATIONS:
        if version not in applied:
            log.info("Applying database migration %d: %s", version, name)
            conn.executescript(ddl_script)
            now_iso = datetime.now(UTC).isoformat()
            conn.execute(
                "INSERT INTO schema_migrations (version, name, applied_at) VALUES (?, ?, ?)",
                (version, name, now_iso),
            )
            conn.commit()
            newly_applied += 1

    return newly_applied


def init_database(conn: sqlite3.Connection) -> None:
    """Idempotently initialize all database tables and triggers."""
    apply_migrations(conn)


def rebuild_fts_index(conn: sqlite3.Connection) -> None:
    """Rebuild the external-content FTS5 search index from scratch."""
    conn.execute("INSERT INTO messages_fts(messages_fts) VALUES('rebuild')")
    conn.commit()


def verify_database_integrity(conn: sqlite3.Connection) -> dict[str, Any]:
    """
    Run comprehensive SQLite and FTS5 integrity checks.

    Returns:
        dict reporting status of SQLite integrity, foreign keys, and FTS5 index.
    """
    # 1. SQLite integrity check
    integrity_rows = conn.execute("PRAGMA integrity_check").fetchall()
    sqlite_ok = len(integrity_rows) == 1 and integrity_rows[0][0] == "ok"

    # 2. Foreign keys check
    fk_violations = conn.execute("PRAGMA foreign_key_check").fetchall()
    fk_ok = len(fk_violations) == 0

    # 3. FTS5 index integrity check
    fts_ok = True
    fts_error = None
    try:
        conn.execute("INSERT INTO messages_fts(messages_fts) VALUES('integrity-check')")
    except sqlite3.OperationalError as exc:
        fts_ok = False
        fts_error = str(exc)

    # 4. Message counts vs FTS5 counts
    msg_count = conn.execute("SELECT count(*) FROM messages").fetchone()[0]
    fts_count = conn.execute("SELECT count(*) FROM messages_fts").fetchone()[0]
    counts_match = msg_count == fts_count

    return {
        "sqlite_integrity_ok": sqlite_ok,
        "foreign_keys_ok": fk_ok,
        "fts5_integrity_ok": fts_ok,
        "fts5_error": fts_error,
        "message_count": msg_count,
        "fts_indexed_count": fts_count,
        "counts_synchronized": counts_match,
        "all_healthy": sqlite_ok and fk_ok and fts_ok and counts_match,
    }
