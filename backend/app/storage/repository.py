"""
SeaSearch — Message and Ingestion Storage Repository.

Provides data access patterns for messages, exact-duplicate queries,
FTS5 lexical matching, and ingestion run telemetry.
"""

from __future__ import annotations

import json
import re
import sqlite3
from typing import Any

from backend.app.ingestion.schemas import CanonicalMessage, IngestionStats, SourceType


def _sanitize_fts_query(query: str) -> str:
    """
    Sanitize raw search input to prevent FTS5 syntax errors.
    Removes syntax operators like ^, ~, *, (, ), and trailing colons.
    """
    cleaned = re.sub(r'[\*\^\~\(\)\:"]', " ", query).strip()
    # Normalize spaces
    cleaned = re.sub(r"\s+", " ", cleaned)
    return cleaned


class MessageRepository:
    """Repository managing message persistence, search, and metrics."""

    def __init__(self, conn: sqlite3.Connection) -> None:
        self.conn = conn

    def insert_message(self, msg: CanonicalMessage) -> bool:
        """
        Insert a canonical message.

        Returns:
            True if inserted, False if record already exists (idempotency).
        """
        sql = """
        INSERT INTO messages (
            document_id, source_type, source_dataset, channel_id, message_id,
            original_text, normalized_text, content_hash, published_at, ingested_at,
            channel_title, channel_username, message_url, language, forward_source,
            metadata_json
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        ON CONFLICT (source_type, source_dataset, channel_id, message_id) DO NOTHING;
        """
        cursor = self.conn.execute(
            sql,
            (
                msg.document_id,
                msg.source_type.value,
                msg.source_dataset,
                msg.channel_id,
                msg.message_id,
                msg.original_text,
                msg.normalized_text,
                msg.content_hash,
                msg.published_at.isoformat(),
                msg.ingested_at.isoformat(),
                msg.channel_title,
                msg.channel_username,
                msg.message_url,
                msg.language,
                msg.forward_source,
                json.dumps(msg.metadata),
            ),
        )
        return cursor.rowcount > 0

    def insert_batch(
        self, messages: list[CanonicalMessage]
    ) -> tuple[int, int]:
        """
        Insert a batch of messages within an explicit transaction.

        Returns:
            tuple of (inserted_count, skipped_count).
        """
        if not messages:
            return 0, 0

        inserted = 0
        skipped = 0

        sql = """
        INSERT INTO messages (
            document_id, source_type, source_dataset, channel_id, message_id,
            original_text, normalized_text, content_hash, published_at, ingested_at,
            channel_title, channel_username, message_url, language, forward_source,
            metadata_json
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        ON CONFLICT (source_type, source_dataset, channel_id, message_id) DO NOTHING;
        """

        params = [
            (
                m.document_id,
                m.source_type.value,
                m.source_dataset,
                m.channel_id,
                m.message_id,
                m.original_text,
                m.normalized_text,
                m.content_hash,
                m.published_at.isoformat(),
                m.ingested_at.isoformat(),
                m.channel_title,
                m.channel_username,
                m.message_url,
                m.language,
                m.forward_source,
                json.dumps(m.metadata),
            )
            for m in messages
        ]

        with self.conn:
            cursor = self.conn.executemany(sql, params)
            # rowcount from executemany in sqlite3 can be total affected rows
            # We can also compute skipped by checking rowcount vs total
            if cursor.rowcount >= 0:
                inserted = cursor.rowcount
                skipped = len(messages) - inserted
            else:
                inserted = len(messages)
                skipped = 0

        return inserted, skipped

    def get_by_document_id(self, document_id: str) -> CanonicalMessage | None:
        """Fetch a single message by its unique document_id."""
        sql = "SELECT * FROM messages WHERE document_id = ?;"
        row = self.conn.execute(sql, (document_id,)).fetchone()
        if not row:
            return None
        return self._row_to_model(row)

    def delete_by_document_id(self, document_id: str) -> bool:
        """Delete a message by document_id (triggers automatically update FTS5)."""
        with self.conn:
            cursor = self.conn.execute(
                "DELETE FROM messages WHERE document_id = ?;", (document_id,)
            )
            return cursor.rowcount > 0

    def get_exact_duplicates(self, content_hash: str) -> list[CanonicalMessage]:
        """Fetch all messages sharing the exact same content_hash."""
        sql = "SELECT * FROM messages WHERE content_hash = ? ORDER BY published_at ASC;"
        rows = self.conn.execute(sql, (content_hash,)).fetchall()
        return [self._row_to_model(r) for r in rows]

    def count_exact_duplicate_groups(self) -> int:
        """Count how many content hashes are shared by 2 or more distinct messages."""
        sql = """
        SELECT count(*) FROM (
            SELECT content_hash FROM messages GROUP BY content_hash HAVING count(*) > 1
        );
        """
        return self.conn.execute(sql).fetchone()[0]

    def count_messages(self) -> int:
        """Total number of messages currently stored."""
        return self.conn.execute("SELECT count(*) FROM messages;").fetchone()[0]

    def search_fts(self, query: str, limit: int = 50) -> list[tuple[CanonicalMessage, float]]:
        """
        Execute an FTS5 BM25 match query.

        Returns:
            list of (CanonicalMessage, bm25_score) ordered ascending by bm25 score
            (lower/more negative = better relevance match).
        """
        sanitized = _sanitize_fts_query(query)
        if not sanitized:
            return []

        sql = """
        SELECT m.*, bm25(messages_fts) AS bm25_score
        FROM messages_fts f
        JOIN messages m ON f.rowid = m.rowid
        WHERE messages_fts MATCH ?
        ORDER BY bm25_score ASC
        LIMIT ?;
        """
        try:
            rows = self.conn.execute(sql, (sanitized, limit)).fetchall()
        except sqlite3.OperationalError:
            # Fallback for malformed phrase queries
            return []

        results: list[tuple[CanonicalMessage, float]] = []
        for r in rows:
            msg = self._row_to_model(r)
            score = float(r["bm25_score"])
            results.append((msg, score))
        return results

    def record_ingestion_run(self, stats: IngestionStats) -> None:
        """Record or update ingestion run telemetry in the database."""
        sql = """
        INSERT INTO ingestion_runs (
            run_id, source_dataset, source_file, started_at, completed_at, status,
            records_seen, records_inserted, records_updated, records_skipped,
            records_rejected, exact_duplicates_seen, error_summary
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        ON CONFLICT(run_id) DO UPDATE SET
            completed_at = excluded.completed_at,
            status = excluded.status,
            records_seen = excluded.records_seen,
            records_inserted = excluded.records_inserted,
            records_updated = excluded.records_updated,
            records_skipped = excluded.records_skipped,
            records_rejected = excluded.records_rejected,
            exact_duplicates_seen = excluded.exact_duplicates_seen,
            error_summary = excluded.error_summary;
        """
        err_str = "\n".join(stats.errors[:50]) if stats.errors else None
        comp_str = stats.completed_at.isoformat() if stats.completed_at else None

        with self.conn:
            self.conn.execute(
                sql,
                (
                    stats.run_id,
                    stats.source_dataset,
                    stats.source_file,
                    stats.started_at.isoformat(),
                    comp_str,
                    stats.status,
                    stats.records_seen,
                    stats.records_inserted,
                    stats.records_updated,
                    stats.records_skipped,
                    stats.records_rejected,
                    stats.exact_duplicates_seen,
                    err_str,
                ),
            )

    def get_corpus_statistics(self) -> dict[str, Any]:
        """Compute aggregated corpus metrics for verification reports."""
        total_msgs = self.count_messages()
        if total_msgs == 0:
            return {
                "total_messages": 0,
                "unique_channels": 0,
                "unique_datasets": 0,
                "source_types": {},
                "languages": {},
                "date_min": None,
                "date_max": None,
                "avg_length": 0,
                "min_length": 0,
                "max_length": 0,
                "duplicate_groups": 0,
            }

        channels_count = self.conn.execute(
            "SELECT count(DISTINCT channel_id) FROM messages"
        ).fetchone()[0]

        datasets_count = self.conn.execute(
            "SELECT count(DISTINCT source_dataset) FROM messages"
        ).fetchone()[0]

        source_types = dict(
            self.conn.execute(
                "SELECT source_type, count(*) FROM messages GROUP BY source_type"
            ).fetchall()
        )

        languages = dict(
            self.conn.execute(
                "SELECT COALESCE(language, 'unknown'), count(*) FROM messages GROUP BY language"
            ).fetchall()
        )

        dates = self.conn.execute(
            "SELECT min(published_at), max(published_at) FROM messages"
        ).fetchone()

        lengths = self.conn.execute(
            "SELECT avg(length(normalized_text)), min(length(normalized_text)), max(length(normalized_text)) FROM messages"
        ).fetchone()

        dup_groups = self.count_exact_duplicate_groups()

        return {
            "total_messages": total_msgs,
            "unique_channels": channels_count,
            "unique_datasets": datasets_count,
            "source_types": source_types,
            "languages": languages,
            "date_min": dates[0],
            "date_max": dates[1],
            "avg_length": round(lengths[0] or 0, 1),
            "min_length": lengths[1] or 0,
            "max_length": lengths[2] or 0,
            "duplicate_groups": dup_groups,
        }

    def get_distinct_channels(self) -> list[dict[str, Any]]:
        """
        Retrieve distinct channels with titles, usernames, and message counts.
        Ordered by message_count descending.
        """
        sql = """
        SELECT
            channel_id,
            channel_title,
            channel_username,
            COUNT(*) as message_count
        FROM messages
        GROUP BY channel_id
        ORDER BY message_count DESC;
        """
        rows = self.conn.execute(sql).fetchall()
        return [
            {
                "channel_id": r["channel_id"],
                "channel_title": r["channel_title"],
                "channel_username": r["channel_username"],
                "message_count": r["message_count"],
            }
            for r in rows
        ]

    def get_messages_keyset(
        self,
        after_rowid: int = 0,
        limit: int = 100,
    ) -> list[tuple[int, CanonicalMessage]]:
        """
        Keyset pagination over messages ordered by rowid ascending.
        Returns list of (rowid, CanonicalMessage) tuples.
        """
        sql = """
        SELECT rowid, * FROM messages
        WHERE rowid > ?
        ORDER BY rowid ASC
        LIMIT ?;
        """
        rows = self.conn.execute(sql, (after_rowid, limit)).fetchall()
        return [(r["rowid"], self._row_to_model(r)) for r in rows]

    def get_all_document_ids_and_hashes(self) -> dict[str, str]:
        """
        Retrieve a mapping of document_id -> content_hash for all stored messages.
        Used for incremental sync and reconciliation.
        """
        sql = "SELECT document_id, content_hash FROM messages;"
        rows = self.conn.execute(sql).fetchall()
        return {r["document_id"]: r["content_hash"] for r in rows}

    @staticmethod
    def _row_to_model(row: sqlite3.Row) -> CanonicalMessage:
        """Convert a database row into a CanonicalMessage model."""
        metadata = {}
        if row["metadata_json"]:
            try:
                metadata = json.loads(row["metadata_json"])
            except Exception:
                pass

        return CanonicalMessage(
            document_id=row["document_id"],
            source_type=SourceType(row["source_type"]),
            source_dataset=row["source_dataset"],
            channel_id=row["channel_id"],
            message_id=row["message_id"],
            original_text=row["original_text"],
            normalized_text=row["normalized_text"],
            content_hash=row["content_hash"],
            published_at=row["published_at"],
            ingested_at=row["ingested_at"],
            channel_title=row["channel_title"],
            channel_username=row["channel_username"],
            message_url=row["message_url"],
            language=row["language"],
            forward_source=row["forward_source"],
            metadata=metadata,
        )
