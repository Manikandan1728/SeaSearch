"""
SeaSearch — Embedding Checkpoint Repository.

Tracks vector indexing progress and configuration fingerprints in SQLite,
enabling safe resume and reconciliation across runs.
"""

from __future__ import annotations

import sqlite3
from datetime import UTC, datetime
from typing import NamedTuple


class EmbeddingCheckpoint(NamedTuple):
    collection_name: str
    last_rowid: int
    last_document_id: str | None
    fingerprint: str
    total_indexed: int
    last_updated_at: datetime


class CheckpointRepository:
    """Manages persistence of vector indexing checkpoints in SQLite."""

    def __init__(self, conn: sqlite3.Connection) -> None:
        self.conn = conn

    def get_checkpoint(self, collection_name: str) -> EmbeddingCheckpoint | None:
        """Fetch the checkpoint for a given collection."""
        sql = """
        SELECT collection_name, last_rowid, last_document_id, fingerprint,
               total_indexed, last_updated_at
        FROM embedding_checkpoints
        WHERE collection_name = ?;
        """
        row = self.conn.execute(sql, (collection_name,)).fetchone()
        if not row:
            return None

        return EmbeddingCheckpoint(
            collection_name=row["collection_name"],
            last_rowid=int(row["last_rowid"]),
            last_document_id=row["last_document_id"],
            fingerprint=row["fingerprint"],
            total_indexed=int(row["total_indexed"]),
            last_updated_at=datetime.fromisoformat(row["last_updated_at"]),
        )

    def save_checkpoint(
        self,
        collection_name: str,
        last_rowid: int,
        last_document_id: str | None,
        fingerprint: str,
        total_indexed: int,
    ) -> None:
        """Upsert the indexing checkpoint."""
        sql = """
        INSERT INTO embedding_checkpoints (
            collection_name, last_rowid, last_document_id, fingerprint,
            total_indexed, last_updated_at
        ) VALUES (?, ?, ?, ?, ?, ?)
        ON CONFLICT(collection_name) DO UPDATE SET
            last_rowid = excluded.last_rowid,
            last_document_id = excluded.last_document_id,
            fingerprint = excluded.fingerprint,
            total_indexed = excluded.total_indexed,
            last_updated_at = excluded.last_updated_at;
        """
        now_iso = datetime.now(UTC).isoformat()
        with self.conn:
            self.conn.execute(
                sql,
                (
                    collection_name,
                    last_rowid,
                    last_document_id,
                    fingerprint,
                    total_indexed,
                    now_iso,
                ),
            )

    def reset_checkpoint(self, collection_name: str) -> None:
        """Reset or remove a checkpoint."""
        with self.conn:
            self.conn.execute(
                "DELETE FROM embedding_checkpoints WHERE collection_name = ?;",
                (collection_name,),
            )
