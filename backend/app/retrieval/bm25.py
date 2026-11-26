"""
SeaSearch — SQLite FTS5 BM25 Lexical Retrieval Adapter.

Executes keyword searches against the SQLite messages_fts external-content virtual table,
applies robust query sanitization, preserves raw BM25 scores, and outputs ranked candidates.
"""

from __future__ import annotations

import logging
import re
import sqlite3

from backend.app.retrieval.schemas import RetrievalCandidate

logger = logging.getLogger(__name__)


def build_fts5_query(raw_query: str) -> str:
    """
    Transform raw user search query into a safe FTS5 MATCH expression.

    Removes dangerous punctuation while preserving alphanumeric words, hyphens,
    and technical terms. Each token is wrapped in double quotes.
    """
    if not raw_query or not raw_query.strip():
        return ""

    # Replace special punctuation with spaces, keeping alphanumeric, hyphens, underscores
    cleaned = re.sub(r"[^\w\s\-]", " ", raw_query)
    raw_tokens = cleaned.split()

    valid_tokens: list[str] = []
    reserved_keywords = {"AND", "OR", "NOT"}

    for t in raw_tokens:
        clean_t = t.strip("-_. ")
        if not clean_t or clean_t.upper() in reserved_keywords:
            continue
        # Escape any remaining internal quotes and wrap in quotes
        escaped = clean_t.replace('"', '""')
        valid_tokens.append(f'"{escaped}"')

    if not valid_tokens:
        return ""

    # Conjunction search by default: matches messages containing all terms
    return " ".join(valid_tokens)


class BM25RetrievalAdapter:
    """
    Adapter executing lexical BM25 retrieval against SQLite FTS5 index.
    """

    def __init__(self, conn: sqlite3.Connection) -> None:
        self.conn = conn

    def retrieve(
        self,
        query: str,
        limit: int = 50,
        channel_id: str | None = None,
    ) -> list[RetrievalCandidate]:
        """
        Retrieve lexical candidates for a query.

        Args:
            query: User search query.
            limit: Maximum candidate depth to retrieve.
            channel_id: Optional channel filter.

        Returns:
            Ranked list of RetrievalCandidate with 1-based ranks.
        """
        if not query or not query.strip():
            return []

        fts_query = build_fts5_query(query)
        if not fts_query:
            return []

        # SQLite FTS5 BM25: lower/more negative score = stronger match.
        # Deterministic tie-breaking: bm25_score ASC, rowid ASC, document_id ASC
        where_clauses = ["messages_fts MATCH ?"]
        params: list[object] = [fts_query]

        if channel_id:
            where_clauses.append("m.channel_id = ?")
            params.append(channel_id)

        params.append(limit)

        sql = f"""
        SELECT m.document_id, bm25(messages_fts) AS bm25_score, m.rowid
        FROM messages_fts f
        JOIN messages m ON f.rowid = m.rowid
        WHERE {" AND ".join(where_clauses)}
        ORDER BY bm25_score ASC, m.rowid ASC, m.document_id ASC
        LIMIT ?;
        """

        try:
            rows = self.conn.execute(sql, params).fetchall()
        except sqlite3.OperationalError as exc:
            logger.warning("FTS5 match failed for query '%s' (fts: '%s'): %s", query, fts_query, exc)
            return []

        candidates: list[RetrievalCandidate] = []
        for rank, row in enumerate(rows, start=1):
            candidates.append(
                RetrievalCandidate(
                    document_id=row["document_id"],
                    retrieval_source="bm25",
                    rank=rank,
                    raw_score=float(row["bm25_score"]),
                    score_semantics="bm25_ascending_best",
                )
            )

        return candidates
