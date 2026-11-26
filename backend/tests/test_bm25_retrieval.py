"""
Tests for BM25 Retrieval Adapter and FTS5 Query Sanitization.
"""

from __future__ import annotations

import sqlite3

import pytest

from backend.app.retrieval.bm25 import BM25RetrievalAdapter, build_fts5_query


class TestBuildFTS5Query:
    def test_simple_alphanumeric(self) -> None:
        assert build_fts5_query("python dev") == '"python" "dev"'

    def test_special_characters_removed(self) -> None:
        result = build_fts5_query("C++ and C# / Python!")
        assert "c" in result.lower()
        assert "python" in result.lower()
        assert "!" not in result
        assert "#" not in result

    def test_fts5_reserved_keywords_skipped(self) -> None:
        result = build_fts5_query("NOT AND OR")
        assert result == ""

    def test_empty_or_whitespace_returns_empty(self) -> None:
        assert build_fts5_query("") == ""
        assert build_fts5_query("   ") == ""
        assert build_fts5_query("!@#$%^&*()") == ""

    def test_single_term(self) -> None:
        assert build_fts5_query("fastapi") == '"fastapi"'


class TestBM25RetrievalAdapter:
    @pytest.fixture
    def test_db(self) -> sqlite3.Connection:
        conn = sqlite3.connect(":memory:")
        conn.row_factory = sqlite3.Row
        cur = conn.cursor()
        cur.executescript(
            """
            CREATE TABLE messages (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                document_id TEXT NOT NULL UNIQUE,
                source_type TEXT NOT NULL,
                source_dataset TEXT NOT NULL,
                channel_id TEXT NOT NULL,
                channel_title TEXT,
                channel_username TEXT,
                message_id INTEGER NOT NULL,
                published_at TEXT NOT NULL,
                edited_at TEXT,
                message_url TEXT,
                original_text TEXT NOT NULL,
                clean_text TEXT NOT NULL,
                content_hash TEXT NOT NULL,
                char_length INTEGER NOT NULL,
                word_count INTEGER NOT NULL,
                media_type TEXT,
                has_media INTEGER NOT NULL DEFAULT 0,
                is_forward INTEGER NOT NULL DEFAULT 0,
                forward_from_chat_id TEXT,
                forward_from_chat_title TEXT,
                views INTEGER,
                forwards INTEGER,
                raw_metadata_json TEXT,
                ingestion_run_id TEXT NOT NULL,
                ingested_at TEXT NOT NULL,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL,
                is_deleted INTEGER NOT NULL DEFAULT 0
            );

            CREATE VIRTUAL TABLE messages_fts USING fts5(
                document_id UNINDEXED,
                channel_title,
                clean_text,
                content='messages',
                content_rowid='id',
                tokenize='unicode61'
            );

            INSERT INTO messages (
                id, document_id, source_type, source_dataset, channel_id,
                channel_title, message_id, published_at, original_text,
                clean_text, content_hash, char_length, word_count,
                ingestion_run_id, ingested_at, created_at, updated_at
            ) VALUES
            (1, 'doc:chan1:1', 'test', 'dataset', 'chan1', 'Tech Channel', 1, '2026-01-01T00:00:00Z', 'Python asyncio tutorial', 'Python asyncio tutorial', 'h1', 23, 3, 'run1', 'now', 'now', 'now'),
            (2, 'doc:chan1:2', 'test', 'dataset', 'chan1', 'Tech Channel', 2, '2026-01-02T00:00:00Z', 'FastAPI REST framework tutorial', 'FastAPI REST framework tutorial', 'h2', 32, 4, 'run1', 'now', 'now', 'now'),
            (3, 'doc:chan2:1', 'test', 'dataset', 'chan2', 'Other Channel', 1, '2026-01-03T00:00:00Z', 'Python data science with pandas', 'Python data science with pandas', 'h3', 31, 5, 'run1', 'now', 'now', 'now');

            INSERT INTO messages_fts (rowid, document_id, channel_title, clean_text)
            SELECT id, document_id, channel_title, clean_text FROM messages;
            """
        )
        conn.commit()
        yield conn
        conn.close()

    def test_retrieve_candidates_exact_match(self, test_db: sqlite3.Connection) -> None:
        adapter = BM25RetrievalAdapter(test_db)
        candidates = adapter.retrieve("asyncio", limit=5)
        assert len(candidates) == 1
        assert candidates[0].document_id == "doc:chan1:1"
        assert candidates[0].rank == 1
        assert candidates[0].retrieval_source == "bm25"
        assert candidates[0].raw_score is not None

    def test_retrieve_candidates_multiple_matches(self, test_db: sqlite3.Connection) -> None:
        adapter = BM25RetrievalAdapter(test_db)
        candidates = adapter.retrieve("python", limit=5)
        assert len(candidates) == 2
        doc_ids = [c.document_id for c in candidates]
        assert "doc:chan1:1" in doc_ids
        assert "doc:chan2:1" in doc_ids

    def test_retrieve_candidates_with_channel_filter(self, test_db: sqlite3.Connection) -> None:
        adapter = BM25RetrievalAdapter(test_db)
        candidates = adapter.retrieve("python", limit=5, channel_id="chan2")
        assert len(candidates) == 1
        assert candidates[0].document_id == "doc:chan2:1"

    def test_empty_query_returns_empty_list(self, test_db: sqlite3.Connection) -> None:
        adapter = BM25RetrievalAdapter(test_db)
        candidates = adapter.retrieve("", limit=5)
        assert candidates == []

    def test_non_matching_query_returns_empty_list(self, test_db: sqlite3.Connection) -> None:
        adapter = BM25RetrievalAdapter(test_db)
        candidates = adapter.retrieve("nonexistenttermxyz", limit=5)
        assert candidates == []
