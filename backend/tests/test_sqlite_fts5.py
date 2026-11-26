"""
backend/tests/test_sqlite_fts5.py

Tests:
  - In-memory FTS5 table creation.
  - Basic MATCH query returns results.
  - Non-matching query returns no results.
  - BM25 scores are negative (SQLite FTS5 convention).
  - BM25 ordering: more negative = higher relevance.
  - Phrase queries work.
  - FTS5 handles special characters gracefully when sanitized.
"""

from __future__ import annotations

import re
import sqlite3

import pytest

SAMPLE_DATA = [
    (1, "Python internship for freshers in Bangalore"),
    (2, "Java developer with 2 years experience needed"),
    (3, "Python developer internship opening no experience required"),
    (4, "Machine learning engineer Python TensorFlow"),
    (5, "React frontend developer vacancy"),
    (6, "Data science internship Python pandas scikit-learn"),
    (7, "Administrative assistant required no technical skills"),
]


def _sanitize_fts_query(query: str) -> str:
    """
    Basic FTS5 query sanitizer.
    Strips characters that FTS5 interprets as syntax operators
    to prevent sqlite3.OperationalError from raw user input.
    """
    # Remove FTS5 special characters: " * - ( ) ^ ~
    return re.sub(r'["\*\-\(\)\^\~]', " ", query).strip()


@pytest.fixture
def fts_connection():
    """Create an in-memory SQLite connection with an FTS5 table loaded with sample data."""
    con = sqlite3.connect(":memory:")
    con.execute("""
        CREATE VIRTUAL TABLE msg_fts USING fts5(
            text,
            tokenize='unicode61 tokenchars ''-'''
        )
    """)
    con.executemany(
        "INSERT INTO msg_fts(rowid, text) VALUES (?, ?)",
        SAMPLE_DATA,
    )
    con.commit()
    yield con
    con.close()


class TestFTS5TableCreation:
    def test_fts5_table_created(self, fts_connection) -> None:
        """FTS5 virtual table should be listed in sqlite_master."""
        tables = fts_connection.execute(
            "SELECT name FROM sqlite_master WHERE type='table' AND name='msg_fts'"
        ).fetchone()
        assert tables is not None, "FTS5 virtual table 'msg_fts' not found."

    def test_fts5_row_count(self, fts_connection) -> None:
        """All sample rows should be inserted."""
        count = fts_connection.execute("SELECT count(*) FROM msg_fts").fetchone()[0]
        assert count == len(SAMPLE_DATA)


class TestFTS5MatchQuery:
    def test_single_token_match(self, fts_connection) -> None:
        rows = fts_connection.execute(
            "SELECT rowid FROM msg_fts WHERE msg_fts MATCH 'python'"
        ).fetchall()
        assert len(rows) > 0, "MATCH 'python' should return results."

    def test_single_token_match_count(self, fts_connection) -> None:
        """Exactly 4 messages contain 'python'."""
        rows = fts_connection.execute(
            "SELECT rowid FROM msg_fts WHERE msg_fts MATCH 'python'"
        ).fetchall()
        assert len(rows) == 4

    def test_multi_token_match(self, fts_connection) -> None:
        rows = fts_connection.execute(
            "SELECT rowid FROM msg_fts WHERE msg_fts MATCH 'python internship'"
        ).fetchall()
        assert len(rows) > 0

    def test_non_matching_token_returns_empty(self, fts_connection) -> None:
        rows = fts_connection.execute(
            "SELECT rowid FROM msg_fts WHERE msg_fts MATCH 'xyznonexistenttoken123'"
        ).fetchall()
        assert rows == [], "Non-existent token should return no results."

    def test_phrase_query(self, fts_connection) -> None:
        rows = fts_connection.execute(
            """SELECT rowid FROM msg_fts WHERE msg_fts MATCH '"python internship"'"""
        ).fetchall()
        # At least one message contains the exact phrase
        assert len(rows) >= 1


class TestBM25Scoring:
    def test_bm25_scores_are_negative(self, fts_connection) -> None:
        """
        SQLite FTS5 bm25() must return negative values.
        This is the documented behavior: more negative = higher relevance.
        """
        rows = fts_connection.execute(
            "SELECT bm25(msg_fts) FROM msg_fts WHERE msg_fts MATCH 'python'"
        ).fetchall()
        assert rows, "BM25 query returned no results."
        scores = [r[0] for r in rows]
        assert all(s < 0 for s in scores), (
            f"Expected all BM25 scores to be negative. Got: {scores}"
        )

    def test_bm25_ordering_ascending_gives_best_first(self, fts_connection) -> None:
        """
        ORDER BY bm25(msg_fts) ASC gives best-ranked documents first
        (most negative = best match).
        """
        rows = fts_connection.execute(
            "SELECT rowid, bm25(msg_fts) FROM msg_fts "
            "WHERE msg_fts MATCH 'python internship' "
            "ORDER BY bm25(msg_fts)"
        ).fetchall()
        assert rows, "BM25 ordered query returned no results."
        scores = [r[1] for r in rows]
        # Ascending order: scores should be non-decreasing (most negative first)
        assert scores == sorted(scores), (
            f"BM25 scores are not sorted ascending: {scores}"
        )

    def test_more_specific_match_scores_better(self, fts_connection) -> None:
        """
        Row 1 ('Python internship for freshers in Bangalore') and
        Row 3 ('Python developer internship opening no experience required')
        both contain 'python' and 'internship'.
        They should score better than row 4 ('Machine learning engineer Python TensorFlow')
        which only contains 'python' but not 'internship'.
        """
        all_rows = fts_connection.execute(
            "SELECT rowid, bm25(msg_fts) FROM msg_fts "
            "WHERE msg_fts MATCH 'python internship' "
            "ORDER BY bm25(msg_fts)"
        ).fetchall()

        rowids_in_order = [r[0] for r in all_rows]
        # Rows 1, 3, 6 contain both 'python' and 'internship' — expect them first
        for top_rowid in (1, 3, 6):
            if top_rowid in rowids_in_order:
                top_score = dict(all_rows)[top_rowid]
                # Row 4 matches 'python' but not 'internship'
                # It may or may not appear; if it does, its score should be worse
                if 4 in dict(all_rows):
                    score_4 = dict(all_rows)[4]
                    assert top_score <= score_4, (
                        f"Row {top_rowid} (matches both terms) should score better "
                        f"than row 4 (matches one term). "
                        f"Got {top_rowid}={top_score}, 4={score_4}"
                    )


class TestFTS5QuerySanitization:
    def test_sanitizer_removes_special_chars(self) -> None:
        """The sanitizer should strip FTS5 syntax characters."""
        raw = 'python* (internship) -"not this"'
        sanitized = _sanitize_fts_query(raw)
        assert "*" not in sanitized
        assert "(" not in sanitized
        assert ")" not in sanitized
        assert '"' not in sanitized

    def test_sanitized_query_does_not_raise(self, fts_connection) -> None:
        """A sanitized query from raw user input should not raise OperationalError."""
        raw_input = 'python* (internship) -freshers'
        sanitized = _sanitize_fts_query(raw_input)
        # Should not raise sqlite3.OperationalError
        try:
            fts_connection.execute(
                "SELECT rowid FROM msg_fts WHERE msg_fts MATCH ?", (sanitized,)
            ).fetchall()
        except sqlite3.OperationalError as exc:
            pytest.fail(f"Sanitized FTS5 query raised OperationalError: {exc}")
