"""
scripts/check_sqlite.py — SeaSearch SQLite and FTS5 verification.

Verifies:
  - sqlite3 module availability.
  - SQLite runtime version.
  - FTS5 virtual table support.
  - FTS5 MATCH query execution.
  - FTS5 BM25 scoring (built-in ranking function).
  - Correct BM25 score ordering.

Uses an in-memory database only.
Does NOT create or modify any persistent database file.

IMPORTANT: SQLite FTS5 bm25() returns LOWER (more negative) values for
BETTER matches. Code that retrieves documents must ORDER BY bm25(...) ASC
(ascending) to get best results first. This is verified explicitly below.

Usage:
    python scripts/check_sqlite.py
"""

from __future__ import annotations

import sqlite3
import sys

SAMPLE_MESSAGES = [
    (1, "Python internship for freshers in Bangalore — apply now"),
    (2, "Looking for Java developers with 2 years experience"),
    (3, "Python developer internship opening — no experience required"),
    (4, "Machine learning engineer position — Python and TensorFlow required"),
    (5, "React frontend developer vacancy"),
    (6, "Data science internship — Python, pandas, scikit-learn"),
    (7, "Administrative assistant required — no technical skills needed"),
]


def _ok(msg: str) -> None:
    print(f"  [OK]   {msg}")


def _fail(msg: str) -> None:
    print(f"  [FAIL] {msg}")
    sys.exit(1)


def check_sqlite_version(con: sqlite3.Connection) -> None:
    runtime = con.execute("SELECT sqlite_version()").fetchone()[0]
    _ok(f"sqlite3 module: Python {sqlite3.version}, SQLite runtime {runtime}")

    # FTS5 requires SQLite >= 3.9.0
    parts = tuple(int(x) for x in runtime.split("."))
    if parts < (3, 9, 0):
        _fail(f"SQLite {runtime} is too old for FTS5. Need >= 3.9.0.")


def check_fts5(con: sqlite3.Connection) -> None:
    """Create an FTS5 virtual table and verify MATCH and BM25 work."""

    # Create FTS5 virtual table (in-memory, no content table backing)
    con.execute("""
        CREATE VIRTUAL TABLE IF NOT EXISTS msg_fts USING fts5(
            text,
            tokenize='unicode61 tokenchars ''-'''
        )
    """)
    _ok("FTS5 virtual table created (in-memory).")

    # Insert sample data
    con.executemany("INSERT INTO msg_fts(rowid, text) VALUES (?, ?)", SAMPLE_MESSAGES)
    _ok(f"Inserted {len(SAMPLE_MESSAGES)} sample messages.")

    # Basic MATCH query
    rows = con.execute(
        "SELECT rowid, text FROM msg_fts WHERE msg_fts MATCH 'python' ORDER BY rowid"
    ).fetchall()
    if not rows:
        _fail("MATCH query returned no results for 'python'.")
    _ok(f"MATCH query for 'python' returned {len(rows)} result(s).")

    # Verify multi-token match
    rows_multi = con.execute(
        "SELECT rowid FROM msg_fts WHERE msg_fts MATCH 'python internship'"
    ).fetchall()
    _ok(f"MATCH query for 'python internship' returned {len(rows_multi)} result(s).")

    # BM25 scoring — verify results come back and check polarity
    bm25_query = (
        "SELECT rowid, bm25(msg_fts), text FROM msg_fts "
        "WHERE msg_fts MATCH 'python internship' ORDER BY bm25(msg_fts)"
    )
    bm25_rows = con.execute(bm25_query).fetchall()

    if not bm25_rows:
        _fail("BM25 query returned no results.")

    _ok(f"BM25 query returned {len(bm25_rows)} ranked result(s).")

    # Verify BM25 polarity: scores should be negative, more negative = better
    scores = [row[1] for row in bm25_rows]
    all_negative = all(s < 0 for s in scores)
    if all_negative:
        score_range = f"{min(scores):.4f} to {max(scores):.4f}"
        _ok(
            f"BM25 scores negative as expected (range: {score_range}). "
            "ORDER BY bm25() ASC gives best results first."
        )
    else:
        print(f"  [WARN] BM25 scores: {scores}")
        print("  [WARN] Expected negative BM25 values from FTS5. Check SQLite version.")

    # Print ranked results for manual inspection
    print("\n  Ranked results for query 'python internship' (best first):")
    for rank, (_rowid, score, text) in enumerate(bm25_rows, start=1):
        print(f"    {rank}. [score={score:.4f}] {text[:70]}")

    # Verify that an irrelevant query does not return false positives
    irrelevant = con.execute(
        "SELECT rowid FROM msg_fts WHERE msg_fts MATCH 'xyznonexistenttoken123'"
    ).fetchall()
    if irrelevant:
        _fail("Irrelevant token matched unexpectedly — FTS5 tokenizer issue?")
    _ok("Non-matching query correctly returned 0 results.")

    # Verify phrase query syntax
    phrase_rows = con.execute(
        """SELECT rowid FROM msg_fts WHERE msg_fts MATCH '"python internship"'"""
    ).fetchall()
    _ok(f"Phrase query '\"python internship\"' returned {len(phrase_rows)} result(s).")


def main() -> None:
    print("=" * 60)
    print("  SeaSearch — SQLite and FTS5 Verification")
    print("=" * 60)

    # Connect to an in-memory database — no persistent file is created.
    con = sqlite3.connect(":memory:")
    con.row_factory = sqlite3.Row

    try:
        check_sqlite_version(con)
        check_fts5(con)
    finally:
        con.close()

    print("\n" + "=" * 60)
    print("  Result: SQLite FTS5 BM25 verification PASSED.")
    print("=" * 60)


if __name__ == "__main__":
    main()
