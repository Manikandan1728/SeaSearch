"""
SeaSearch — Database Connection and Transaction Management.

Provides thread-safe SQLite connection factory with proper WAL mode,
busy timeout, and foreign key enforcement.
"""

from __future__ import annotations

import sqlite3
from collections.abc import Generator
from contextlib import contextmanager
from pathlib import Path

from backend.app.core.config import get_settings


def configure_connection(conn: sqlite3.Connection) -> sqlite3.Connection:
    """Apply performance and integrity pragmas to a SQLite connection."""
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON;")
    conn.execute("PRAGMA busy_timeout = 10000;")

    # WAL mode is applicable to disk databases only
    try:
        conn.execute("PRAGMA journal_mode = WAL;")
        conn.execute("PRAGMA synchronous = NORMAL;")
    except sqlite3.OperationalError:
        pass

    return conn


def get_connection(
    db_path: str | Path | None = None,
    check_same_thread: bool = True,
) -> sqlite3.Connection:
    """
    Open and configure a SQLite connection.

    Args:
        db_path: Path to database file or ':memory:'. If None, uses settings.sqlite_db_path.
        check_same_thread: Allow cross-thread access if False.
    """
    if db_path is None:
        settings = get_settings()
        db_path = settings.sqlite_db_path

    path_str = str(db_path)
    if path_str != ":memory:":
        target_dir = Path(path_str).parent
        target_dir.mkdir(parents=True, exist_ok=True)

    conn = sqlite3.connect(path_str, check_same_thread=check_same_thread)
    return configure_connection(conn)


@contextmanager
def get_db_context(db_path: str | Path | None = None) -> Generator[sqlite3.Connection, None, None]:
    """
    Context manager yielding a configured SQLite connection and committing on clean exit.
    Rolls back automatically on exception.
    """
    conn = get_connection(db_path)
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()
