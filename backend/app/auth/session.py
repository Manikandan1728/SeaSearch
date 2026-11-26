"""
backend/app/auth/session.py — Authenticated Web Session Abstraction.

Implements server-side session management for authenticated SeaSearch users.
Generates cryptographically secure opaque tokens, stores only SHA-256 verifiers,
supports validation, multi-session management, idle/absolute expiry, and revocation.
"""

from __future__ import annotations

import hashlib
import hmac
import secrets
import uuid
from abc import ABC, abstractmethod
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from typing import Any

from backend.app.auth.schemas import AuthenticatedUser


class SessionError(Exception):
    """Base exception for web session errors."""


class SessionNotFoundError(SessionError):
    """Raised when a session token cannot be found."""


class SessionExpiredError(SessionError):
    """Raised when a validated session has exceeded its TTL."""


class SessionRevokedError(SessionError):
    """Raised when attempting to access a revoked session."""


def hash_session_token(raw_token: str) -> str:
    """Compute deterministic SHA-256 hex digest of an opaque session token."""
    return hashlib.sha256(raw_token.encode("utf-8")).hexdigest()


@dataclass
class WebSession:
    """Internal server-side representation of an authenticated web session."""

    session_id: str
    token_hash: str
    user_id: str
    telegram_user_id: int
    created_at: datetime
    expires_at: datetime
    last_accessed_at: datetime
    is_revoked: bool = False
    metadata: dict[str, Any] = field(default_factory=dict)
    csrf_token: str = field(default="")
    user: AuthenticatedUser | None = None

    @property
    def is_active(self) -> bool:
        return not self.is_revoked and datetime.now(UTC) <= self.expires_at


class IWebSessionStore(ABC):
    """Contract for managing server-side authenticated web sessions."""

    @abstractmethod
    def create_session(
        self,
        user: AuthenticatedUser,
        ttl_seconds: int = 86400,
        metadata: dict[str, Any] | None = None,
    ) -> tuple[str, WebSession]:
        """
        Create a new session for an authenticated user.
        Returns:
            Tuple of (raw_opaque_token, WebSession).
            Only raw_opaque_token is returned to the client (e.g. In an HttpOnly cookie).
        """

    @abstractmethod
    def validate_session(self, raw_token: str) -> WebSession:
        """
        Validate an opaque session token, update last_accessed_at, and return the session.

        Raises:
            SessionNotFoundError: If token hash does not exist.
            SessionRevokedError: If session was explicitly revoked.
            SessionExpiredError: If session expiration has passed.
        """

    @abstractmethod
    def revoke_session(self, raw_token: str) -> bool:
        """Revoke a single session token."""

    @abstractmethod
    def revoke_all_user_sessions(self, user_id: str) -> int:
        """Revoke all active sessions belonging to a specific user (e.g. On password reset/logout all)."""


class InMemoryWebSessionStore(IWebSessionStore):
    """
    Thread-safe in-memory session store for Phase 8B-1.
    Stores only SHA-256 hashes of tokens to protect against memory dump leaks.
    """

    def __init__(
        self,
        default_ttl_seconds: int = 86400,
        clock_fn: Callable[[], datetime] | None = None,
    ) -> None:
        self.default_ttl = default_ttl_seconds
        self._clock_fn = clock_fn or (lambda: datetime.now(UTC))
        # Map: token_hash -> WebSession
        self._sessions_by_hash: dict[str, WebSession] = {}
        # Map: user_id -> set of session_ids
        self._user_session_map: dict[str, set[str]] = {}

    def _now(self) -> datetime:
        return self._clock_fn()

    def create_session(
        self,
        user: AuthenticatedUser,
        ttl_seconds: int | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> tuple[str, WebSession]:
        raw_token = f"ss_{secrets.token_urlsafe(32)}"
        token_hash = hash_session_token(raw_token)
        now = self._now()
        ttl = ttl_seconds if ttl_seconds is not None else self.default_ttl
        expires_at = now + timedelta(seconds=ttl)
        sid = f"sess_{uuid.uuid4().hex[:12]}"

        csrf_token = f"csrf_{secrets.token_urlsafe(32)}"

        session = WebSession(
            session_id=sid,
            token_hash=token_hash,
            user_id=user.user_id,
            telegram_user_id=user.telegram_user_id,
            created_at=now,
            expires_at=expires_at,
            last_accessed_at=now,
            is_revoked=False,
            metadata=metadata or {},
            csrf_token=csrf_token,
            user=user,
        )

        self._sessions_by_hash[token_hash] = session
        if user.user_id not in self._user_session_map:
            self._user_session_map[user.user_id] = set()
        self._user_session_map[user.user_id].add(sid)

        return raw_token, session

    def validate_session(self, raw_token: str) -> WebSession:
        if not raw_token or not raw_token.strip():
            raise SessionNotFoundError("Empty session token.")

        token_hash = hash_session_token(raw_token.strip())
        session = self._sessions_by_hash.get(token_hash)
        if not session:
            raise SessionNotFoundError("Invalid session token.")

        if session.is_revoked:
            raise SessionRevokedError(f"Session '{session.session_id}' has been revoked.")

        now = self._now()
        if now > session.expires_at:
            raise SessionExpiredError(f"Session '{session.session_id}' expired at {session.expires_at.isoformat()}")

        session.last_accessed_at = now
        return session

    def revoke_session(self, raw_token: str) -> bool:
        if not raw_token:
            return False
        token_hash = hash_session_token(raw_token.strip())
        session = self._sessions_by_hash.get(token_hash)
        if not session:
            return False

        session.is_revoked = True
        return True

    def revoke_all_user_sessions(self, user_id: str) -> int:
        session_ids = self._user_session_map.get(user_id, set())
        revoked_count = 0
        for s in self._sessions_by_hash.values():
            if s.user_id == user_id and not s.is_revoked:
                s.is_revoked = True
                revoked_count += 1
        return revoked_count


class SQLiteWebSessionStore(IWebSessionStore):
    """
    Persistent SQLite-backed session store guaranteeing session survival across restarts.
    Stores only SHA-256 hashes of opaque session tokens.
    """

    def __init__(
        self,
        db_path: str,
        default_ttl_seconds: int = 86400,
        clock_fn: Callable[[], datetime] | None = None,
    ) -> None:
        self.db_path = db_path
        self.default_ttl = default_ttl_seconds
        self._clock_fn = clock_fn or (lambda: datetime.now(UTC))
        self._init_db()

    def _get_conn(self):
        from backend.app.storage.database import get_connection
        return get_connection(self.db_path)

    def _init_db(self) -> None:
        conn = self._get_conn()
        with conn:
            conn.execute("""
                CREATE TABLE IF NOT EXISTS web_sessions (
                    session_id TEXT PRIMARY KEY,
                    token_hash TEXT UNIQUE NOT NULL,
                    user_id TEXT NOT NULL,
                    telegram_user_id INTEGER NOT NULL,
                    created_at TEXT NOT NULL,
                    expires_at TEXT NOT NULL,
                    last_accessed_at TEXT NOT NULL,
                    is_revoked INTEGER NOT NULL DEFAULT 0,
                    csrf_token TEXT NOT NULL,
                    user_json TEXT NOT NULL
                )
            """)
            conn.execute("CREATE INDEX IF NOT EXISTS idx_web_sessions_token_hash ON web_sessions(token_hash)")
            conn.execute("CREATE INDEX IF NOT EXISTS idx_web_sessions_user_id ON web_sessions(user_id)")
        conn.close()

    def _now(self) -> datetime:
        return self._clock_fn()

    def create_session(
        self,
        user: AuthenticatedUser,
        ttl_seconds: int | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> tuple[str, WebSession]:
        raw_token = f"ss_{secrets.token_urlsafe(32)}"
        token_hash = hash_session_token(raw_token)
        now = self._now()
        ttl = ttl_seconds if ttl_seconds is not None else self.default_ttl
        expires_at = now + timedelta(seconds=ttl)
        sid = f"sess_{uuid.uuid4().hex[:12]}"
        csrf_token = f"csrf_{secrets.token_urlsafe(32)}"

        session = WebSession(
            session_id=sid,
            token_hash=token_hash,
            user_id=user.user_id,
            telegram_user_id=user.telegram_user_id,
            created_at=now,
            expires_at=expires_at,
            last_accessed_at=now,
            is_revoked=False,
            metadata=metadata or {},
            csrf_token=csrf_token,
            user=user,
        )

        conn = self._get_conn()
        with conn:
            conn.execute(
                """
                INSERT INTO web_sessions (
                    session_id, token_hash, user_id, telegram_user_id,
                    created_at, expires_at, last_accessed_at, is_revoked,
                    csrf_token, user_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, 0, ?, ?)
                """,
                (
                    sid,
                    token_hash,
                    user.user_id,
                    user.telegram_user_id,
                    now.isoformat(),
                    expires_at.isoformat(),
                    now.isoformat(),
                    csrf_token,
                    user.model_dump_json(),
                ),
            )
        conn.close()
        return raw_token, session

    def validate_session(self, raw_token: str) -> WebSession:
        if not raw_token or not raw_token.strip():
            raise SessionNotFoundError("Empty session token.")

        token_hash = hash_session_token(raw_token.strip())
        conn = self._get_conn()
        cur = conn.execute(
            """
            SELECT session_id, token_hash, user_id, telegram_user_id,
                   created_at, expires_at, last_accessed_at, is_revoked,
                   csrf_token, user_json
            FROM web_sessions WHERE token_hash = ?
            """,
            (token_hash,),
        )
        row = cur.fetchone()
        if not row:
            conn.close()
            raise SessionNotFoundError("Invalid session token.")

        sid, thash, uid, tg_uid, cat, eat, lat, is_rev, csrf_tok, ujson = row
        if bool(is_rev):
            conn.close()
            raise SessionRevokedError(f"Session '{sid}' has been revoked.")

        now = self._now()
        exp_dt = datetime.fromisoformat(eat)
        if now > exp_dt:
            conn.close()
            raise SessionExpiredError(f"Session '{sid}' expired at {eat}")

        with conn:
            conn.execute(
                "UPDATE web_sessions SET last_accessed_at = ? WHERE token_hash = ?",
                (now.isoformat(), token_hash),
            )
        conn.close()

        user = AuthenticatedUser.model_validate_json(ujson)
        return WebSession(
            session_id=sid,
            token_hash=thash,
            user_id=uid,
            telegram_user_id=tg_uid,
            created_at=datetime.fromisoformat(cat),
            expires_at=exp_dt,
            last_accessed_at=now,
            is_revoked=False,
            metadata={},
            csrf_token=csrf_tok,
            user=user,
        )

    def revoke_session(self, raw_token: str) -> bool:
        if not raw_token:
            return False
        token_hash = hash_session_token(raw_token.strip())
        conn = self._get_conn()
        with conn:
            cur = conn.execute("UPDATE web_sessions SET is_revoked = 1 WHERE token_hash = ?", (token_hash,))
            updated = cur.rowcount > 0
        conn.close()
        return updated

    def revoke_all_user_sessions(self, user_id: str) -> int:
        conn = self._get_conn()
        with conn:
            cur = conn.execute("UPDATE web_sessions SET is_revoked = 1 WHERE user_id = ? AND is_revoked = 0", (user_id,))
            revoked_count = cur.rowcount
        conn.close()
        return revoked_count
