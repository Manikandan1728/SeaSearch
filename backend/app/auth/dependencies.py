"""
backend/app/auth/dependencies.py — FastAPI Authentication and Security Dependencies.

Provides dependency injection for:
- Telegram authentication provider (mock for offline phases).
- Server-side web session storage.
- Encrypted MTProto credential storage.
- Key management provider.
- User identity extraction from HttpOnly session cookies.
- Constant-time CSRF token verification.
- In-memory authentication rate limiting.
"""

from __future__ import annotations

import hashlib
import hmac
import secrets
import time
from collections import defaultdict
from collections.abc import Generator
from typing import Annotated

from fastapi import Depends, HTTPException, Request, status

from backend.app.auth.crypto import AESGCMEncryptedSessionStorage, IEncryptedSessionStorage
from backend.app.auth.keys import IKeyProvider, InMemoryKeyProvider, PersistentKeyProvider
from backend.app.auth.provider import (
    ITelegramAuthProvider,
    MockTelegramAuthProvider,
    TelegramChallengeResult,
)
from backend.app.auth.schemas import AuthenticatedUser
from backend.app.auth.session import (
    IWebSessionStore,
    InMemoryWebSessionStore,
    SQLiteWebSessionStore,
    SessionError,
    SessionExpiredError,
    SessionNotFoundError,
    SessionRevokedError,
    WebSession,
)
from backend.app.core.config import Settings, get_settings

# Module-level default instances for application lifecycle
_default_key_provider: IKeyProvider = PersistentKeyProvider()
_default_encrypted_storage: IEncryptedSessionStorage = AESGCMEncryptedSessionStorage(
    _default_key_provider,
    storage_dir="data/telegram_sessions",
)
_default_auth_provider: ITelegramAuthProvider | None = None
_default_session_store: IWebSessionStore = SQLiteWebSessionStore(
    get_settings().sqlite_db_path,
    default_ttl_seconds=86400,
)


def build_auth_provider(
    settings: Settings | None = None,
    client_factory: Any = None,
) -> ITelegramAuthProvider:
    """
    Construct the configured ITelegramAuthProvider based on settings.
    Fails closed if configuration is invalid or inconsistent.

    Rules:
      - 'mock': returns MockTelegramAuthProvider.
      - 'telethon': requires explicit live authorization flag, non-empty API ID, and non-empty API hash.
      - Unknown: raises ValueError.
    """
    cfg = settings or get_settings()

    if cfg.telegram_auth_provider == "mock":
        return MockTelegramAuthProvider()

    if cfg.telegram_auth_provider == "telethon":
        if not cfg.telegram_live_auth_enabled:
            raise ValueError(
                "TELEGRAM_AUTH_PROVIDER is 'telethon' but TELEGRAM_LIVE_AUTH_ENABLED is False. "
                "Real Telegram MTProto authentication requires explicit live authorization."
            )
        if not cfg.telegram_api_id or not cfg.telegram_api_hash or not cfg.telegram_api_hash.get_secret_value().strip():
            raise ValueError(
                "TELEGRAM_AUTH_PROVIDER is 'telethon' and live auth is enabled, but valid "
                "TELEGRAM_API_ID and TELEGRAM_API_HASH are required."
            )
        from backend.app.auth.telethon_provider import DefaultTelethonClientFactory, TelethonAuthProvider

        factory = client_factory or DefaultTelethonClientFactory(
            api_id=cfg.telegram_api_id,
            api_hash=cfg.telegram_api_hash.get_secret_value(),
        )
        return TelethonAuthProvider(client_factory=factory)

    raise ValueError(
        f"Unknown TELEGRAM_AUTH_PROVIDER: '{cfg.telegram_auth_provider}'. Supported providers are: 'mock', 'telethon'."
    )


def get_key_provider() -> IKeyProvider:
    """Provide the active encryption key provider."""
    return _default_key_provider


def get_encrypted_storage(
    key_provider: Annotated[IKeyProvider, Depends(get_key_provider)],
) -> IEncryptedSessionStorage:
    """Provide authenticated session encryption storage."""
    return _default_encrypted_storage


def get_auth_provider() -> ITelegramAuthProvider:
    """
    Provide the active Telegram auth provider singleton.
    Constructs the configured provider on first access via build_auth_provider().
    """
    global _default_auth_provider
    if _default_auth_provider is None:
        _default_auth_provider = build_auth_provider()
    return _default_auth_provider


def reset_auth_provider() -> None:
    """
    Reset the module-level auth provider instance and shut down any worker threads.
    Primarily used for testing and deterministic teardown.
    """
    global _default_auth_provider
    if _default_auth_provider is not None:
        try:
            _default_auth_provider.shutdown()
        except Exception:
            pass
        _default_auth_provider = None


def get_session_store() -> IWebSessionStore:
    """Provide server-side web session storage."""
    return _default_session_store


class AuthRateLimiter:
    """In-memory rate limiter tracking requests per key within a time window."""

    def __init__(self, max_requests: int = 5, window_seconds: int = 300) -> None:
        self.max_requests = max_requests
        self.window_seconds = window_seconds
        self._history: dict[str, list[float]] = defaultdict(list)

    def check_rate_limit(self, key: str) -> None:
        now = time.time()
        window_start = now - self.window_seconds
        # Clean older entries
        recent = [ts for ts in self._history[key] if ts > window_start]
        self._history[key] = recent

        if len(recent) >= self.max_requests:
            retry_after = int(window_start + self.window_seconds - recent[0]) + 1
            raise HTTPException(
                status_code=status.HTTP_429_TOO_MANY_REQUESTS,
                detail="Too many authentication attempts. Please wait before retrying.",
                headers={"Retry-After": str(max(1, retry_after))},
            )

        self._history[key].append(now)

    def reset(self) -> None:
        self._history.clear()


_phone_rate_limiter = AuthRateLimiter(max_requests=5, window_seconds=300)


def get_phone_rate_limiter() -> AuthRateLimiter:
    """Provide the rate limiter instance for phone code requests."""
    return _phone_rate_limiter


def extract_session_token(request: Request) -> str | None:
    """
    Extract opaque session token from HttpOnly cookie or Authorization header.
    Prefers the 'seasearch_session' cookie.
    """
    cookie_token = request.cookies.get("seasearch_session")
    if cookie_token and cookie_token.startswith("ss_"):
        return cookie_token

    auth_header = request.headers.get("Authorization")
    if auth_header and auth_header.startswith("Bearer ss_"):
        return auth_header[7:].strip()

    return None


def get_current_session_optional(
    request: Request,
    session_store: Annotated[IWebSessionStore, Depends(get_session_store)],
) -> WebSession | None:
    """Retrieve active WebSession if a valid session cookie exists; otherwise None."""
    token = extract_session_token(request)
    if not token:
        return None

    try:
        session = session_store.validate_session(token)
        # Record genuine user activity for retention tracking if not a background polling request
        path = request.url.path
        if session and session.user and not path.endswith("/status"):
            try:
                from backend.app.core.config import get_settings
                from backend.app.storage.database import get_connection
                from backend.app.tenants.repository import SQLiteTenantRepository
                s = get_settings()
                c = get_connection(s.sqlite_db_path)
                SQLiteTenantRepository(c).record_user_activity(session.user.tenant_id)
                c.close()
            except Exception:
                pass
        return session
    except SessionError:
        return None


def get_current_session(
    session: Annotated[WebSession | None, Depends(get_current_session_optional)],
) -> WebSession:
    """Require an active, valid WebSession. Raises 401 if unauthenticated."""
    if not session:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Authentication required.",
            headers={"WWW-Authenticate": "Cookie"},
        )
    return session


def get_current_user_optional(
    session: Annotated[WebSession | None, Depends(get_current_session_optional)],
) -> AuthenticatedUser | None:
    """Return AuthenticatedUser identity if session exists, else None."""
    if session and session.user:
        return session.user
    return None


def get_current_user(
    session: Annotated[WebSession, Depends(get_current_session)],
) -> AuthenticatedUser:
    """Require authenticated user identity. Raises 401 if missing."""
    if not session.user:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Authenticated user profile missing.",
        )
    return session.user


def validate_csrf(
    request: Request,
    session: Annotated[WebSession, Depends(get_current_session)],
) -> None:
    """
    Enforce double-submit or custom header CSRF protection for state-changing requests.
    Validates X-CSRF-Token against session.csrf_token in constant time.
    """
    if request.method in {"GET", "HEAD", "OPTIONS"}:
        return

    csrf_header = request.headers.get("X-CSRF-Token")
    if not csrf_header or not session.csrf_token:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="CSRF token missing or invalid.",
        )

    if not hmac.compare_digest(csrf_header.strip(), session.csrf_token):
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="CSRF token validation failed.",
        )


CHALLENGE_COOKIE_NAME = "seasearch_challenge_token"


def generate_challenge_proof() -> tuple[str, str]:
    """
    Generate a cryptographically secure 256-bit challenge proof token and its SHA-256 verifier.
    Returns:
        Tuple of (raw_proof_token, proof_hash).
        Only raw_proof_token is placed in the client's HttpOnly cookie.
        proof_hash is stored in the server-side challenge record.
    """
    raw_proof = f"cp_{secrets.token_urlsafe(32)}"
    proof_hash = hashlib.sha256(raw_proof.encode("utf-8")).hexdigest()
    return raw_proof, proof_hash


def extract_challenge_proof(request: Request) -> str | None:
    """Extract opaque challenge proof token from the challenge cookie."""
    return request.cookies.get(CHALLENGE_COOKIE_NAME)


def verify_challenge_ownership(request: Request, challenge: TelegramChallengeResult | None) -> None:
    """
    Verify that the incoming request presents the browser-held challenge proof
    matching the server-side challenge's proof verifier.
    """
    if not challenge:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Authentication challenge not found.",
        )

    # If challenge has a bound proof, require and verify the browser-held cookie
    if challenge.proof_hash:
        proof = extract_challenge_proof(request)
        if not proof or not proof.strip():
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail="Challenge ownership verification failed: missing browser challenge proof.",
            )
        computed_hash = hashlib.sha256(proof.strip().encode("utf-8")).hexdigest()
        if not hmac.compare_digest(challenge.proof_hash, computed_hash):
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail="Challenge ownership verification failed: invalid browser challenge proof.",
            )


ALLOWED_ORIGINS = {
    "http://localhost:5173",
    "http://127.0.0.1:5173",
    "http://localhost:8000",
    "http://127.0.0.1:8000",
    "http://testserver",
}


def validate_origin(request: Request, settings: Annotated[Settings, Depends(get_settings)]) -> None:
    """
    Validate Origin and Fetch Metadata headers on state-mutating requests.
    Rejects untrusted origins, null origin, and cross-site fetch requests.
    """
    if request.method in {"GET", "HEAD", "OPTIONS"}:
        return

    # Fetch Metadata protection: reject explicit cross-site sec-fetch-site
    sec_fetch_site = request.headers.get("sec-fetch-site")
    if sec_fetch_site == "cross-site":
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Cross-site request rejected.",
        )

    origin = request.headers.get("origin")
    if origin:
        origin_clean = origin.strip().rstrip("/")
        allowed = ALLOWED_ORIGINS.copy()
        if origin_clean not in allowed:
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail="Untrusted Origin header.",
            )
