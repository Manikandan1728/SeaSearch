"""
backend/app/auth/state_machine.py — Authentication Lifecycle State Machine.

Enforces deterministic transitions for the Telegram MTProto authentication workflow:
  INITIAL -> CODE_REQUESTED -> CODE_VERIFIED -> (TWO_FACTOR_REQUIRED) -> AUTHENTICATED
Handles expiry, failure, attempt depletion, cancellation, and replay prevention.
"""

from __future__ import annotations

import uuid
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from typing import Any

from backend.app.auth.schemas import (
    AuthenticatedUser,
    AuthState,
    mask_phone_number,
    validate_e164_phone,
)


class InvalidStateTransitionError(Exception):
    """Raised when an illegal transition is attempted on an authentication session."""


# Allowed directed transitions in the authentication graph
ALLOWED_TRANSITIONS: dict[AuthState, set[AuthState]] = {
    AuthState.INITIAL: {AuthState.CODE_REQUESTED},
    AuthState.CODE_REQUESTED: {
        AuthState.CODE_VERIFIED,
        AuthState.TWO_FACTOR_REQUIRED,
        AuthState.AUTHENTICATED,
        AuthState.EXPIRED,
        AuthState.FAILED,
        AuthState.CANCELLED,
    },
    AuthState.CODE_VERIFIED: {
        AuthState.TWO_FACTOR_REQUIRED,
        AuthState.AUTHENTICATED,
        AuthState.CANCELLED,
        AuthState.FAILED,
    },
    AuthState.TWO_FACTOR_REQUIRED: {
        AuthState.AUTHENTICATED,
        AuthState.EXPIRED,
        AuthState.FAILED,
        AuthState.CANCELLED,
    },
    # Terminal states have no outbound transitions
    AuthState.AUTHENTICATED: set(),
    AuthState.EXPIRED: set(),
    AuthState.FAILED: set(),
    AuthState.CANCELLED: set(),
}


@dataclass
class AuthenticationSession:
    """Internal mutable tracking entity for an ongoing authentication attempt."""

    challenge_id: str
    phone_number: str
    state: AuthState
    created_at: datetime
    expires_at: datetime
    last_updated_at: datetime
    delivery_type: str = "telegram_app"
    two_factor_required: bool = False
    code_attempts_remaining: int = 3
    password_attempts_remaining: int = 3
    authenticated_user: AuthenticatedUser | None = None
    session_payload: str | None = None
    history: list[tuple[datetime, AuthState, str]] = field(default_factory=list)

    @property
    def is_terminal(self) -> bool:
        return self.state in (
            AuthState.AUTHENTICATED,
            AuthState.EXPIRED,
            AuthState.FAILED,
            AuthState.CANCELLED,
        )


class AuthenticationStateMachine:
    """
    Coordinates and guards state transitions for multi-user Telegram authentication.
    """

    def __init__(
        self,
        default_ttl_seconds: int = 300,
        clock_fn: Callable[[], datetime] | None = None,
    ) -> None:
        self.default_ttl = default_ttl_seconds
        self._clock_fn = clock_fn or (lambda: datetime.now(UTC))
        self._sessions: dict[str, AuthenticationSession] = {}

    def _now(self) -> datetime:
        return self._clock_fn()

    def get_session(self, challenge_id: str) -> AuthenticationSession | None:
        return self._sessions.get(challenge_id)

    def create_session(
        self,
        phone_number: str,
        delivery_type: str = "telegram_app",
        ttl_seconds: int | None = None,
    ) -> AuthenticationSession:
        """Create and transition a new authentication attempt from INITIAL to CODE_REQUESTED."""
        normalized_phone = validate_e164_phone(phone_number)
        now = self._now()
        ttl = ttl_seconds if ttl_seconds is not None else self.default_ttl
        cid = f"chal_{uuid.uuid4().hex[:12]}"

        session = AuthenticationSession(
            challenge_id=cid,
            phone_number=normalized_phone,
            state=AuthState.INITIAL,
            created_at=now,
            expires_at=now + timedelta(seconds=ttl),
            last_updated_at=now,
            delivery_type=delivery_type,
        )
        # Apply initial transition
        self._transition(session, AuthState.CODE_REQUESTED, "Code challenge requested.")
        self._sessions[cid] = session
        return session

    def transition_to_2fa(self, challenge_id: str, reason: str = "Code verified; 2FA password required.") -> AuthenticationSession:
        session = self._require_active_session(challenge_id)
        session.two_factor_required = True
        self._transition(session, AuthState.TWO_FACTOR_REQUIRED, reason)
        return session

    def transition_to_authenticated(
        self,
        challenge_id: str,
        user: AuthenticatedUser,
        session_payload: str,
        reason: str = "Authentication successful.",
    ) -> AuthenticationSession:
        session = self._require_active_session(challenge_id)
        session.authenticated_user = user
        session.session_payload = session_payload
        self._transition(session, AuthState.AUTHENTICATED, reason)
        return session

    def record_failed_attempt(
        self,
        challenge_id: str,
        is_password_attempt: bool = False,
    ) -> tuple[AuthenticationSession, int]:
        """Decrement attempt counter and transition to FAILED if depleted."""
        session = self._require_active_session(challenge_id)
        now = self._now()

        if is_password_attempt:
            session.password_attempts_remaining = max(0, session.password_attempts_remaining - 1)
            remaining = session.password_attempts_remaining
            reason = f"Invalid 2FA password. Remaining: {remaining}"
        else:
            session.code_attempts_remaining = max(0, session.code_attempts_remaining - 1)
            remaining = session.code_attempts_remaining
            reason = f"Invalid code. Remaining: {remaining}"

        session.last_updated_at = now
        session.history.append((now, session.state, reason))

        if remaining <= 0:
            self._transition(session, AuthState.FAILED, "Maximum verification attempts exceeded.")

        return session, remaining

    def check_and_expire(self, challenge_id: str) -> AuthenticationSession:
        """Evaluate session expiration against current clock."""
        session = self._sessions.get(challenge_id)
        if not session:
            raise KeyError(f"Challenge '{challenge_id}' not found.")

        now = self._now()
        if not session.is_terminal and now > session.expires_at:
            self._transition(session, AuthState.EXPIRED, f"Session expired at {session.expires_at.isoformat()}")

        return session

    def cancel_session(self, challenge_id: str, reason: str = "User cancelled authentication.") -> AuthenticationSession:
        session = self._require_active_session(challenge_id)
        self._transition(session, AuthState.CANCELLED, reason)
        return session

    def _require_active_session(self, challenge_id: str) -> AuthenticationSession:
        if challenge_id not in self._sessions:
            raise KeyError(f"Challenge '{challenge_id}' not found.")

        session = self.check_and_expire(challenge_id)
        if session.is_terminal:
            raise InvalidStateTransitionError(
                f"Cannot operate on challenge in terminal state '{session.state}'."
            )
        return session

    def _transition(self, session: AuthenticationSession, target_state: AuthState, reason: str) -> None:
        current_state = session.state
        allowed = ALLOWED_TRANSITIONS.get(current_state, set())

        if target_state not in allowed:
            raise InvalidStateTransitionError(
                f"Illegal state transition from '{current_state}' to '{target_state}'. "
                f"Allowed target states: {sorted(list(allowed))}"
            )

        now = self._now()
        session.state = target_state
        session.last_updated_at = now
        session.history.append((now, target_state, reason))
