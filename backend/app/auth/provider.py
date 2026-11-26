"""
backend/app/auth/provider.py — Telegram Authentication Provider Abstraction and Mock.

Defines the contract for Telegram MTProto authentication interactions and an offline
mock provider for deterministic, zero-network testing in Phase 8B-1.
"""

from __future__ import annotations

import secrets
import uuid
from abc import ABC, abstractmethod
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from typing import NamedTuple

from backend.app.auth.schemas import AuthState, validate_e164_phone


class TelegramAuthError(Exception):
    """Base exception for Telegram authentication operations."""


class ChallengeNotFoundError(TelegramAuthError):
    """Raised when challenge_id does not exist."""


class ChallengeExpiredError(TelegramAuthError):
    """Raised when an authentication challenge has expired."""


class InvalidCodeError(TelegramAuthError):
    """Raised when an entered verification code is incorrect."""

    def __init__(self, message: str, remaining_attempts: int) -> None:
        super().__init__(message)
        self.remaining_attempts = remaining_attempts


class InvalidPasswordError(TelegramAuthError):
    """Raised when an entered 2FA cloud password is incorrect."""

    def __init__(self, message: str, remaining_attempts: int) -> None:
        super().__init__(message)
        self.remaining_attempts = remaining_attempts


class RateLimitExceededError(TelegramAuthError):
    """Raised when maximum verification attempts are exhausted."""


class FloodWaitError(TelegramAuthError):
    """Raised when Telegram imposes an MTProto FloodWait penalty."""

    def __init__(self, seconds: int) -> None:
        super().__init__(f"Telegram FloodWait: must wait {seconds} seconds.")
        self.seconds = seconds


class InvalidChallengeStateError(TelegramAuthError):
    """Raised when an operation is invalid for current challenge state."""


@dataclass(frozen=True)
class TelegramChallengeResult:
    """Internal challenge state generated upon requesting an authentication code."""

    challenge_id: str
    phone_number: str
    phone_code_hash: str
    delivery_type: str
    created_at: datetime
    expires_at: datetime
    state: AuthState
    remaining_code_attempts: int = 3
    remaining_password_attempts: int = 3
    two_factor_required: bool = False
    expected_code: str = ""
    expected_password: str = ""
    telegram_user_id: int | None = None
    mock_session_payload: str | None = None
    proof_hash: str | None = None


@dataclass(frozen=True)
class VerificationResult:
    """Outcome of code or 2FA password verification."""

    challenge_id: str
    state: AuthState
    two_factor_required: bool
    telegram_user_id: int | None = None
    telegram_username: str | None = None
    telegram_first_name: str | None = None
    session_payload: str | None = None
    remaining_attempts: int | None = None
    phone_number: str | None = None


class ITelegramAuthProvider(ABC):
    """Abstract provider for Telegram MTProto authentication."""

    @abstractmethod
    def request_code(self, phone_number: str, proof_hash: str | None = None) -> TelegramChallengeResult:
        """Initiate Telegram authentication by requesting an OTP verification code."""

    @abstractmethod
    def get_challenge(self, challenge_id: str) -> TelegramChallengeResult | None:
        """Retrieve challenge state for verification without mutating state."""

    @abstractmethod
    def verify_code(self, challenge_id: str, code: str) -> VerificationResult:
        """Verify the user-submitted OTP code against the active challenge."""

    @abstractmethod
    def verify_two_factor(self, challenge_id: str, password: str) -> VerificationResult:
        """Verify the user-submitted Telegram 2FA cloud password."""

    @abstractmethod
    def cancel_authentication(self, challenge_id: str) -> bool:
        """Cancel an in-progress authentication challenge."""

    def clear_pending_context(self, challenge_id: str) -> None:
        """Evict challenge context from memory post-encryption (default no-op)."""
        pass

    def shutdown(self) -> None:
        """Cleanly shut down provider resources (default no-op)."""
        pass


# Synthetic test numbers for deterministic offline scenarios
MOCK_STANDARD_USER_PHONE = "+12025550100"
MOCK_2FA_USER_PHONE = "+12025550200"
MOCK_EXPIRED_PHONE = "+12025550300"
MOCK_FLOODWAIT_PHONE = "+12025550400"
MOCK_ERROR_PHONE = "+12025550500"

MOCK_DEFAULT_CODE = "12345"
MOCK_DEFAULT_2FA_PASSWORD = "correct_password_123"


class MockTelegramAuthProvider(ITelegramAuthProvider):
    """
    Offline mock Telegram authentication provider for Phase 8B-1.

    Guarantees:
      - 100% offline, deterministic behavior.
      - Zero network calls to Telegram servers.
      - Never loads real credentials or reads persistent Telegram session files.
      - Simulates valid/invalid OTP, code expiry, retry limits, 2FA challenges, FloodWait, and cancellation.
    """

    def __init__(
        self,
        default_ttl_seconds: int = 300,
        clock_fn: Callable[[], datetime] | None = None,
    ) -> None:
        self.default_ttl = default_ttl_seconds
        self._clock_fn = clock_fn or (lambda: datetime.now(UTC))
        self._challenges: dict[str, TelegramChallengeResult] = {}

    def _now(self) -> datetime:
        return self._clock_fn()

    def get_challenge(self, challenge_id: str) -> TelegramChallengeResult | None:
        """Retrieve challenge state without mutating state."""
        return self._challenges.get(challenge_id)

    def request_code(self, phone_number: str, proof_hash: str | None = None) -> TelegramChallengeResult:
        normalized_phone = validate_e164_phone(phone_number)

        # Simulate provider rate limiting / FloodWait
        if normalized_phone == MOCK_FLOODWAIT_PHONE:
            raise FloodWaitError(seconds=120)

        # Simulate provider-side connection error
        if normalized_phone == MOCK_ERROR_PHONE:
            raise TelegramAuthError("Simulated Telegram gateway connection failure.")

        cid = f"chal_{uuid.uuid4().hex[:12]}"
        code_hash = f"hash_{secrets.token_hex(8)}"
        now = self._now()

        # Check special test cases
        is_2fa = normalized_phone == MOCK_2FA_USER_PHONE
        ttl = -10 if normalized_phone == MOCK_EXPIRED_PHONE else self.default_ttl
        expires_at = now + timedelta(seconds=ttl)

        # Deterministic synthetic user ID derived from phone
        tg_uid = 777000000 + abs(hash(normalized_phone)) % 900000

        challenge = TelegramChallengeResult(
            challenge_id=cid,
            phone_number=normalized_phone,
            phone_code_hash=code_hash,
            delivery_type="telegram_app",
            created_at=now,
            expires_at=expires_at,
            state=AuthState.CODE_REQUESTED,
            remaining_code_attempts=3,
            remaining_password_attempts=3,
            two_factor_required=is_2fa,
            expected_code=MOCK_DEFAULT_CODE,
            expected_password=MOCK_DEFAULT_2FA_PASSWORD if is_2fa else "",
            telegram_user_id=tg_uid,
            mock_session_payload=f"mock_telethon_session_string_for_{tg_uid}",
            proof_hash=proof_hash,
        )
        self._challenges[cid] = challenge
        return challenge

    def verify_code(self, challenge_id: str, code: str) -> VerificationResult:
        if challenge_id not in self._challenges:
            raise ChallengeNotFoundError(f"Challenge '{challenge_id}' not found.")

        chal = self._challenges[challenge_id]
        now = self._now()

        if chal.state != AuthState.CODE_REQUESTED:
            raise InvalidChallengeStateError(
                f"Cannot verify code for challenge in state '{chal.state}'. Expected 'CODE_REQUESTED'."
            )

        if now > chal.expires_at:
            # Mark expired
            self._challenges[challenge_id] = TelegramChallengeResult(
                **{**chal.__dict__, "state": AuthState.EXPIRED}
            )
            raise ChallengeExpiredError(f"Challenge '{challenge_id}' has expired.")

        clean_code = code.strip()
        if clean_code != chal.expected_code:
            remaining = chal.remaining_code_attempts - 1
            if remaining <= 0:
                self._challenges[challenge_id] = TelegramChallengeResult(
                    **{**chal.__dict__, "state": AuthState.FAILED, "remaining_code_attempts": 0}
                )
                raise RateLimitExceededError("Maximum code verification attempts exceeded.")

            self._challenges[challenge_id] = TelegramChallengeResult(
                **{**chal.__dict__, "remaining_code_attempts": remaining}
            )
            raise InvalidCodeError(f"Invalid verification code.", remaining_attempts=remaining)

        # Code matched successfully
        if chal.two_factor_required:
            self._challenges[challenge_id] = TelegramChallengeResult(
                **{**chal.__dict__, "state": AuthState.TWO_FACTOR_REQUIRED}
            )
            return VerificationResult(
                challenge_id=challenge_id,
                state=AuthState.TWO_FACTOR_REQUIRED,
                two_factor_required=True,
                remaining_attempts=chal.remaining_password_attempts,
                phone_number=chal.phone_number,
            )

        # Authentication complete (no 2FA)
        self._challenges[challenge_id] = TelegramChallengeResult(
            **{**chal.__dict__, "state": AuthState.AUTHENTICATED}
        )
        return VerificationResult(
            challenge_id=challenge_id,
            state=AuthState.AUTHENTICATED,
            two_factor_required=False,
            telegram_user_id=chal.telegram_user_id,
            telegram_username=f"mock_user_{chal.telegram_user_id % 1000}",
            telegram_first_name="Mock User",
            session_payload=chal.mock_session_payload,
            phone_number=chal.phone_number,
        )

    def verify_two_factor(self, challenge_id: str, password: str) -> VerificationResult:
        if challenge_id not in self._challenges:
            raise ChallengeNotFoundError(f"Challenge '{challenge_id}' not found.")

        chal = self._challenges[challenge_id]
        now = self._now()

        if chal.state != AuthState.TWO_FACTOR_REQUIRED:
            raise InvalidChallengeStateError(
                f"Cannot verify 2FA for challenge in state '{chal.state}'. Expected 'TWO_FACTOR_REQUIRED'."
            )

        if now > chal.expires_at:
            self._challenges[challenge_id] = TelegramChallengeResult(
                **{**chal.__dict__, "state": AuthState.EXPIRED}
            )
            raise ChallengeExpiredError(f"Challenge '{challenge_id}' has expired.")

        if password != chal.expected_password:
            remaining = chal.remaining_password_attempts - 1
            if remaining <= 0:
                self._challenges[challenge_id] = TelegramChallengeResult(
                    **{**chal.__dict__, "state": AuthState.FAILED, "remaining_password_attempts": 0}
                )
                raise RateLimitExceededError("Maximum 2FA password verification attempts exceeded.")

            self._challenges[challenge_id] = TelegramChallengeResult(
                **{**chal.__dict__, "remaining_password_attempts": remaining}
            )
            raise InvalidPasswordError("Invalid 2FA password.", remaining_attempts=remaining)

        # 2FA matched successfully
        self._challenges[challenge_id] = TelegramChallengeResult(
            **{**chal.__dict__, "state": AuthState.AUTHENTICATED}
        )
        return VerificationResult(
            challenge_id=challenge_id,
            state=AuthState.AUTHENTICATED,
            two_factor_required=True,
            telegram_user_id=chal.telegram_user_id,
            telegram_username=f"mock_user_{chal.telegram_user_id % 1000}",
            telegram_first_name="Mock 2FA User",
            session_payload=chal.mock_session_payload,
            phone_number=chal.phone_number,
        )

    def cancel_authentication(self, challenge_id: str) -> bool:
        if challenge_id not in self._challenges:
            raise ChallengeNotFoundError(f"Challenge '{challenge_id}' not found.")

        chal = self._challenges[challenge_id]
        if chal.state in (AuthState.AUTHENTICATED, AuthState.FAILED, AuthState.CANCELLED, AuthState.EXPIRED):
            raise InvalidChallengeStateError(f"Cannot cancel challenge in terminal state '{chal.state}'.")

        self._challenges[challenge_id] = TelegramChallengeResult(
            **{**chal.__dict__, "state": AuthState.CANCELLED}
        )
        return True

    def clear_pending_context(self, challenge_id: str) -> None:
        """Evict challenge context from memory post-encryption."""
        self._challenges.pop(challenge_id, None)

    def shutdown(self) -> None:
        """Clean up all challenges on provider shutdown."""
        self._challenges.clear()
