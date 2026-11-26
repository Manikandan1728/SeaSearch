"""
backend/app/auth — SeaSearch Multi-User Authentication Foundation.

Provides modular abstractions for Telegram MTProto authentication challenges,
authentication state machines, web session token management, and encrypted
Telegram session storage.
"""

from __future__ import annotations

from backend.app.auth.crypto import (
    AESGCMEncryptedSessionStorage,
    EncryptedPayload,
    IEncryptedSessionStorage,
    MockEncryptedSessionStorage,
    TamperedCiphertextError,
)
from backend.app.auth.dependencies import (
    build_auth_provider,
    get_auth_provider,
    reset_auth_provider,
)
from backend.app.auth.keys import IKeyProvider, InMemoryKeyProvider, KeyNotFoundError, KeyRevokedError
from backend.app.auth.provider import (
    ChallengeExpiredError,
    ChallengeNotFoundError,
    FloodWaitError,
    ITelegramAuthProvider,
    InvalidChallengeStateError,
    InvalidCodeError,
    InvalidPasswordError,
    MockTelegramAuthProvider,
    RateLimitExceededError,
    TelegramChallengeResult,
    VerificationResult,
)
from backend.app.auth.schemas import (
    AuthenticatedUser,
    AuthenticationStateResponse,
    AuthState,
    LogoutResponse,
    PhoneCodeChallenge,
    PhoneCodeVerificationRequest,
    PhoneNumberRequest,
    SessionStatusResponse,
    TwoFactorVerificationRequest,
    WebSessionResponse,
    mask_phone_number,
    validate_e164_phone,
)
from backend.app.auth.session import (
    IWebSessionStore,
    InMemoryWebSessionStore,
    SessionExpiredError,
    SessionNotFoundError,
    SessionRevokedError,
    WebSession,
)
from backend.app.auth.state_machine import (
    AuthenticationSession,
    AuthenticationStateMachine,
    InvalidStateTransitionError,
)
from backend.app.auth.telethon_provider import (
    DefaultTelethonClientFactory,
    ITelegramClient,
    ITelegramClientFactory,
    TelethonAuthProvider,
    TelethonEventLoopWorker,
)

__all__ = [
    "AESGCMEncryptedSessionStorage",
    "AuthenticatedUser",
    "AuthenticationSession",
    "AuthenticationStateMachine",
    "AuthenticationStateResponse",
    "AuthState",
    "ChallengeExpiredError",
    "ChallengeNotFoundError",
    "DefaultTelethonClientFactory",
    "EncryptedPayload",
    "FloodWaitError",
    "IEncryptedSessionStorage",
    "IKeyProvider",
    "ITelegramAuthProvider",
    "ITelegramClient",
    "ITelegramClientFactory",
    "IWebSessionStore",
    "InMemoryKeyProvider",
    "InMemoryWebSessionStore",
    "InvalidChallengeStateError",
    "InvalidCodeError",
    "InvalidPasswordError",
    "InvalidStateTransitionError",
    "KeyNotFoundError",
    "KeyRevokedError",
    "LogoutResponse",
    "MockEncryptedSessionStorage",
    "MockTelegramAuthProvider",
    "PhoneCodeChallenge",
    "PhoneCodeVerificationRequest",
    "PhoneNumberRequest",
    "RateLimitExceededError",
    "SessionExpiredError",
    "SessionNotFoundError",
    "SessionRevokedError",
    "SessionStatusResponse",
    "TamperedCiphertextError",
    "TelegramChallengeResult",
    "TelethonAuthProvider",
    "TelethonEventLoopWorker",
    "TwoFactorVerificationRequest",
    "VerificationResult",
    "WebSession",
    "WebSessionResponse",
    "build_auth_provider",
    "get_auth_provider",
    "mask_phone_number",
    "reset_auth_provider",
    "validate_e164_phone",
]
