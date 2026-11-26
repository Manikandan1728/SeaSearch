"""
backend/tests/test_telethon_auth_provider.py — Offline Telethon Authentication Provider Tests.

Validates the production-oriented TelethonAuthProvider using an isolated mock client factory.
Guarantees:
  - 100% offline testing without Telegram API calls or live network connections.
  - Verification of MTProto session continuity between code request and sign-in.
  - Verified 64-bit Telegram numeric user identity binding.
  - Error mapping for FloodWait, invalid codes, expired codes, and 2FA step-up.
  - End-to-end integration through FastAPI TestClient with cookie and proof binding.
"""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from unittest.mock import MagicMock
import pytest
from fastapi.testclient import TestClient

from telethon.errors import (
    FloodWaitError as TelethonFloodWaitError,
    PasswordHashInvalidError,
    PhoneCodeExpiredError,
    PhoneCodeInvalidError,
    PhoneNumberInvalidError,
    SessionPasswordNeededError,
)

from backend.app.auth.crypto import AESGCMEncryptedSessionStorage
from backend.app.auth.dependencies import (
    CHALLENGE_COOKIE_NAME,
    AuthRateLimiter,
    get_auth_provider,
    get_encrypted_storage,
    get_key_provider,
    get_phone_rate_limiter,
    get_session_store,
)
from backend.app.auth.keys import InMemoryKeyProvider
from backend.app.auth.provider import (
    ChallengeExpiredError,
    ChallengeNotFoundError,
    FloodWaitError,
    InvalidChallengeStateError,
    InvalidCodeError,
    InvalidPasswordError,
    RateLimitExceededError,
    TelegramAuthError,
    TelegramChallengeResult,
    VerificationResult,
)
from backend.app.auth.schemas import AuthState
from backend.app.auth.session import InMemoryWebSessionStore
from backend.app.auth.telethon_provider import (
    DefaultTelethonClientFactory,
    ITelegramClient,
    ITelegramClientFactory,
    TelethonAuthProvider,
)
from backend.app.main import create_app


class MockTelethonClient:
    """Offline test double simulating Telethon TelegramClient behavior."""

    def __init__(self, session: Any = None) -> None:
        self.session_arg = session
        self.connected = False
        self.disconnected = False
        self.sent_code_hash = "mock_hash_xyz_789"
        self.simulated_user_id = 9876543210123456  # Full 64-bit Telegram user ID
        self.simulated_username = "telethon_pilot_user"
        self.simulated_first_name = "Pilot User"
        self.simulated_code = "12345"
        self.simulated_2fa_password = "correct_cloud_password"
        self.require_2fa = False
        self.floodwait_seconds = 0
        self.network_error = False
        self.invalid_phone_error = False
        self.expired_code_error = False
        self.saved_session_string = "1ApWapzMBu4_synthetic_telethon_string_session_64bit"
        self.last_sign_in_kwargs: dict[str, Any] = {}

    async def connect(self) -> None:
        if self.network_error:
            raise ConnectionError("Simulated MTProto connection failure.")
        self.connected = True

    async def disconnect(self) -> None:
        self.disconnected = True
        self.connected = False

    async def is_user_authorized(self) -> bool:
        return False

    async def send_code_request(self, phone: str, force_sms: bool = False) -> Any:
        if self.floodwait_seconds > 0:
            raise TelethonFloodWaitError(None, capture=self.floodwait_seconds)
        if self.invalid_phone_error:
            raise PhoneNumberInvalidError(None)

        sent = MagicMock()
        sent.phone_code_hash = self.sent_code_hash
        sent.type = MagicMock()
        type(sent.type).__name__ = "SentCodeTypeApp"
        sent.timeout = 300
        return sent

    async def sign_in(
        self,
        phone: str | None = None,
        code: str | None = None,
        *,
        password: str | None = None,
        phone_code_hash: str | None = None,
    ) -> Any:
        self.last_sign_in_kwargs = {
            "phone": phone,
            "code": code,
            "password": password,
            "phone_code_hash": phone_code_hash,
        }

        if self.floodwait_seconds > 0:
            raise TelethonFloodWaitError(None, capture=self.floodwait_seconds)

        if password is not None:
            if password != self.simulated_2fa_password:
                raise PasswordHashInvalidError(None)
            user = MagicMock()
            user.id = self.simulated_user_id
            user.username = self.simulated_username
            user.first_name = self.simulated_first_name
            return user

        if self.require_2fa:
            raise SessionPasswordNeededError(None)

        if self.expired_code_error:
            raise PhoneCodeExpiredError(None)

        if code != self.simulated_code:
            raise PhoneCodeInvalidError(None)

        user = MagicMock()
        user.id = self.simulated_user_id
        user.username = self.simulated_username
        user.first_name = self.simulated_first_name
        return user

    async def get_me(self) -> Any:
        user = MagicMock()
        user.id = self.simulated_user_id
        user.username = self.simulated_username
        user.first_name = self.simulated_first_name
        return user

    @property
    def session(self) -> Any:
        mock_sess = MagicMock()
        mock_sess.save.return_value = self.saved_session_string
        return mock_sess


class MockClientFactory(ITelegramClientFactory):
    """Factory yielding MockTelethonClient instances for deterministic testing."""

    def __init__(self, client_factory_fn=None) -> None:
        self.client_factory_fn = client_factory_fn or (lambda session: MockTelethonClient(session))
        self.created_clients: list[MockTelethonClient] = []

    def create_client(self, session: Any = None) -> ITelegramClient:
        c = self.client_factory_fn(session)
        self.created_clients.append(c)
        return c


# ------------------------------------------------------------------ #
# Unit Tests for TelethonAuthProvider
# ------------------------------------------------------------------ #


class TestTelethonAuthProviderBasics:
    def test_default_factory_validation(self):
        with pytest.raises(ValueError, match="TelethonClientFactory requires non-empty"):
            DefaultTelethonClientFactory(0, "")

        factory = DefaultTelethonClientFactory(12345, "fake_hash_value")
        assert factory.api_id == 12345
        assert factory.api_hash == "fake_hash_value"

    def test_request_code_success_retains_hash_and_proof(self):
        mock_client = MockTelethonClient()
        factory = MockClientFactory(lambda s: mock_client)
        provider = TelethonAuthProvider(factory, default_ttl_seconds=300)

        proof_hash = "fake_sha256_verifier_1234567890abcdef"
        chal = provider.request_code("+12025550199", proof_hash=proof_hash)

        assert chal.challenge_id.startswith("chal_")
        assert chal.phone_number == "+12025550199"
        assert chal.phone_code_hash == "mock_hash_xyz_789"
        assert chal.delivery_type == "telegram_app"
        assert chal.state == AuthState.CODE_REQUESTED
        assert chal.proof_hash == proof_hash
        assert chal.expires_at > chal.created_at

        # Verify get_challenge returns the same state
        inspect_chal = provider.get_challenge(chal.challenge_id)
        assert inspect_chal is not None
        assert inspect_chal.challenge_id == chal.challenge_id
        assert inspect_chal.proof_hash == proof_hash

    def test_mtproto_session_continuity_between_request_and_verify(self):
        mock_client = MockTelethonClient()
        factory = MockClientFactory(lambda s: mock_client)
        provider = TelethonAuthProvider(factory)

        chal = provider.request_code("+12025550199")

        # Verify code using the same challenge
        result = provider.verify_code(chal.challenge_id, "12345")

        assert result.state == AuthState.AUTHENTICATED
        assert result.telegram_user_id == 9876543210123456
        assert result.session_payload == "1ApWapzMBu4_synthetic_telethon_string_session_64bit"

        # Verify that sign_in received the exact phone_code_hash retained from request_code
        assert mock_client.last_sign_in_kwargs["phone_code_hash"] == "mock_hash_xyz_789"
        assert mock_client.last_sign_in_kwargs["code"] == "12345"
        assert mock_client.last_sign_in_kwargs["phone"] == "+12025550199"

    def test_verify_code_invalid_digits_decrements_attempts(self):
        mock_client = MockTelethonClient()
        factory = MockClientFactory(lambda s: mock_client)
        provider = TelethonAuthProvider(factory)

        chal = provider.request_code("+12025550199")

        # Attempt 1: wrong code
        with pytest.raises(InvalidCodeError) as exc_info:
            provider.verify_code(chal.challenge_id, "99999")
        assert exc_info.value.remaining_attempts == 2

        # Challenge inspect confirms decremented attempts
        chal_state = provider.get_challenge(chal.challenge_id)
        assert chal_state.remaining_code_attempts == 2

        # Attempt 2: wrong code
        with pytest.raises(InvalidCodeError) as exc_info:
            provider.verify_code(chal.challenge_id, "99999")
        assert exc_info.value.remaining_attempts == 1

        # Attempt 3: lockout
        with pytest.raises(RateLimitExceededError):
            provider.verify_code(chal.challenge_id, "99999")

        # State transitions to FAILED
        chal_state = provider.get_challenge(chal.challenge_id)
        assert chal_state.state == AuthState.FAILED

    def test_verify_code_expired_code_maps_correctly(self):
        mock_client = MockTelethonClient()
        mock_client.expired_code_error = True
        factory = MockClientFactory(lambda s: mock_client)
        provider = TelethonAuthProvider(factory)

        chal = provider.request_code("+12025550199")

        with pytest.raises(ChallengeExpiredError):
            provider.verify_code(chal.challenge_id, "12345")

        chal_state = provider.get_challenge(chal.challenge_id)
        assert chal_state.state == AuthState.EXPIRED

    def test_2fa_step_up_flow_continuity(self):
        mock_client = MockTelethonClient()
        mock_client.require_2fa = True
        factory = MockClientFactory(lambda s: mock_client)
        provider = TelethonAuthProvider(factory)

        chal = provider.request_code("+12025550199")

        # Code verification triggers 2FA requirement
        result = provider.verify_code(chal.challenge_id, "12345")
        assert result.state == AuthState.TWO_FACTOR_REQUIRED
        assert result.two_factor_required is True

        # Challenge state transitioned to TWO_FACTOR_REQUIRED
        chal_state = provider.get_challenge(chal.challenge_id)
        assert chal_state.state == AuthState.TWO_FACTOR_REQUIRED
        assert chal_state.two_factor_required is True

        # Submit wrong 2FA password -> InvalidPasswordError
        with pytest.raises(InvalidPasswordError) as exc_info:
            provider.verify_two_factor(chal.challenge_id, "wrong_pw")
        assert exc_info.value.remaining_attempts == 2

        # Submit correct 2FA password -> Authenticated
        final_result = provider.verify_two_factor(chal.challenge_id, "correct_cloud_password")
        assert final_result.state == AuthState.AUTHENTICATED
        assert final_result.telegram_user_id == 9876543210123456
        assert final_result.session_payload == "1ApWapzMBu4_synthetic_telethon_string_session_64bit"

    def test_floodwait_mapping(self):
        mock_client = MockTelethonClient()
        mock_client.floodwait_seconds = 180
        factory = MockClientFactory(lambda s: mock_client)
        provider = TelethonAuthProvider(factory)

        with pytest.raises(FloodWaitError) as exc_info:
            provider.request_code("+12025550199")
        assert exc_info.value.seconds == 180

    def test_network_connection_error_mapping(self):
        mock_client = MockTelethonClient()
        mock_client.network_error = True
        factory = MockClientFactory(lambda s: mock_client)
        provider = TelethonAuthProvider(factory)

        with pytest.raises(TelegramAuthError, match="Telegram gateway error"):
            provider.request_code("+12025550199")

    def test_invalid_phone_number_mapping(self):
        mock_client = MockTelethonClient()
        mock_client.invalid_phone_error = True
        factory = MockClientFactory(lambda s: mock_client)
        provider = TelethonAuthProvider(factory)

        with pytest.raises(TelegramAuthError, match="Invalid phone number"):
            provider.request_code("+12025550199")

    def test_cancel_authentication_and_cleanup(self):
        mock_client = MockTelethonClient()
        factory = MockClientFactory(lambda s: mock_client)
        provider = TelethonAuthProvider(factory)

        chal = provider.request_code("+12025550199")

        assert provider.cancel_authentication(chal.challenge_id) is True

        # Client was safely disconnected
        assert mock_client.disconnected is True

        # Challenge is CANCELLED
        chal_state = provider.get_challenge(chal.challenge_id)
        assert chal_state.state == AuthState.CANCELLED

        # Cannot cancel again -> InvalidChallengeStateError
        with pytest.raises(InvalidChallengeStateError):
            provider.cancel_authentication(chal.challenge_id)

    def test_simulated_expiration_fails_closed(self):
        now_time = datetime(2026, 11, 23, 12, 0, 0, tzinfo=UTC)
        current_time = [now_time]

        def fake_clock():
            return current_time[0]

        mock_client = MockTelethonClient()
        factory = MockClientFactory(lambda s: mock_client)
        provider = TelethonAuthProvider(factory, default_ttl_seconds=300, clock_fn=fake_clock)

        chal = provider.request_code("+12025550199")

        # Advance clock by 301 seconds
        current_time[0] = now_time + timedelta(seconds=301)

        # Attempting verify_code after expiration fails with ChallengeExpiredError
        with pytest.raises(ChallengeExpiredError):
            provider.verify_code(chal.challenge_id, "12345")


# ------------------------------------------------------------------ #
# FastAPI Integration Tests with TelethonAuthProvider
# ------------------------------------------------------------------ #


@pytest.fixture
def telethon_auth_app():
    """Builds FastAPI app configured with TelethonAuthProvider using MockTelethonClient."""
    key_provider = InMemoryKeyProvider()
    encrypted_storage = AESGCMEncryptedSessionStorage(key_provider)
    session_store = InMemoryWebSessionStore(default_ttl_seconds=3600)
    rate_limiter = AuthRateLimiter(max_requests=10, window_seconds=300)

    mock_client = MockTelethonClient()
    factory = MockClientFactory(lambda s: mock_client)
    telethon_provider = TelethonAuthProvider(factory)

    app = create_app()
    app.dependency_overrides[get_key_provider] = lambda: key_provider
    app.dependency_overrides[get_encrypted_storage] = lambda: encrypted_storage
    app.dependency_overrides[get_auth_provider] = lambda: telethon_provider
    app.dependency_overrides[get_session_store] = lambda: session_store
    app.dependency_overrides[get_phone_rate_limiter] = lambda: rate_limiter

    return {
        "app": app,
        "telethon_provider": telethon_provider,
        "mock_client": mock_client,
        "encrypted_storage": encrypted_storage,
        "session_store": session_store,
    }


class TestTelethonFastAPIIntegration:
    def test_full_login_flow_with_telethon_provider_and_challenge_binding(
        self, telethon_auth_app
    ):
        with TestClient(telethon_auth_app["app"]) as client:
            # 1. Request code -> issues challenge cookie with 256-bit proof
            res_phone = client.post(
                "/api/auth/phone",
                json={"phone_number": "+12025550199"},
            )
            assert res_phone.status_code == 200
            data_phone = res_phone.json()
            challenge_id = data_phone["challenge_id"]

            challenge_cookie = client.cookies.get(CHALLENGE_COOKIE_NAME)
            assert challenge_cookie is not None
            assert challenge_cookie.startswith("cp_")

            # 2. Verify code carrying the challenge cookie -> success 200
            res_verify = client.post(
                "/api/auth/verify-code",
                json={"challenge_id": challenge_id, "code": "12345"},
            )
            assert res_verify.status_code == 200
            data_verify = res_verify.json()

            assert data_verify["authenticated"] is True
            # Verified identity derives from 64-bit Telegram user ID
            assert data_verify["user"]["telegram_user_id"] == 9876543210123456
            assert data_verify["user"]["user_id"] == "usr_9876543210123456"

            # Challenge cookie is cleared
            assert client.cookies.get(CHALLENGE_COOKIE_NAME) is None

            # Web session cookie is active
            assert client.cookies.get("seasearch_session") is not None

            # StringSession is stored encrypted under usr_9876543210123456
            enc_storage = telethon_auth_app["encrypted_storage"]
            decrypted_session = enc_storage.retrieve_session("usr_9876543210123456")
            assert "1ApWapzMBu4_synthetic_telethon_string_session_64bit" in decrypted_session

    def test_telethon_provider_rejects_hijacking_without_proof_cookie(
        self, telethon_auth_app
    ):
        with TestClient(telethon_auth_app["app"]) as client:
            res_phone = client.post(
                "/api/auth/phone",
                json={"phone_number": "+12025550199"},
            )
            challenge_id = res_phone.json()["challenge_id"]

            # Clear challenge cookie
            client.cookies.clear()

            # Attempt verify code without challenge cookie -> 403 Forbidden
            res_verify = client.post(
                "/api/auth/verify-code",
                json={"challenge_id": challenge_id, "code": "12345"},
            )
            assert res_verify.status_code == 403
            assert "missing browser challenge proof" in res_verify.json()["detail"].lower()


class TestTelethonProviderSecurityAndIsolation:
    def test_provider_interface_conformance(self):
        mock_client = MockTelethonClient()
        factory = MockClientFactory(lambda s: mock_client)
        provider = TelethonAuthProvider(factory)
        from backend.app.auth.provider import ITelegramAuthProvider

        assert isinstance(provider, ITelegramAuthProvider)
        assert hasattr(provider, "request_code")
        assert hasattr(provider, "get_challenge")
        assert hasattr(provider, "verify_code")
        assert hasattr(provider, "verify_two_factor")
        assert hasattr(provider, "cancel_authentication")

    def test_default_auth_provider_remains_mock(self):
        from backend.app.auth.dependencies import get_auth_provider
        from backend.app.auth.provider import MockTelegramAuthProvider

        default_provider = get_auth_provider()
        assert isinstance(default_provider, MockTelegramAuthProvider)
        assert not isinstance(default_provider, TelethonAuthProvider)

    def test_missing_challenge_fails_closed(self):
        mock_client = MockTelethonClient()
        factory = MockClientFactory(lambda s: mock_client)
        provider = TelethonAuthProvider(factory)

        with pytest.raises(ChallengeNotFoundError):
            provider.verify_code("chal_nonexistent_123", "12345")

        with pytest.raises(ChallengeNotFoundError):
            provider.verify_two_factor("chal_nonexistent_123", "password")

        with pytest.raises(ChallengeNotFoundError):
            provider.cancel_authentication("chal_nonexistent_123")

    def test_two_simultaneous_challenges_and_users_remain_isolated(self):
        client1 = MockTelethonClient()
        client1.sent_code_hash = "hash_user1"
        client1.simulated_user_id = 1111111111111111

        client2 = MockTelethonClient()
        client2.sent_code_hash = "hash_user2"
        client2.simulated_user_id = 2222222222222222

        clients = [client1, client2]
        factory = MockClientFactory(lambda s: clients.pop(0))
        provider = TelethonAuthProvider(factory)

        chal1 = provider.request_code("+12025550101")
        chal2 = provider.request_code("+12025550102")

        assert chal1.challenge_id != chal2.challenge_id
        assert chal1.phone_code_hash == "hash_user1"
        assert chal2.phone_code_hash == "hash_user2"

        # Verify challenge 1
        res1 = provider.verify_code(chal1.challenge_id, "12345")
        assert res1.telegram_user_id == 1111111111111111
        assert res1.state == AuthState.AUTHENTICATED

        # Challenge 2 remains CODE_REQUESTED
        chal2_state = provider.get_challenge(chal2.challenge_id)
        assert chal2_state.state == AuthState.CODE_REQUESTED

        # Verify challenge 2
        res2 = provider.verify_code(chal2.challenge_id, "12345")
        assert res2.telegram_user_id == 2222222222222222
        assert res2.state == AuthState.AUTHENTICATED

    def test_replay_authenticated_challenge_rejected(self):
        mock_client = MockTelethonClient()
        factory = MockClientFactory(lambda s: mock_client)
        provider = TelethonAuthProvider(factory)

        chal = provider.request_code("+12025550199")
        provider.verify_code(chal.challenge_id, "12345")

        # Second verification attempt must raise InvalidChallengeStateError
        with pytest.raises(InvalidChallengeStateError, match="Cannot verify code"):
            provider.verify_code(chal.challenge_id, "12345")

    def test_two_factor_lockout_on_exhausted_attempts(self):
        mock_client = MockTelethonClient()
        mock_client.require_2fa = True
        factory = MockClientFactory(lambda s: mock_client)
        provider = TelethonAuthProvider(factory)

        chal = provider.request_code("+12025550199")
        provider.verify_code(chal.challenge_id, "12345")

        # 3 wrong attempts
        with pytest.raises(InvalidPasswordError):
            provider.verify_two_factor(chal.challenge_id, "wrong1")
        with pytest.raises(InvalidPasswordError):
            provider.verify_two_factor(chal.challenge_id, "wrong2")
        with pytest.raises(RateLimitExceededError):
            provider.verify_two_factor(chal.challenge_id, "wrong3")

        chal_state = provider.get_challenge(chal.challenge_id)
        assert chal_state.state == AuthState.FAILED

    def test_empty_or_whitespace_code_fails_cleanly(self):
        mock_client = MockTelethonClient()
        factory = MockClientFactory(lambda s: mock_client)
        provider = TelethonAuthProvider(factory)

        chal = provider.request_code("+12025550199")
        with pytest.raises(InvalidCodeError, match="cannot be empty"):
            provider.verify_code(chal.challenge_id, "   ")

    def test_cancel_idempotence_and_terminal_rejection(self):
        mock_client = MockTelethonClient()
        factory = MockClientFactory(lambda s: mock_client)
        provider = TelethonAuthProvider(factory)

        chal = provider.request_code("+12025550199")
        assert provider.cancel_authentication(chal.challenge_id) is True

        with pytest.raises(InvalidChallengeStateError):
            provider.cancel_authentication(chal.challenge_id)

