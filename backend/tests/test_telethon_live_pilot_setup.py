"""
backend/tests/test_telethon_live_pilot_setup.py — Offline Live-Pilot Configuration, Lifespan, and Eviction Tests.

Validates the implementation of Phase 8B-3B-2B-Setup:
  - Explicit, fail-closed configuration for selecting the real Telethon authentication provider.
  - MockTelegramAuthProvider as default across active environment, startup, and imports.
  - Deterministic FastAPI lifespan startup and shutdown integration for auth providers and event-loop workers.
  - Post-encryption pending-context eviction on successful OTP and 2FA authentication paths.
  - Safe error handling on encryption or persistence failure (no session cookie or token issued).
  - Strict zero-network guard verifying no live sockets or external connections are attempted.
"""

from __future__ import annotations

import asyncio
from datetime import UTC, datetime, timedelta
import socket
from typing import Any
from unittest.mock import MagicMock, patch
import pytest
from fastapi.testclient import TestClient
from pydantic import SecretStr

from backend.app.auth.crypto import AESGCMEncryptedSessionStorage, CryptoError
from backend.app.auth.dependencies import (
    CHALLENGE_COOKIE_NAME,
    AuthRateLimiter,
    build_auth_provider,
    get_auth_provider,
    get_encrypted_storage,
    get_key_provider,
    get_phone_rate_limiter,
    get_session_store,
    reset_auth_provider,
)
from backend.app.auth.keys import InMemoryKeyProvider
from backend.app.auth.provider import (
    AuthState,
    ChallengeNotFoundError,
    ITelegramAuthProvider,
    MockTelegramAuthProvider,
    TelegramChallengeResult,
    VerificationResult,
)
from backend.app.auth.session import InMemoryWebSessionStore
from backend.app.auth.telethon_provider import (
    ITelegramClient,
    ITelegramClientFactory,
    TelethonAuthProvider,
    TelethonEventLoopWorker,
)
from backend.app.core.config import Settings
from backend.app.main import create_app


# ============================================================================== #
# Test Fixtures & Doubles
# ============================================================================== #

class SpyTelethonClient:
    """Test double recording disconnect calls and verifying event-loop affinity."""

    def __init__(self, session: Any = None) -> None:
        self.session_arg = session
        self.connected = False
        self.disconnected = False
        self.sent_code_hash = "mock_setup_hash_456"
        self.simulated_user_id = 8877665544332211
        self.simulated_username = "setup_test_user"
        self.simulated_first_name = "Setup User"
        self.simulated_code = "77777"
        self.simulated_2fa_password = "setup_2fa_password"
        self.require_2fa = False
        self.saved_session_string = "1ApWapzMBu4_synthetic_setup_session_payload"
        self.owning_loop: asyncio.AbstractEventLoop | None = None
        self.disconnect_loop: asyncio.AbstractEventLoop | None = None

    async def connect(self) -> None:
        self.owning_loop = asyncio.get_running_loop()
        self.connected = True
        self.disconnected = False

    async def disconnect(self) -> None:
        self.disconnect_loop = asyncio.get_running_loop()
        self.disconnected = True
        self.connected = False

    async def is_user_authorized(self) -> bool:
        return False

    async def send_code_request(self, phone: str, force_sms: bool = False) -> Any:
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
        from telethon.errors import PasswordHashInvalidError, PhoneCodeInvalidError, SessionPasswordNeededError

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
        sess = MagicMock()
        sess.save.return_value = self.saved_session_string
        return sess


class SpyClientFactory(ITelegramClientFactory):
    def __init__(self) -> None:
        self.clients: list[SpyTelethonClient] = []

    def create_client(self, session: Any = None) -> SpyTelethonClient:
        client = SpyTelethonClient(session)
        self.clients.append(client)
        return client


# ============================================================================== #
# Part B: Fail-Closed Provider Configuration Tests
# ============================================================================== #

class TestFailClosedProviderConfiguration:
    def test_mock_provider_is_default(self):
        settings = Settings()
        assert settings.telegram_auth_provider == "mock"
        assert settings.telegram_live_auth_enabled is False

    def test_missing_provider_setting_selects_mock(self):
        settings = Settings(telegram_auth_provider=None)
        assert settings.telegram_auth_provider == "mock"
        assert settings.telegram_live_auth_enabled is False

    def test_explicit_mock_selection_works(self):
        settings = Settings(telegram_auth_provider="mock", telegram_live_auth_enabled=False)
        assert settings.telegram_auth_provider == "mock"
        assert settings.telegram_live_auth_enabled is False

    def test_unknown_provider_value_is_rejected(self):
        with pytest.raises(ValueError, match="Unknown TELEGRAM_AUTH_PROVIDER: 'unsupported_foo'"):
            Settings(telegram_auth_provider="unsupported_foo")

    def test_case_insensitive_provider_selection(self):
        settings = Settings(telegram_auth_provider="MoCk")
        assert settings.telegram_auth_provider == "mock"

    def test_credentials_alone_do_not_activate_telethon(self):
        """Having API ID and API hash in environment does NOT activate Telethon."""
        settings = Settings(
            telegram_api_id=12345,
            telegram_api_hash="synthetic_hash_value_12345",
        )
        assert settings.telegram_auth_provider == "mock"
        assert settings.telegram_live_auth_enabled is False
        assert settings.has_telegram_credentials is True

    def test_production_app_env_does_not_activate_telethon(self):
        settings = Settings(app_env="production")
        assert settings.telegram_auth_provider == "mock"
        assert settings.telegram_live_auth_enabled is False

    def test_telethon_without_live_authorization_is_rejected(self):
        """Setting provider='telethon' while live flag is False must fail closed."""
        with pytest.raises(ValueError, match="TELEGRAM_AUTH_PROVIDER is set to 'telethon' but TELEGRAM_LIVE_AUTH_ENABLED is False"):
            Settings(telegram_auth_provider="telethon", telegram_live_auth_enabled=False)

    def test_mock_with_live_enabled_is_rejected(self):
        """Mock provider with live_auth_enabled=True is inconsistent; must fail closed."""
        with pytest.raises(ValueError, match="Inconsistent configuration: TELEGRAM_LIVE_AUTH_ENABLED cannot be True when TELEGRAM_AUTH_PROVIDER is 'mock'"):
            Settings(telegram_auth_provider="mock", telegram_live_auth_enabled=True)

    def test_missing_api_id_rejected_when_live_telethon_configured(self):
        with pytest.raises(ValueError, match="TELEGRAM_API_ID is missing or invalid"):
            Settings(
                telegram_auth_provider="telethon",
                telegram_live_auth_enabled=True,
                telegram_api_id=None,
                telegram_api_hash="valid_hash_synthetic",
            )

    def test_missing_api_hash_rejected_when_live_telethon_configured(self):
        with pytest.raises(ValueError, match="TELEGRAM_API_HASH is missing or empty"):
            Settings(
                telegram_auth_provider="telethon",
                telegram_live_auth_enabled=True,
                telegram_api_id=12345,
                telegram_api_hash=None,
            )

    def test_empty_api_hash_rejected_when_live_telethon_configured(self):
        with pytest.raises(ValueError, match="TELEGRAM_API_HASH is missing or empty"):
            Settings(
                telegram_auth_provider="telethon",
                telegram_live_auth_enabled=True,
                telegram_api_id=12345,
                telegram_api_hash="",
            )

    def test_invalid_negative_api_id_rejected(self):
        with pytest.raises(ValueError, match="TELEGRAM_API_ID must be a positive integer"):
            Settings(telegram_api_id=-99)

    def test_credentials_remain_masked_in_safe_dict_and_exceptions(self):
        secret_raw = "super_confidential_telethon_hash_99999"
        settings = Settings(
            telegram_api_id=98765,
            telegram_api_hash=secret_raw,
        )
        safe = settings.safe_dict()
        assert "telegram_api_hash" not in safe
        assert "telegram_api_id" not in safe
        assert secret_raw not in str(safe)
        assert safe["telegram_auth_provider"] == "mock"
        assert safe["telegram_live_auth_enabled"] is False

    def test_build_auth_provider_default_mock(self):
        provider = build_auth_provider()
        assert isinstance(provider, MockTelegramAuthProvider)

    def test_build_auth_provider_telethon_construction_with_factory(self):
        settings = Settings(
            telegram_auth_provider="telethon",
            telegram_live_auth_enabled=True,
            telegram_api_id=99999,
            telegram_api_hash="valid_synthetic_hash",
        )
        factory = SpyClientFactory()
        provider = build_auth_provider(settings=settings, client_factory=factory)
        try:
            assert isinstance(provider, TelethonAuthProvider)
            assert provider.client_factory is factory
        finally:
            provider.shutdown()

    def test_get_auth_provider_returns_mock_by_default(self):
        reset_auth_provider()
        try:
            provider = get_auth_provider()
            assert isinstance(provider, MockTelegramAuthProvider)
        finally:
            reset_auth_provider()


# ============================================================================== #
# Part C: FastAPI Lifespan Integration Tests
# ============================================================================== #

class TestFastApiLifespanIntegration:
    def test_fastapi_startup_and_shutdown_mock_mode(self):
        app = create_app()
        with TestClient(app) as client:
            resp = client.get("/api/v1/health")
            assert resp.status_code == 200
            # Startup attached provider to app.state
            assert hasattr(app.state, "auth_provider")
            assert isinstance(app.state.auth_provider, MockTelegramAuthProvider)

        # Upon shutdown, provider is cleared from app.state
        assert getattr(app.state, "auth_provider", None) is None

    def test_lifespan_invokes_provider_shutdown(self):
        mock_provider = MagicMock(spec=ITelegramAuthProvider)
        mock_provider.shutdown = MagicMock()

        app = create_app()
        app.state.auth_provider = mock_provider

        with TestClient(app):
            pass

        mock_provider.shutdown.assert_called_once()
        assert getattr(app.state, "auth_provider", None) is None

    def test_lifespan_invokes_telethon_provider_shutdown_and_stops_worker(self):
        factory = SpyClientFactory()
        telethon_provider = TelethonAuthProvider(client_factory=factory)
        worker = telethon_provider.event_loop_worker
        assert worker.is_running()

        app = create_app()
        app.state.auth_provider = telethon_provider

        with TestClient(app):
            # Provider is running during app lifespan
            assert worker.is_running()

        # After TestClient context exit, worker is stopped cleanly
        assert not worker.is_running()
        assert getattr(app.state, "auth_provider", None) is None

    def test_lifespan_disconnects_pending_clients_on_owning_loop(self):
        factory = SpyClientFactory()
        telethon_provider = TelethonAuthProvider(client_factory=factory)
        worker = telethon_provider.event_loop_worker

        # Create a pending challenge with connected client
        chal = telethon_provider.request_code("+12025550199")
        client = factory.clients[0]
        assert client.connected is True
        assert client.disconnected is False

        app = create_app()
        app.state.auth_provider = telethon_provider

        with TestClient(app):
            pass

        # Verification: client was disconnected on its owning loop
        assert client.disconnected is True
        assert client.disconnect_loop is not None
        assert client.disconnect_loop is client.owning_loop
        assert not worker.is_running()

    def test_repeated_shutdown_is_safe(self):
        provider = MockTelegramAuthProvider()
        provider.shutdown()
        provider.shutdown()  # Should not raise

        factory = SpyClientFactory()
        tp = TelethonAuthProvider(client_factory=factory)
        tp.shutdown()
        tp.shutdown()  # Should not raise

    def test_dependency_override_shutdown_handled(self):
        """When dependency override provides a custom provider, lifespan shuts it down."""
        custom_provider = MagicMock(spec=ITelegramAuthProvider)
        custom_provider.shutdown = MagicMock()

        app = create_app()
        app.dependency_overrides[get_auth_provider] = lambda: custom_provider

        with TestClient(app):
            pass

        custom_provider.shutdown.assert_called_once()

    def test_multiple_app_instances_do_not_share_closed_workers(self):
        """Two distinct apps each manage independent providers without cross-contamination."""
        factory1 = SpyClientFactory()
        p1 = TelethonAuthProvider(client_factory=factory1)

        factory2 = SpyClientFactory()
        p2 = TelethonAuthProvider(client_factory=factory2)

        app1 = create_app()
        app1.state.auth_provider = p1

        app2 = create_app()
        app2.state.auth_provider = p2

        # Run app1 lifespan to completion
        with TestClient(app1):
            assert p1.event_loop_worker.is_running()

        assert not p1.event_loop_worker.is_running()

        # App2's worker must remain running and isolated
        assert p2.event_loop_worker.is_running()

        with TestClient(app2):
            assert p2.event_loop_worker.is_running()

        assert not p2.event_loop_worker.is_running()


# ============================================================================== #
# Part D: Post-Encryption Pending-Context Eviction Tests
# ============================================================================== #

class TestPostEncryptionContextEviction:
    @pytest.fixture
    def auth_env(self):
        factory = SpyClientFactory()
        provider = TelethonAuthProvider(client_factory=factory)
        key_provider = InMemoryKeyProvider()
        storage = AESGCMEncryptedSessionStorage(key_provider)
        session_store = InMemoryWebSessionStore()
        phone_limiter = AuthRateLimiter(max_requests=10, window_seconds=60)

        app = create_app()
        app.dependency_overrides[get_auth_provider] = lambda: provider
        app.dependency_overrides[get_key_provider] = lambda: key_provider
        app.dependency_overrides[get_encrypted_storage] = lambda: storage
        app.dependency_overrides[get_session_store] = lambda: session_store
        app.dependency_overrides[get_phone_rate_limiter] = lambda: phone_limiter

        with TestClient(app) as client:
            yield client, provider, factory, storage, session_store
        provider.shutdown()

    def test_otp_success_stores_session_and_evicts_pending_context(self, auth_env):
        client, provider, factory, storage, session_store = auth_env

        # 1. Initiate challenge
        res_phone = client.post("/api/auth/phone", json={"phone_number": "+12025550199"})
        assert res_phone.status_code == 200
        cid = res_phone.json()["challenge_id"]
        challenge_cookie = res_phone.cookies.get(CHALLENGE_COOKIE_NAME)
        assert challenge_cookie is not None

        # Confirm challenge exists in provider before verification
        assert provider.get_challenge(cid) is not None

        # 2. Verify OTP
        client.cookies.set(CHALLENGE_COOKIE_NAME, challenge_cookie, domain="testserver.local")
        res_verify = client.post(
            "/api/auth/verify-code",
            json={"challenge_id": cid, "code": "77777"},
        )
        assert res_verify.status_code == 200
        data = res_verify.json()
        assert data["authenticated"] is True
        user_id = data["user"]["user_id"]

        # Encrypted session is stored
        assert storage.retrieve_session(user_id) == "1ApWapzMBu4_synthetic_setup_session_payload"

        # Pending context was evicted post-encryption
        assert provider.get_challenge(cid) is None
        assert cid not in provider._pending_contexts

    def test_2fa_success_stores_session_and_evicts_pending_context(self, auth_env):
        client, provider, factory, storage, session_store = auth_env

        res_phone = client.post("/api/auth/phone", json={"phone_number": "+12025550199"})
        cid = res_phone.json()["challenge_id"]
        challenge_cookie = res_phone.cookies.get(CHALLENGE_COOKIE_NAME)

        # Demand 2FA
        factory.clients[0].require_2fa = True

        client.cookies.set(CHALLENGE_COOKIE_NAME, challenge_cookie, domain="testserver.local")
        res_otp = client.post(
            "/api/auth/verify-code",
            json={"challenge_id": cid, "code": "77777"},
        )
        assert res_otp.status_code == 200
        assert res_otp.json()["state"] == "TWO_FACTOR_REQUIRED"

        # Context must still exist during 2FA pending phase
        assert provider.get_challenge(cid) is not None

        # Verify 2FA
        res_2fa = client.post(
            "/api/auth/verify-2fa",
            json={"challenge_id": cid, "password": "setup_2fa_password"},
        )
        assert res_2fa.status_code == 200
        data = res_2fa.json()
        assert data["authenticated"] is True
        user_id = data["user"]["user_id"]

        # Encrypted session is stored
        assert storage.retrieve_session(user_id) == "1ApWapzMBu4_synthetic_setup_session_payload"

        # Context is evicted post-encryption
        assert provider.get_challenge(cid) is None
        assert cid not in provider._pending_contexts

    def test_evicted_challenge_cannot_be_replayed(self, auth_env):
        client, provider, factory, storage, session_store = auth_env

        res_phone = client.post("/api/auth/phone", json={"phone_number": "+12025550199"})
        cid = res_phone.json()["challenge_id"]
        challenge_cookie = res_phone.cookies.get(CHALLENGE_COOKIE_NAME)

        # Successful verification
        client.cookies.set(CHALLENGE_COOKIE_NAME, challenge_cookie, domain="testserver.local")
        res_verify = client.post(
            "/api/auth/verify-code",
            json={"challenge_id": cid, "code": "77777"},
        )
        assert res_verify.status_code == 200

        # Attempt replay: should fail with 404 Challenge Not Found because it was evicted
        client.cookies.set(CHALLENGE_COOKIE_NAME, challenge_cookie, domain="testserver.local")
        res_replay = client.post(
            "/api/auth/verify-code",
            json={"challenge_id": cid, "code": "77777"},
        )
        assert res_replay.status_code == 404
        assert "not found" in res_replay.json()["detail"].lower()

    def test_encryption_failure_prevents_web_session_creation(self):
        """If storage fails, no web session is created, no cookies issued, and 500 returned."""
        factory = SpyClientFactory()
        provider = TelethonAuthProvider(client_factory=factory)
        key_provider = InMemoryKeyProvider()
        storage = AESGCMEncryptedSessionStorage(key_provider)

        # Mock storage to fail on store_session
        storage.store_session = MagicMock(side_effect=CryptoError("Simulated encryption failure."))

        session_store = InMemoryWebSessionStore()
        phone_limiter = AuthRateLimiter(max_requests=10, window_seconds=60)

        app = create_app()
        app.dependency_overrides[get_auth_provider] = lambda: provider
        app.dependency_overrides[get_key_provider] = lambda: key_provider
        app.dependency_overrides[get_encrypted_storage] = lambda: storage
        app.dependency_overrides[get_session_store] = lambda: session_store
        app.dependency_overrides[get_phone_rate_limiter] = lambda: phone_limiter

        with TestClient(app) as client:
            res_phone = client.post("/api/auth/phone", json={"phone_number": "+12025550199"})
            cid = res_phone.json()["challenge_id"]
            challenge_cookie = res_phone.cookies.get(CHALLENGE_COOKIE_NAME)

            client.cookies.set(CHALLENGE_COOKIE_NAME, challenge_cookie, domain="testserver.local")
            res_verify = client.post(
                "/api/auth/verify-code",
                json={"challenge_id": cid, "code": "77777"},
            )
            # Fails with 500 error and clear, safe error detail
            assert res_verify.status_code == 500
            assert "failed to securely store" in res_verify.json()["detail"].lower()

            # No session cookie issued
            assert client.cookies.get("seasearch_session") is None

            # No session created in session store
            assert len(session_store._sessions_by_hash) == 0

        provider.shutdown()

    def test_two_challenges_do_not_interfere_with_eviction(self, auth_env):
        client, provider, factory, storage, session_store = auth_env

        # Create challenge 1
        res1 = client.post("/api/auth/phone", json={"phone_number": "+12025550101"})
        cid1 = res1.json()["challenge_id"]
        cookie1 = res1.cookies.get(CHALLENGE_COOKIE_NAME)

        # Create challenge 2
        res2 = client.post("/api/auth/phone", json={"phone_number": "+12025550102"})
        cid2 = res2.json()["challenge_id"]
        cookie2 = res2.cookies.get(CHALLENGE_COOKIE_NAME)

        assert cid1 in provider._pending_contexts
        assert cid2 in provider._pending_contexts

        # Complete and evict challenge 1
        client.cookies.set(CHALLENGE_COOKIE_NAME, cookie1, domain="testserver.local")
        verify1 = client.post(
            "/api/auth/verify-code",
            json={"challenge_id": cid1, "code": "77777"},
        )
        assert verify1.status_code == 200

        # Challenge 1 is evicted
        assert cid1 not in provider._pending_contexts
        # Challenge 2 remains intact
        assert cid2 in provider._pending_contexts
        assert provider.get_challenge(cid2) is not None

        # Now complete challenge 2
        client.cookies.set(CHALLENGE_COOKIE_NAME, cookie2, domain="testserver.local")
        verify2 = client.post(
            "/api/auth/verify-code",
            json={"challenge_id": cid2, "code": "77777"},
        )
        assert verify2.status_code == 200

        # Both evicted
        assert cid2 not in provider._pending_contexts


# ============================================================================== #
# Part E: Strict Zero-Network Isolation Tests
# ============================================================================== #

class TestStrictZeroNetworkGuarantees:
    def test_no_socket_connections_during_import_or_lifecycle(self, monkeypatch):
        """Fail-fast network guard: any attempt to open an external network socket raises RuntimeError."""
        real_connect = socket.socket.connect

        def forbidden_connect(sock, address, *args, **kwargs):
            host = address[0] if isinstance(address, tuple) and len(address) > 0 else str(address)
            # Allow local loopback IPC for Windows asyncio socketpair and test server
            if host in ("127.0.0.1", "localhost", "::1"):
                return real_connect(sock, address, *args, **kwargs)
            raise RuntimeError(f"CRITICAL VIOLATION: External network connection attempted to {address} during offline test!")

        monkeypatch.setattr(socket.socket, "connect", forbidden_connect)

        # 1. Config validation must not make network calls
        settings = Settings()
        assert settings.telegram_auth_provider == "mock"

        # 2. Provider construction must not make network calls
        provider = build_auth_provider()
        assert isinstance(provider, MockTelegramAuthProvider)

        # 3. FastAPI app lifespan startup and shutdown must not make network calls
        app = create_app()
        with TestClient(app) as client:
            resp = client.get("/api/v1/health")
            assert resp.status_code == 200

        # 4. Mock auth requests must not make network calls
        with TestClient(app) as client:
            res_phone = client.post("/api/auth/phone", json={"phone_number": "+12025550100"})
            assert res_phone.status_code == 200
            cid = res_phone.json()["challenge_id"]
            cookie = res_phone.cookies.get(CHALLENGE_COOKIE_NAME)

            client.cookies.set(CHALLENGE_COOKIE_NAME, cookie, domain="testserver.local")
            res_verify = client.post(
                "/api/auth/verify-code",
                json={"challenge_id": cid, "code": "12345"},
            )
            assert res_verify.status_code == 200
            assert res_verify.json()["authenticated"] is True
