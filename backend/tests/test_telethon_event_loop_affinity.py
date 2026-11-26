"""
backend/tests/test_telethon_event_loop_affinity.py — Offline Telethon Event-Loop Affinity & Session Memory Tests.

Validates the remediation of FINDING-10 (event-loop affinity mismatch across sequential FastAPI requests)
and FINDING-11 (unnecessary plaintext StringSession retention in pending authentication context).

Guarantees:
  - 100% offline testing without Telegram API calls or live network connections.
  - Proves that the old per-request asyncio.run() pattern violates loop affinity on stateful clients.
  - Proves that TelethonEventLoopWorker (Option B) executes all MTProto operations on a single dedicated loop.
  - Verifies loop affinity across multi-step FastAPI HTTP endpoints (/phone -> /verify-code -> /verify-2fa).
  - Verifies that ctx.session_string is purged on success, cancellation, expiration, and terminal failure.
  - Verifies TelethonEventLoopWorker startup, shutdown, timeout, and deadlock prevention.
"""

from __future__ import annotations

import asyncio
from datetime import UTC, datetime, timedelta
import threading
from typing import Any
from unittest.mock import MagicMock
import pytest
from fastapi.testclient import TestClient

from telethon.errors import (
    AuthKeyUnregisteredError,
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
    ITelegramClient,
    ITelegramClientFactory,
    PendingTelethonAuthContext,
    TelethonAuthProvider,
    TelethonEventLoopWorker,
)
from backend.app.main import create_app


class LoopAffinityEnforcingFakeClient:
    """
    Offline test double simulating Telethon TelegramClient while strictly enforcing
    event-loop affinity across all operations.

    If any async method is called on a different event loop than the one it was first
    invoked on, or if the original event loop is closed, it raises RuntimeError.
    This simulates real Telethon behavior where MTProto tasks and transport callbacks
    fail with 'RuntimeError: Event loop is closed' or loop mismatch when the loop changes.
    """

    def __init__(self, session: Any = None) -> None:
        self.session_arg = session
        self.owning_loop: asyncio.AbstractEventLoop | None = None
        self.connected = False
        self.disconnected = False
        self.sent_code_hash = "mock_affinity_hash_123"
        self.simulated_user_id = 9988776655443322
        self.simulated_username = "affinity_user"
        self.simulated_first_name = "Affinity User"
        self.simulated_code = "54321"
        self.simulated_2fa_password = "affinity_password_99"
        self.require_2fa = False
        self.saved_session_string = "1ApWapzMBu4_affinity_test_session_payload"
        self.all_loops: list[asyncio.AbstractEventLoop] = []
        self.all_threads: list[threading.Thread] = []

    def _check_loop_affinity(self, operation_name: str) -> None:
        current_loop = asyncio.get_running_loop()
        self.all_loops.append(current_loop)
        self.all_threads.append(threading.current_thread())

        if self.owning_loop is None:
            self.owning_loop = current_loop
            return

        if self.owning_loop.is_closed():
            raise RuntimeError(
                f"Loop affinity violation in '{operation_name}': client owning loop {id(self.owning_loop)} is closed!"
            )

        if current_loop is not self.owning_loop:
            raise RuntimeError(
                f"Loop affinity violation in '{operation_name}': client was bound to loop {id(self.owning_loop)}, "
                f"but called on loop {id(current_loop)}!"
            )

    async def connect(self) -> None:
        self._check_loop_affinity("connect")
        self.connected = True
        self.disconnected = False

    async def disconnect(self) -> None:
        self._check_loop_affinity("disconnect")
        self.disconnected = True
        self.connected = False

    async def is_user_authorized(self) -> bool:
        self._check_loop_affinity("is_user_authorized")
        return False

    async def send_code_request(self, phone: str, force_sms: bool = False) -> Any:
        self._check_loop_affinity("send_code_request")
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
        self._check_loop_affinity("sign_in")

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
        self._check_loop_affinity("get_me")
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


class LoopAffinityClientFactory(ITelegramClientFactory):
    """Factory creating LoopAffinityEnforcingFakeClient instances with reference tracking."""

    def __init__(self) -> None:
        self.clients: list[LoopAffinityEnforcingFakeClient] = []

    def create_client(self, session: Any = None) -> LoopAffinityEnforcingFakeClient:
        client = LoopAffinityEnforcingFakeClient(session)
        self.clients.append(client)
        return client


# ============================================================================== #
# Test Suite 1: Proving FINDING-10 Failure & Fix at Primitive Level
# ============================================================================== #

class TestLoopAffinityEnforcingFakeClientUnit:
    def test_old_pattern_asyncio_run_violates_loop_affinity(self):
        """
        Demonstrates why FINDING-10 occurs: running sequential coroutines on the same client
        via separate asyncio.run() calls creates and destroys loops, triggering affinity violation.
        """
        client = LoopAffinityEnforcingFakeClient()

        # Step 1: Request code on loop 1 (simulating first HTTP request POST /phone)
        async def request_code_step() -> None:
            await client.connect()
            await client.send_code_request("+12025550199")

        asyncio.run(request_code_step())

        # Step 2: Next HTTP request (POST /verify-code) arrives in worker thread, calling asyncio.run() again (loop 2).
        # The client's owning_loop was loop 1 (now closed), triggering immediate affinity violation.
        with pytest.raises(RuntimeError, match="Loop affinity violation"):
            asyncio.run(client.sign_in(code="54321"))

    def test_persistent_loop_preserves_affinity(self):
        """
        Demonstrates why Option B fixes FINDING-10: scheduling sequential coroutines onto the
        same long-lived event loop maintains loop identity and preserves client affinity.
        """
        worker = TelethonEventLoopWorker("TestLoopAffinity")
        worker.start()
        client = LoopAffinityEnforcingFakeClient()

        try:
            worker.run(client.connect())
            worker.run(client.send_code_request("+12025550199"))
            user = worker.run(client.sign_in(code="54321"))
            assert user.id == 9988776655443322
            # All calls executed on the exact same loop
            assert len(set(client.all_loops)) == 1
            assert client.owning_loop is worker.loop
        finally:
            worker.stop()


# ============================================================================== #
# Test Suite 2: TelethonEventLoopWorker Lifecycle & Concurrency
# ============================================================================== #

class TestTelethonEventLoopWorker:
    def test_worker_start_stop_lifecycle(self):
        worker = TelethonEventLoopWorker("LifecycleWorker")
        assert not worker.is_running()
        assert worker.loop is None

        worker.start()
        assert worker.is_running()
        assert worker.loop is not None
        assert worker.loop.is_running()

        worker.stop()
        assert not worker.is_running()
        assert worker.loop is None

    def test_worker_idempotent_start_and_stop(self):
        worker = TelethonEventLoopWorker("IdempotentWorker")
        worker.start()
        loop1 = worker.loop
        worker.start()  # Duplicate call should be no-op
        assert worker.loop is loop1

        worker.stop()
        worker.stop()  # Duplicate stop should be safe
        assert not worker.is_running()

    def test_worker_auto_start_on_run(self):
        worker = TelethonEventLoopWorker("AutoStartWorker")
        assert not worker.is_running()

        async def add(a: int, b: int) -> int:
            return a + b

        result = worker.run(add(10, 20))
        assert result == 30
        assert worker.is_running()
        worker.stop()

    def test_worker_run_propagates_exceptions(self):
        worker = TelethonEventLoopWorker("ExceptionWorker")
        worker.start()

        async def fail() -> None:
            raise ValueError("Intentional test error")

        with pytest.raises(ValueError, match="Intentional test error"):
            worker.run(fail())

        worker.stop()

    def test_worker_run_timeout(self):
        worker = TelethonEventLoopWorker("TimeoutWorker")
        worker.start()

        async def slow() -> None:
            await asyncio.sleep(2.0)

        with pytest.raises(TimeoutError, match="timed out after 0.1 seconds"):
            worker.run(slow(), timeout=0.1)

        worker.stop()

    def test_worker_deadlock_detection(self):
        """Worker must reject synchronous run() calls from within its own loop thread."""
        worker = TelethonEventLoopWorker("DeadlockWorker")
        worker.start()

        async def nested_reentrant_call() -> None:
            async def inner() -> str:
                return "never_reached"

            coro = inner()
            try:
                worker.run(coro)
            except RuntimeError:
                coro.close()
                raise

        with pytest.raises(RuntimeError, match="Deadlock detected"):
            worker.run(nested_reentrant_call())

        worker.stop()

    @pytest.mark.asyncio
    async def test_worker_run_async_from_external_coroutine(self):
        """Worker.run_async() allows async callers to await results without blocking."""
        worker = TelethonEventLoopWorker("AsyncCallerWorker")
        worker.start()

        async def compute(x: int) -> int:
            return x * x

        result = await worker.run_async(compute(7))
        assert result == 49
        worker.stop()


# ============================================================================== #
# Test Suite 3: TelethonAuthProvider with Loop-Affinity Client (Option B)
# ============================================================================== #

class TestTelethonAuthProviderLoopAffinity:
    def test_sequential_auth_flow_preserves_event_loop_affinity(self):
        factory = LoopAffinityClientFactory()
        provider = TelethonAuthProvider(factory)

        try:
            chal = provider.request_code("+12025550199")
            assert chal.challenge_id.startswith("chal_")

            res = provider.verify_code(chal.challenge_id, "54321")
            assert res.state == AuthState.AUTHENTICATED
            assert res.telegram_user_id == 9988776655443322
            assert res.session_payload == "1ApWapzMBu4_affinity_test_session_payload"

            client = factory.clients[0]
            # All async client calls ran on the exact same loop
            assert len(client.all_loops) >= 3  # connect, send_code_request, connect, sign_in, disconnect
            distinct_loops = set(client.all_loops)
            assert len(distinct_loops) == 1
            assert list(distinct_loops)[0] is provider.event_loop_worker.loop
        finally:
            provider.shutdown()

    def test_sequential_2fa_auth_flow_preserves_event_loop_affinity(self):
        factory = LoopAffinityClientFactory()
        provider = TelethonAuthProvider(factory)

        try:
            chal = provider.request_code("+12025550199")
            client = factory.clients[0]
            client.require_2fa = True

            # Step 1: verify_code triggers 2FA
            step1 = provider.verify_code(chal.challenge_id, "54321")
            assert step1.state == AuthState.TWO_FACTOR_REQUIRED
            assert step1.two_factor_required is True

            # Step 2: verify_two_factor finalizes auth
            step2 = provider.verify_two_factor(chal.challenge_id, "affinity_password_99")
            assert step2.state == AuthState.AUTHENTICATED
            assert step2.telegram_user_id == 9988776655443322

            # All 3 steps executed on the exact same worker loop
            distinct_loops = set(client.all_loops)
            assert len(distinct_loops) == 1
            assert list(distinct_loops)[0] is provider.event_loop_worker.loop
        finally:
            provider.shutdown()

    def test_cancel_authentication_preserves_loop_affinity(self):
        factory = LoopAffinityClientFactory()
        provider = TelethonAuthProvider(factory)

        try:
            chal = provider.request_code("+12025550199")
            client = factory.clients[0]

            cancelled = provider.cancel_authentication(chal.challenge_id)
            assert cancelled is True
            assert client.disconnected is True

            distinct_loops = set(client.all_loops)
            assert len(distinct_loops) == 1
            assert list(distinct_loops)[0] is provider.event_loop_worker.loop
        finally:
            provider.shutdown()

    def test_multiple_concurrent_challenges_share_worker_loop_safely(self):
        factory = LoopAffinityClientFactory()
        provider = TelethonAuthProvider(factory)

        try:
            chal1 = provider.request_code("+12025550101")
            chal2 = provider.request_code("+12025550102")

            assert len(factory.clients) == 2
            c1, c2 = factory.clients[0], factory.clients[1]

            res1 = provider.verify_code(chal1.challenge_id, "54321")
            res2 = provider.verify_code(chal2.challenge_id, "54321")

            assert res1.state == AuthState.AUTHENTICATED
            assert res2.state == AuthState.AUTHENTICATED

            # Both clients executed on provider's dedicated loop without mismatch
            assert set(c1.all_loops) == {provider.event_loop_worker.loop}
            assert set(c2.all_loops) == {provider.event_loop_worker.loop}
        finally:
            provider.shutdown()

    def test_shared_external_worker(self):
        """Multiple providers can share one dedicated worker if desired."""
        worker = TelethonEventLoopWorker("SharedWorker")
        worker.start()

        factory = LoopAffinityClientFactory()
        provider = TelethonAuthProvider(factory, event_loop_worker=worker)

        try:
            chal = provider.request_code("+12025550199")
            res = provider.verify_code(chal.challenge_id, "54321")
            assert res.state == AuthState.AUTHENTICATED
            assert set(factory.clients[0].all_loops) == {worker.loop}
        finally:
            provider.shutdown()
            worker.stop()

    @pytest.mark.asyncio
    async def test_async_interface_routes_to_worker_loop(self):
        """Calling async methods directly from another event loop routes through worker loop."""
        factory = LoopAffinityClientFactory()
        provider = TelethonAuthProvider(factory)

        try:
            chal = await provider.request_code_async("+12025550199")
            res = await provider.verify_code_async(chal.challenge_id, "54321")
            assert res.state == AuthState.AUTHENTICATED

            # Client operations ran on provider's worker loop, not the pytest async loop
            pytest_loop = asyncio.get_running_loop()
            assert provider.event_loop_worker.loop is not pytest_loop
            assert set(factory.clients[0].all_loops) == {provider.event_loop_worker.loop}
        finally:
            provider.shutdown()


# ============================================================================== #
# Test Suite 4: End-to-End FastAPI HTTP Layer Integration
# ============================================================================== #

class TestFastApiHttpEndpointLoopAffinity:
    @pytest.fixture
    def test_setup(self):
        factory = LoopAffinityClientFactory()
        provider = TelethonAuthProvider(factory)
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

    def test_http_standard_auth_flow_with_loop_affinity(self, test_setup):
        client, provider, factory, storage, session_store = test_setup

        # Request 1: POST /api/auth/phone
        resp1 = client.post("/api/auth/phone", json={"phone_number": "+12025550199"})
        assert resp1.status_code == 200
        cid = resp1.json()["challenge_id"]
        challenge_token = resp1.cookies.get(CHALLENGE_COOKIE_NAME)
        assert challenge_token is not None

        # Request 2: POST /api/auth/verify-code
        client.cookies.set(CHALLENGE_COOKIE_NAME, challenge_token, domain="testserver.local")
        resp2 = client.post(
            "/api/auth/verify-code",
            json={"challenge_id": cid, "code": "54321"},
        )
        assert resp2.status_code == 200
        data2 = resp2.json()
        assert data2["authenticated"] is True
        assert data2["user"]["telegram_user_id"] == 9988776655443322
        assert data2["user"]["user_id"] == "usr_9988776655443322"

        # Verify loop continuity: all calls on loop-enforcing client succeeded without error
        telethon_client = factory.clients[0]
        assert set(telethon_client.all_loops) == {provider.event_loop_worker.loop}

        # Verify encrypted storage contains the session
        stored = storage.retrieve_session(data2["user"]["user_id"])
        assert stored == "1ApWapzMBu4_affinity_test_session_payload"

    def test_http_2fa_auth_flow_with_loop_affinity(self, test_setup):
        client, provider, factory, storage, session_store = test_setup

        resp1 = client.post("/api/auth/phone", json={"phone_number": "+12025550199"})
        assert resp1.status_code == 200
        cid = resp1.json()["challenge_id"]
        challenge_token = resp1.cookies.get(CHALLENGE_COOKIE_NAME)

        # Configure client to demand 2FA
        factory.clients[0].require_2fa = True

        client.cookies.set(CHALLENGE_COOKIE_NAME, challenge_token, domain="testserver.local")
        resp2 = client.post(
            "/api/auth/verify-code",
            json={"challenge_id": cid, "code": "54321"},
        )
        assert resp2.status_code == 200
        assert resp2.json()["state"] == "TWO_FACTOR_REQUIRED"

        resp3 = client.post(
            "/api/auth/verify-2fa",
            json={"challenge_id": cid, "password": "affinity_password_99"},
        )
        assert resp3.status_code == 200
        data3 = resp3.json()
        assert data3["authenticated"] is True
        assert data3["user"]["telegram_user_id"] == 9988776655443322
        assert data3["user"]["user_id"] == "usr_9988776655443322"

        telethon_client = factory.clients[0]
        assert set(telethon_client.all_loops) == {provider.event_loop_worker.loop}

    def test_http_cancel_flow_with_loop_affinity(self, test_setup):
        client, provider, factory, storage, session_store = test_setup

        resp1 = client.post("/api/auth/phone", json={"phone_number": "+12025550199"})
        assert resp1.status_code == 200
        cid = resp1.json()["challenge_id"]

        # Directly cancel challenge via provider
        cancelled = provider.cancel_authentication(cid)
        assert cancelled is True

        telethon_client = factory.clients[0]
        assert telethon_client.disconnected is True
        assert set(telethon_client.all_loops) == {provider.event_loop_worker.loop}

        telethon_client = factory.clients[0]
        assert telethon_client.disconnected is True
        assert set(telethon_client.all_loops) == {provider.event_loop_worker.loop}


# ============================================================================== #
# Test Suite 5: FINDING-11 Session-Memory Hardening Verification
# ============================================================================== #

class TestSessionMemoryHardeningFinding11:
    def test_initial_context_has_empty_session_string(self):
        """Context creation must not store plaintext StringSession in session_string."""
        factory = LoopAffinityClientFactory()
        provider = TelethonAuthProvider(factory)

        try:
            chal = provider.request_code("+12025550199")
            ctx = provider._pending_contexts[chal.challenge_id]
            assert ctx.session_string == ""
        finally:
            provider.shutdown()

    def test_session_string_purged_on_successful_authentication(self):
        """Upon authorization finalization, ctx.session_string must be empty."""
        factory = LoopAffinityClientFactory()
        provider = TelethonAuthProvider(factory)

        try:
            chal = provider.request_code("+12025550199")
            ctx = provider._pending_contexts[chal.challenge_id]

            res = provider.verify_code(chal.challenge_id, "54321")
            assert res.state == AuthState.AUTHENTICATED
            # VerificationResult carries payload for immediate encryption
            assert res.session_payload == "1ApWapzMBu4_affinity_test_session_payload"

            # Context in provider must NOT retain plaintext session
            assert ctx.session_string == ""
            assert ctx.client is None
        finally:
            provider.shutdown()

    def test_session_string_purged_on_successful_2fa(self):
        factory = LoopAffinityClientFactory()
        provider = TelethonAuthProvider(factory)

        try:
            chal = provider.request_code("+12025550199")
            factory.clients[0].require_2fa = True
            provider.verify_code(chal.challenge_id, "54321")

            ctx = provider._pending_contexts[chal.challenge_id]
            assert ctx.session_string == ""

            res = provider.verify_two_factor(chal.challenge_id, "affinity_password_99")
            assert res.state == AuthState.AUTHENTICATED
            assert res.session_payload == "1ApWapzMBu4_affinity_test_session_payload"

            assert ctx.session_string == ""
            assert ctx.client is None
        finally:
            provider.shutdown()

    def test_session_string_cleared_on_cancellation(self):
        factory = LoopAffinityClientFactory()
        provider = TelethonAuthProvider(factory)

        try:
            chal = provider.request_code("+12025550199")
            ctx = provider._pending_contexts[chal.challenge_id]

            provider.cancel_authentication(chal.challenge_id)
            assert ctx.state == AuthState.CANCELLED
            assert ctx.session_string == ""
            assert ctx.client is None
        finally:
            provider.shutdown()

    def test_session_string_cleared_on_expiration(self):
        factory = LoopAffinityClientFactory()
        mock_now = datetime(2026, 11, 23, 12, 0, 0, tzinfo=UTC)
        provider = TelethonAuthProvider(factory, clock_fn=lambda: mock_now)

        try:
            chal = provider.request_code("+12025550199")
            ctx = provider._pending_contexts[chal.challenge_id]

            # Fast forward past TTL
            mock_now += timedelta(seconds=301)

            with pytest.raises(ChallengeExpiredError):
                provider.verify_code(chal.challenge_id, "54321")

            assert ctx.state == AuthState.EXPIRED
            assert ctx.session_string == ""
            assert ctx.client is None
        finally:
            provider.shutdown()

    def test_session_string_cleared_on_code_exhaustion(self):
        factory = LoopAffinityClientFactory()
        provider = TelethonAuthProvider(factory)

        try:
            chal = provider.request_code("+12025550199")
            ctx = provider._pending_contexts[chal.challenge_id]

            # Fail 3 times
            for _ in range(2):
                with pytest.raises(InvalidCodeError):
                    provider.verify_code(chal.challenge_id, "00000")

            with pytest.raises(RateLimitExceededError):
                provider.verify_code(chal.challenge_id, "00000")

            assert ctx.state == AuthState.FAILED
            assert ctx.session_string == ""
            assert ctx.client is None
        finally:
            provider.shutdown()

    def test_session_string_cleared_on_2fa_exhaustion(self):
        factory = LoopAffinityClientFactory()
        provider = TelethonAuthProvider(factory)

        try:
            chal = provider.request_code("+12025550199")
            factory.clients[0].require_2fa = True
            provider.verify_code(chal.challenge_id, "54321")

            ctx = provider._pending_contexts[chal.challenge_id]

            # Fail 3 times on password
            for _ in range(2):
                with pytest.raises(InvalidPasswordError):
                    provider.verify_two_factor(chal.challenge_id, "wrong_pw")

            with pytest.raises(RateLimitExceededError):
                provider.verify_two_factor(chal.challenge_id, "wrong_pw")

            assert ctx.state == AuthState.FAILED
            assert ctx.session_string == ""
            assert ctx.client is None
        finally:
            provider.shutdown()

    def test_clear_pending_context_evicts_challenge(self):
        factory = LoopAffinityClientFactory()
        provider = TelethonAuthProvider(factory)

        try:
            chal = provider.request_code("+12025550199")
            assert chal.challenge_id in provider._pending_contexts

            provider.clear_pending_context(chal.challenge_id)
            assert chal.challenge_id not in provider._pending_contexts
            assert provider.get_challenge(chal.challenge_id) is None
        finally:
            provider.shutdown()

    def test_provider_shutdown_cleans_all_pending_contexts(self):
        factory = LoopAffinityClientFactory()
        provider = TelethonAuthProvider(factory)

        chal1 = provider.request_code("+12025550101")
        chal2 = provider.request_code("+12025550102")
        assert len(provider._pending_contexts) == 2

        provider.shutdown()
        assert len(provider._pending_contexts) == 0
        assert not provider.event_loop_worker.is_running()
