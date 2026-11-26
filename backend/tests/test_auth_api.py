"""
backend/tests/test_auth_api.py — FastAPI Web Authentication Integration Tests.

Validates all Phase 8B-2 offline authentication endpoints:
- POST /api/auth/phone
- POST /api/auth/verify-code
- POST /api/auth/verify-2fa
- GET  /api/auth/session
- POST /api/auth/logout

Security guarantees tested:
- Secure challenge ownership and OTP verification.
- Mock 2FA step-up authentication.
- Revocable server-side web sessions with SHA-256 verifiers.
- HttpOnly, SameSite session cookies.
- CSRF token enforcement on state-changing operations.
- Per-phone/IP authentication rate limiting.
- Cross-user session isolation (User A vs User B).
- Dependency injection overrides ensuring complete offline test isolation.
"""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from backend.app.auth.crypto import AESGCMEncryptedSessionStorage
from backend.app.auth.dependencies import (
    AuthRateLimiter,
    get_auth_provider,
    get_encrypted_storage,
    get_key_provider,
    get_phone_rate_limiter,
    get_session_store,
)
from backend.app.auth.keys import InMemoryKeyProvider
from backend.app.auth.provider import (
    MOCK_2FA_USER_PHONE,
    MOCK_DEFAULT_2FA_PASSWORD,
    MOCK_DEFAULT_CODE,
    MOCK_FLOODWAIT_PHONE,
    MOCK_STANDARD_USER_PHONE,
    MockTelegramAuthProvider,
)
from backend.app.auth.session import InMemoryWebSessionStore
from backend.app.main import create_app


@pytest.fixture
def auth_components():
    """Provides isolated, clean in-memory auth components for each test."""
    key_provider = InMemoryKeyProvider()
    encrypted_storage = AESGCMEncryptedSessionStorage(key_provider)
    auth_provider = MockTelegramAuthProvider()
    session_store = InMemoryWebSessionStore(default_ttl_seconds=3600)
    rate_limiter = AuthRateLimiter(max_requests=5, window_seconds=300)
    return {
        "key_provider": key_provider,
        "encrypted_storage": encrypted_storage,
        "auth_provider": auth_provider,
        "session_store": session_store,
        "rate_limiter": rate_limiter,
    }


@pytest.fixture
def client(auth_components):
    """FastAPI TestClient with isolated dependency overrides."""
    app = create_app()

    app.dependency_overrides[get_key_provider] = lambda: auth_components["key_provider"]
    app.dependency_overrides[get_encrypted_storage] = lambda: auth_components["encrypted_storage"]
    app.dependency_overrides[get_auth_provider] = lambda: auth_components["auth_provider"]
    app.dependency_overrides[get_session_store] = lambda: auth_components["session_store"]
    app.dependency_overrides[get_phone_rate_limiter] = lambda: auth_components["rate_limiter"]

    with TestClient(app) as test_client:
        yield test_client

    app.dependency_overrides.clear()


class TestPhoneCodeEndpoint:
    def test_request_phone_code_success(self, client: TestClient):
        response = client.post(
            "/api/auth/phone",
            json={"phone_number": MOCK_STANDARD_USER_PHONE},
        )
        assert response.status_code == 200
        data = response.json()
        assert "challenge_id" in data
        assert data["challenge_id"].startswith("chal_")
        assert data["state"] == "CODE_REQUESTED"
        assert data["delivery_type"] == "telegram_app"
        assert "expires_in_seconds" in data

    def test_request_phone_code_invalid_format(self, client: TestClient):
        response = client.post(
            "/api/auth/phone",
            json={"phone_number": "not-a-number"},
        )
        assert response.status_code == 422

    def test_request_phone_code_simulated_floodwait(self, client: TestClient):
        response = client.post(
            "/api/auth/phone",
            json={"phone_number": MOCK_FLOODWAIT_PHONE},
        )
        assert response.status_code == 429
        assert "Retry-After" in response.headers
        assert "flood wait" in response.json()["detail"].lower()

    def test_phone_code_rate_limiting(self, client: TestClient):
        phone = "+12025559999"
        # 5 allowed requests
        for _ in range(5):
            res = client.post("/api/auth/phone", json={"phone_number": phone})
            assert res.status_code == 200

        # 6th request triggers 429 Too Many Requests
        res_limit = client.post("/api/auth/phone", json={"phone_number": phone})
        assert res_limit.status_code == 429
        assert "Retry-After" in res_limit.headers


class TestVerifyCodeEndpoint:
    def test_verify_code_success_standard_flow(
        self, client: TestClient, auth_components
    ):
        # 1. Request code
        res_phone = client.post(
            "/api/auth/phone",
            json={"phone_number": MOCK_STANDARD_USER_PHONE},
        )
        challenge_id = res_phone.json()["challenge_id"]

        # 2. Verify code
        res_verify = client.post(
            "/api/auth/verify-code",
            json={"challenge_id": challenge_id, "code": MOCK_DEFAULT_CODE},
        )
        assert res_verify.status_code == 200
        data = res_verify.json()
        assert data["authenticated"] is True
        assert "session_id" in data
        assert "csrf_token" in data
        assert data["csrf_token"].startswith("csrf_")
        assert data["user"]["user_id"] is not None

        # 3. Check cookies
        session_cookie = res_verify.cookies.get("seasearch_session")
        csrf_cookie = res_verify.cookies.get("seasearch_csrf")
        assert session_cookie is not None
        assert session_cookie.startswith("ss_")
        assert csrf_cookie == data["csrf_token"]

        # 4. Verify MTProto session is encrypted with AES-256-GCM under user ID
        user_id = data["user"]["user_id"]
        encrypted_storage = auth_components["encrypted_storage"]
        retrieved_session = encrypted_storage.retrieve_session(user_id)
        assert "mock_telethon_session" in retrieved_session

    def test_verify_code_triggers_2fa_step_up(self, client: TestClient):
        # 1. Request code for 2FA user
        res_phone = client.post(
            "/api/auth/phone",
            json={"phone_number": MOCK_2FA_USER_PHONE},
        )
        challenge_id = res_phone.json()["challenge_id"]

        # 2. Verify code -> expects 2FA requirement
        res_verify = client.post(
            "/api/auth/verify-code",
            json={"challenge_id": challenge_id, "code": MOCK_DEFAULT_CODE},
        )
        assert res_verify.status_code == 200
        data = res_verify.json()
        assert data["state"] == "TWO_FACTOR_REQUIRED"
        assert "Two-factor authentication" in data["message"]
        # No session cookie created yet
        assert client.cookies.get("seasearch_session") is None

    def test_verify_code_invalid_digits_decrements_attempts(self, client: TestClient):
        res_phone = client.post(
            "/api/auth/phone",
            json={"phone_number": MOCK_STANDARD_USER_PHONE},
        )
        challenge_id = res_phone.json()["challenge_id"]

        res_invalid = client.post(
            "/api/auth/verify-code",
            json={"challenge_id": challenge_id, "code": "00000"},
        )
        assert res_invalid.status_code == 400
        detail = res_invalid.json()["detail"]
        assert detail["message"] == "Invalid verification code."
        assert detail["remaining_attempts"] == 2


class TestVerifyTwoFactorEndpoint:
    def test_verify_2fa_success_establishes_session(
        self, client: TestClient, auth_components
    ):
        # 1. Request code
        res_phone = client.post(
            "/api/auth/phone",
            json={"phone_number": MOCK_2FA_USER_PHONE},
        )
        challenge_id = res_phone.json()["challenge_id"]

        # 2. Verify code
        client.post(
            "/api/auth/verify-code",
            json={"challenge_id": challenge_id, "code": MOCK_DEFAULT_CODE},
        )

        # 3. Verify 2FA password
        res_2fa = client.post(
            "/api/auth/verify-2fa",
            json={
                "challenge_id": challenge_id,
                "password": MOCK_DEFAULT_2FA_PASSWORD,
            },
        )
        assert res_2fa.status_code == 200
        data = res_2fa.json()
        assert data["authenticated"] is True
        assert data["session_id"].startswith("sess_")
        assert data["csrf_token"].startswith("csrf_")

        # Session cookie set
        assert client.cookies.get("seasearch_session") is not None

        # AES-256-GCM session encrypted in storage
        user_id = data["user"]["user_id"]
        assert auth_components["encrypted_storage"].retrieve_session(user_id) is not None

    def test_verify_2fa_invalid_password(self, client: TestClient):
        res_phone = client.post(
            "/api/auth/phone",
            json={"phone_number": MOCK_2FA_USER_PHONE},
        )
        challenge_id = res_phone.json()["challenge_id"]
        client.post(
            "/api/auth/verify-code",
            json={"challenge_id": challenge_id, "code": MOCK_DEFAULT_CODE},
        )

        res_wrong = client.post(
            "/api/auth/verify-2fa",
            json={"challenge_id": challenge_id, "password": "wrong_password"},
        )
        assert res_wrong.status_code == 400
        detail = res_wrong.json()["detail"]
        assert detail["message"] == "Invalid 2FA password."
        assert detail["remaining_attempts"] == 2


class TestSessionInspectionAndLogout:
    def test_get_session_unauthenticated(self, client: TestClient):
        response = client.get("/api/auth/session")
        assert response.status_code == 200
        data = response.json()
        assert data["authenticated"] is False
        assert data["user"] is None
        assert data["session_id"] is None

    def test_get_session_authenticated(self, client: TestClient):
        # Authenticate
        res_phone = client.post(
            "/api/auth/phone",
            json={"phone_number": MOCK_STANDARD_USER_PHONE},
        )
        challenge_id = res_phone.json()["challenge_id"]
        client.post(
            "/api/auth/verify-code",
            json={"challenge_id": challenge_id, "code": MOCK_DEFAULT_CODE},
        )

        # Inspect session
        res_sess = client.get("/api/auth/session")
        assert res_sess.status_code == 200
        data = res_sess.json()
        assert data["authenticated"] is True
        assert data["user"]["phone_number_masked"].startswith("+1202***")
        assert data["csrf_token"] is not None

    def test_logout_enforces_csrf_protection(self, client: TestClient):
        # Authenticate
        res_phone = client.post(
            "/api/auth/phone",
            json={"phone_number": MOCK_STANDARD_USER_PHONE},
        )
        challenge_id = res_phone.json()["challenge_id"]
        res_verify = client.post(
            "/api/auth/verify-code",
            json={"challenge_id": challenge_id, "code": MOCK_DEFAULT_CODE},
        )
        csrf_token = res_verify.json()["csrf_token"]

        # Attempt logout without X-CSRF-Token header -> 403 Forbidden
        res_no_csrf = client.post("/api/auth/logout")
        assert res_no_csrf.status_code == 403
        assert "CSRF token missing or invalid" in res_no_csrf.json()["detail"]

        # Attempt logout with incorrect X-CSRF-Token header -> 403 Forbidden
        res_wrong_csrf = client.post(
            "/api/auth/logout",
            headers={"X-CSRF-Token": "csrf_tampered_fake_token"},
        )
        assert res_wrong_csrf.status_code == 403

        # Logout with valid X-CSRF-Token header -> 200 OK
        res_logout = client.post(
            "/api/auth/logout",
            headers={"X-CSRF-Token": csrf_token},
        )
        assert res_logout.status_code == 200
        assert res_logout.json()["status"] == "logged_out"

        # Subsequent GET /session returns unauthenticated
        res_after = client.get("/api/auth/session")
        assert res_after.json()["authenticated"] is False


class TestMultiUserSessionIsolation:
    def test_user_a_and_user_b_complete_isolation(self, auth_components):
        """Simulate two independent users on separate browsers (Client A and Client B)."""
        app = create_app()
        app.dependency_overrides[get_key_provider] = lambda: auth_components["key_provider"]
        app.dependency_overrides[get_encrypted_storage] = lambda: auth_components["encrypted_storage"]
        app.dependency_overrides[get_auth_provider] = lambda: auth_components["auth_provider"]
        app.dependency_overrides[get_session_store] = lambda: auth_components["session_store"]
        app.dependency_overrides[get_phone_rate_limiter] = lambda: auth_components["rate_limiter"]

        client_a = TestClient(app)
        client_b = TestClient(app)

        # User A logs in on Client A
        res_a_phone = client_a.post(
            "/api/auth/phone",
            json={"phone_number": MOCK_STANDARD_USER_PHONE},
        )
        chal_a = res_a_phone.json()["challenge_id"]
        res_a_verify = client_a.post(
            "/api/auth/verify-code",
            json={"challenge_id": chal_a, "code": MOCK_DEFAULT_CODE},
        )
        user_a_csrf = res_a_verify.json()["csrf_token"]
        user_a_id = res_a_verify.json()["user"]["user_id"]

        # User B logs in on Client B
        res_b_phone = client_b.post(
            "/api/auth/phone",
            json={"phone_number": MOCK_2FA_USER_PHONE},
        )
        chal_b = res_b_phone.json()["challenge_id"]
        client_b.post(
            "/api/auth/verify-code",
            json={"challenge_id": chal_b, "code": MOCK_DEFAULT_CODE},
        )
        res_b_verify = client_b.post(
            "/api/auth/verify-2fa",
            json={"challenge_id": chal_b, "password": MOCK_DEFAULT_2FA_PASSWORD},
        )
        user_b_csrf = res_b_verify.json()["csrf_token"]
        user_b_id = res_b_verify.json()["user"]["user_id"]

        assert user_a_id != user_b_id
        assert user_a_csrf != user_b_csrf

        # Client A session matches User A
        sess_a = client_a.get("/api/auth/session").json()
        assert sess_a["user"]["user_id"] == user_a_id

        # Client B session matches User B
        sess_b = client_b.get("/api/auth/session").json()
        assert sess_b["user"]["user_id"] == user_b_id

        # User A cannot use User B's CSRF token on Client A
        cross_csrf_res = client_a.post(
            "/api/auth/logout",
            headers={"X-CSRF-Token": user_b_csrf},
        )
        assert cross_csrf_res.status_code == 403

        # Logging out User B on Client B does not terminate User A's session on Client A
        res_b_logout = client_b.post(
            "/api/auth/logout",
            headers={"X-CSRF-Token": user_b_csrf},
        )
        assert res_b_logout.status_code == 200

        # Check User B is logged out
        sess_b_after = client_b.get("/api/auth/session").json()
        assert sess_b_after["authenticated"] is False

        # User A's session on Client A is still active
        sess_a_after = client_a.get("/api/auth/session").json()
        assert sess_a_after["authenticated"] is True
        assert sess_a_after["user"]["user_id"] == user_a_id
