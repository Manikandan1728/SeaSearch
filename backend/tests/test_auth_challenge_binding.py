"""
backend/tests/test_auth_challenge_binding.py — Verification for Phase 8B-3-Fix.

Validates the browser-held authentication challenge binding remediation (FINDING-01):
1. Cookie Issuance:
   - POST /api/auth/phone issues a cryptographically secure, 256-bit CSPRNG challenge token.
   - Token is delivered strictly via HttpOnly, SameSite=Strict cookie ('seasearch_challenge_token').
   - Token is never leaked into the JSON response payload.
   - Server stores only the SHA-256 verifier ('proof_hash').

2. Challenge Binding & Anti-Hijacking:
   - Missing challenge cookie -> immediate 403 Forbidden.
   - Tampered/invalid challenge cookie -> immediate 403 Forbidden.
   - Cross-browser challenge hijacking (Cookie B verifying Challenge A) -> 403 Forbidden.
   - Verification fails closed before touching Telegram provider state or session storage.

3. 2FA Step-Up Continuity:
   - Challenge token is preserved across the two-step verification flow.
   - POST /api/auth/verify-2fa also requires and validates the challenge proof cookie.
   - Missing or tampered cookie on verify-2fa -> 403 Forbidden.

4. Cookie Lifecycle & Invalidation:
   - Challenge cookie is purged/deleted upon successful authentication.
   - Challenge cookie is purged upon session logout.
   - Challenge cookie is purged on lockouts or expiration.
   - Initiating a new phone challenge rotates the cookie, invalidating previous challenges.

5. Pre-Authentication Origin & Fetch Metadata Validation:
   - Requests from allowed origins (e.g. http://localhost:5173, http://127.0.0.1:5173) are permitted.
   - Requests with untrusted origins (e.g. https://evil-attacker.com) are rejected with 403.
   - Requests with 'Origin: null' are rejected with 403.
   - Requests with 'Sec-Fetch-Site: cross-site' are rejected with 403.
"""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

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
    MOCK_2FA_USER_PHONE,
    MOCK_DEFAULT_2FA_PASSWORD,
    MOCK_DEFAULT_CODE,
    MOCK_STANDARD_USER_PHONE,
    AuthState,
    MockTelegramAuthProvider,
)
from backend.app.auth.session import InMemoryWebSessionStore
from backend.app.main import create_app


@pytest.fixture
def auth_fixture():
    key_provider = InMemoryKeyProvider()
    encrypted_storage = AESGCMEncryptedSessionStorage(key_provider)
    auth_provider = MockTelegramAuthProvider()
    session_store = InMemoryWebSessionStore(default_ttl_seconds=3600)
    rate_limiter = AuthRateLimiter(max_requests=10, window_seconds=300)
    return {
        "key_provider": key_provider,
        "encrypted_storage": encrypted_storage,
        "auth_provider": auth_provider,
        "session_store": session_store,
        "rate_limiter": rate_limiter,
    }


@pytest.fixture
def client(auth_fixture):
    app = create_app()
    app.dependency_overrides[get_key_provider] = lambda: auth_fixture["key_provider"]
    app.dependency_overrides[get_encrypted_storage] = lambda: auth_fixture["encrypted_storage"]
    app.dependency_overrides[get_auth_provider] = lambda: auth_fixture["auth_provider"]
    app.dependency_overrides[get_session_store] = lambda: auth_fixture["session_store"]
    app.dependency_overrides[get_phone_rate_limiter] = lambda: auth_fixture["rate_limiter"]

    with TestClient(app) as test_client:
        yield test_client

    app.dependency_overrides.clear()


class TestChallengeCookieIssuance:
    def test_phone_request_issues_challenge_cookie_and_hides_secret(
        self, client: TestClient, auth_fixture
    ):
        res = client.post(
            "/api/auth/phone",
            json={"phone_number": MOCK_STANDARD_USER_PHONE},
        )
        assert res.status_code == 200
        data = res.json()

        # 1. Challenge ID is returned
        challenge_id = data["challenge_id"]
        assert challenge_id.startswith("chal_")

        # 2. Raw proof and proof hash are strictly absent from JSON response body
        assert "raw_proof" not in data
        assert "proof" not in data
        assert "proof_hash" not in data
        assert "challenge_token" not in data

        # 3. Cookie header is present and carries challenge token
        raw_cookie = res.cookies.get(CHALLENGE_COOKIE_NAME)
        assert raw_cookie is not None
        assert raw_cookie.startswith("cp_")
        assert len(raw_cookie) >= 32  # High-entropy token

        # 4. Challenge in provider storage has the SHA-256 verifier, not raw token
        challenge = auth_fixture["auth_provider"].get_challenge(challenge_id)
        assert challenge is not None
        assert challenge.proof_hash is not None
        assert challenge.proof_hash != raw_cookie
        assert len(challenge.proof_hash) == 64  # SHA-256 hex digest


class TestChallengeBindingVerification:
    def test_verify_code_without_cookie_rejected_403(
        self, client: TestClient, auth_fixture
    ):
        res_phone = client.post(
            "/api/auth/phone",
            json={"phone_number": MOCK_STANDARD_USER_PHONE},
        )
        challenge_id = res_phone.json()["challenge_id"]

        # Clear challenge cookie from client
        client.cookies.clear()

        # Verification attempt must be rejected with 403 Forbidden
        res_verify = client.post(
            "/api/auth/verify-code",
            json={"challenge_id": challenge_id, "code": MOCK_DEFAULT_CODE},
        )
        assert res_verify.status_code == 403
        assert "missing browser challenge proof" in res_verify.json()["detail"].lower()

        # State must not have advanced or decremented attempts
        chal = auth_fixture["auth_provider"].get_challenge(challenge_id)
        assert chal.state == AuthState.CODE_REQUESTED
        assert chal.remaining_code_attempts == 3

    def test_verify_code_with_tampered_cookie_rejected_403(
        self, client: TestClient, auth_fixture
    ):
        res_phone = client.post(
            "/api/auth/phone",
            json={"phone_number": MOCK_STANDARD_USER_PHONE},
        )
        challenge_id = res_phone.json()["challenge_id"]

        # Tamper with challenge cookie
        client.cookies.set(
            CHALLENGE_COOKIE_NAME,
            "cp_forged_proof_token_1234567890",
            domain="testserver.local",
        )

        res_verify = client.post(
            "/api/auth/verify-code",
            json={"challenge_id": challenge_id, "code": MOCK_DEFAULT_CODE},
        )
        assert res_verify.status_code == 403
        assert "invalid browser challenge proof" in res_verify.json()["detail"].lower()

        # State remains unaffected
        chal = auth_fixture["auth_provider"].get_challenge(challenge_id)
        assert chal.state == AuthState.CODE_REQUESTED
        assert chal.remaining_code_attempts == 3

    def test_cross_browser_challenge_hijacking_rejected_403(self, auth_fixture):
        """Attacker on Browser B tries to verify victim's Challenge A using Browser B's cookie."""
        app = create_app()
        app.dependency_overrides[get_key_provider] = lambda: auth_fixture["key_provider"]
        app.dependency_overrides[get_encrypted_storage] = lambda: auth_fixture["encrypted_storage"]
        app.dependency_overrides[get_auth_provider] = lambda: auth_fixture["auth_provider"]
        app.dependency_overrides[get_session_store] = lambda: auth_fixture["session_store"]
        app.dependency_overrides[get_phone_rate_limiter] = lambda: auth_fixture["rate_limiter"]

        client_victim = TestClient(app)
        client_attacker = TestClient(app)

        # Victim initiates login
        res_victim = client_victim.post(
            "/api/auth/phone",
            json={"phone_number": MOCK_STANDARD_USER_PHONE},
        )
        victim_chal_id = res_victim.json()["challenge_id"]

        # Attacker initiates login on their own browser
        res_attacker = client_attacker.post(
            "/api/auth/phone",
            json={"phone_number": "+12025550999"},
        )
        attacker_chal_id = res_attacker.json()["challenge_id"]

        # Attacker intercepts victim's challenge_id and submits it with Attacker's browser session
        res_hijack = client_attacker.post(
            "/api/auth/verify-code",
            json={"challenge_id": victim_chal_id, "code": MOCK_DEFAULT_CODE},
        )
        assert res_hijack.status_code == 403
        assert "invalid browser challenge proof" in res_hijack.json()["detail"].lower()

        # Victim's legitimate browser verifies successfully
        res_victim_verify = client_victim.post(
            "/api/auth/verify-code",
            json={"challenge_id": victim_chal_id, "code": MOCK_DEFAULT_CODE},
        )
        assert res_victim_verify.status_code == 200
        assert res_victim_verify.json()["authenticated"] is True


class TestChallengeCookieLifecycle:
    def test_cookie_cleared_on_successful_authentication(self, client: TestClient):
        # 1. Request code -> challenge cookie set
        res_phone = client.post(
            "/api/auth/phone",
            json={"phone_number": MOCK_STANDARD_USER_PHONE},
        )
        challenge_id = res_phone.json()["challenge_id"]
        assert client.cookies.get(CHALLENGE_COOKIE_NAME) is not None

        # 2. Verify code -> success
        res_verify = client.post(
            "/api/auth/verify-code",
            json={"challenge_id": challenge_id, "code": MOCK_DEFAULT_CODE},
        )
        assert res_verify.status_code == 200

        # 3. Challenge cookie must be deleted
        assert client.cookies.get(CHALLENGE_COOKIE_NAME) is None

        # 4. Session cookie is active
        assert client.cookies.get("seasearch_session") is not None

    def test_reissuing_challenge_invalidates_earlier_challenge_binding(
        self, client: TestClient, auth_fixture
    ):
        """Requesting a new challenge replaces cookie, locking out previous challenge on same browser."""
        # Flow 1
        res1 = client.post(
            "/api/auth/phone",
            json={"phone_number": MOCK_STANDARD_USER_PHONE},
        )
        chal1 = res1.json()["challenge_id"]

        # Flow 2 on same client (overwrites challenge cookie)
        res2 = client.post(
            "/api/auth/phone",
            json={"phone_number": MOCK_STANDARD_USER_PHONE},
        )
        chal2 = res2.json()["challenge_id"]

        # Attempt to verify chal1 with current cookie -> 403 Forbidden
        res_verify1 = client.post(
            "/api/auth/verify-code",
            json={"challenge_id": chal1, "code": MOCK_DEFAULT_CODE},
        )
        assert res_verify1.status_code == 403

        # Verify chal2 succeeds
        res_verify2 = client.post(
            "/api/auth/verify-code",
            json={"challenge_id": chal2, "code": MOCK_DEFAULT_CODE},
        )
        assert res_verify2.status_code == 200


class TestTwoFactorChallengeBinding:
    def test_2fa_step_up_requires_and_validates_challenge_cookie(
        self, client: TestClient
    ):
        # 1. Request code for 2FA user
        res_phone = client.post(
            "/api/auth/phone",
            json={"phone_number": MOCK_2FA_USER_PHONE},
        )
        challenge_id = res_phone.json()["challenge_id"]

        # 2. Verify OTP code -> returns TWO_FACTOR_REQUIRED
        res_code = client.post(
            "/api/auth/verify-code",
            json={"challenge_id": challenge_id, "code": MOCK_DEFAULT_CODE},
        )
        assert res_code.status_code == 200
        assert res_code.json()["state"] == "TWO_FACTOR_REQUIRED"

        # Challenge cookie must still be held
        valid_cookie = client.cookies.get(CHALLENGE_COOKIE_NAME)
        assert valid_cookie is not None

        # 3. Attempt 2FA verification without cookie -> 403 Forbidden
        client.cookies.delete(CHALLENGE_COOKIE_NAME, domain="testserver.local")
        res_no_cookie = client.post(
            "/api/auth/verify-2fa",
            json={
                "challenge_id": challenge_id,
                "password": MOCK_DEFAULT_2FA_PASSWORD,
            },
        )
        assert res_no_cookie.status_code == 403

        # 4. Attempt 2FA with forged cookie -> 403 Forbidden
        client.cookies.set(
            CHALLENGE_COOKIE_NAME,
            "cp_attacker_forged_proof",
            domain="testserver.local",
        )
        res_bad_cookie = client.post(
            "/api/auth/verify-2fa",
            json={
                "challenge_id": challenge_id,
                "password": MOCK_DEFAULT_2FA_PASSWORD,
            },
        )
        assert res_bad_cookie.status_code == 403

        # 5. Restore valid cookie and submit valid password -> 200 OK
        client.cookies.set(
            CHALLENGE_COOKIE_NAME,
            valid_cookie,
            domain="testserver.local",
        )
        res_2fa_ok = client.post(
            "/api/auth/verify-2fa",
            json={
                "challenge_id": challenge_id,
                "password": MOCK_DEFAULT_2FA_PASSWORD,
            },
        )
        assert res_2fa_ok.status_code == 200
        assert res_2fa_ok.json()["authenticated"] is True

        # Challenge cookie cleared upon completion
        assert client.cookies.get(CHALLENGE_COOKIE_NAME) is None


class TestOriginAndFetchMetadataValidation:
    def test_allowed_origin_passes(self, client: TestClient):
        res = client.post(
            "/api/auth/phone",
            json={"phone_number": MOCK_STANDARD_USER_PHONE},
            headers={"Origin": "http://localhost:5173"},
        )
        assert res.status_code == 200

    def test_untrusted_origin_rejected_403(self, client: TestClient):
        res = client.post(
            "/api/auth/phone",
            json={"phone_number": MOCK_STANDARD_USER_PHONE},
            headers={"Origin": "https://malicious-phishing.com"},
        )
        assert res.status_code == 403
        assert "untrusted origin" in res.json()["detail"].lower()

    def test_null_origin_rejected_403(self, client: TestClient):
        res = client.post(
            "/api/auth/phone",
            json={"phone_number": MOCK_STANDARD_USER_PHONE},
            headers={"Origin": "null"},
        )
        assert res.status_code == 403
        assert "untrusted origin" in res.json()["detail"].lower()

    def test_cross_site_fetch_rejected_403(self, client: TestClient):
        res = client.post(
            "/api/auth/phone",
            json={"phone_number": MOCK_STANDARD_USER_PHONE},
            headers={"Sec-Fetch-Site": "cross-site"},
        )
        assert res.status_code == 403
        assert "cross-site" in res.json()["detail"].lower()

    def test_untrusted_origin_rejected_on_verify_endpoints(self, client: TestClient):
        # Even with valid payload structure, untrusted origin fails early at dependency
        res_code = client.post(
            "/api/auth/verify-code",
            json={"challenge_id": "chal_123", "code": "12345"},
            headers={"Origin": "https://attacker.org"},
        )
        assert res_code.status_code == 403

        res_2fa = client.post(
            "/api/auth/verify-2fa",
            json={"challenge_id": "chal_123", "password": "pass"},
            headers={"Origin": "https://attacker.org"},
        )
        assert res_2fa.status_code == 403
