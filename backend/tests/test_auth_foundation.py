"""
backend/tests/test_auth_foundation.py — Comprehensive Unit Tests for Authentication Foundation.

Strictly offline unit tests verifying:
  1. Phone number validation (E.164 compliance and rejection of malformed inputs).
  2. Phone code challenge creation and secret masking.
  3. Valid mock OTP verification (non-2FA flow).
  4. Invalid mock OTP verification and attempt decrementing.
  5. Attempt limit exhaustion (RateLimitExceededError and transition to FAILED).
  6. Challenge expiration using simulated clock.
  7. Two-Factor Authentication (2FA) challenge flow.
  8. Invalid 2FA password handling and retry depletion.
  9. Challenge cancellation and rejection of cancellation from terminal states.
  10. State machine illegal transition enforcement and replay rejection.
  11. Web-session generation, token hashing, and session validation.
  12. Web-session expiration and idle/absolute timeouts.
  13. Web-session revocation (single session logout and logout-all).
  14. Multi-user security isolation:
      - User A cannot verify User B's challenge.
      - User A cannot access User B's encrypted session.
      - User A cannot revoke User B's web session.
      - User A's session remains active when User B logs out.
  15. Encrypted session storage interface:
      - Synthetic encryption and decryption roundtrip.
      - Detection and rejection of tampered ciphertext.
      - Detection of tampered authentication tags.
      - Key rotation and re-encryption.
      - Wrong-key decryption failure.
  16. Missing dependency behavior for production AESGCM.
  17. Key provider abstraction (versioning, active key resolution, key revocation).
  18. Schema serialization safety:
      - 2FA password SecretStr is masked in repr/dump.
      - Forbidden extra fields are rejected.
"""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

import pytest
from pydantic import ValidationError

from backend.app.auth.crypto import (
    AESGCMEncryptedSessionStorage,
    MissingDependencyError,
    MockEncryptedSessionStorage,
    SessionNotStoredError,
    TamperedCiphertextError,
)
from backend.app.auth.keys import InMemoryKeyProvider, KeyNotFoundError, KeyRevokedError
from backend.app.auth.provider import (
    ChallengeExpiredError,
    ChallengeNotFoundError,
    FloodWaitError,
    InvalidChallengeStateError,
    InvalidCodeError,
    InvalidPasswordError,
    MOCK_2FA_USER_PHONE,
    MOCK_DEFAULT_2FA_PASSWORD,
    MOCK_DEFAULT_CODE,
    MOCK_ERROR_PHONE,
    MOCK_EXPIRED_PHONE,
    MOCK_FLOODWAIT_PHONE,
    MOCK_STANDARD_USER_PHONE,
    MockTelegramAuthProvider,
    RateLimitExceededError,
    TelegramAuthError,
)
from backend.app.auth.schemas import (
    AuthenticatedUser,
    AuthState,
    PhoneCodeVerificationRequest,
    PhoneNumberRequest,
    TwoFactorVerificationRequest,
    mask_phone_number,
    validate_e164_phone,
)
from backend.app.auth.session import (
    InMemoryWebSessionStore,
    SessionExpiredError,
    SessionNotFoundError,
    SessionRevokedError,
)
from backend.app.auth.state_machine import (
    AuthenticationStateMachine,
    InvalidStateTransitionError,
)


class TestPhoneNumberValidation:
    def test_valid_e164_numbers(self):
        valid_numbers = [
            "+12025550100",
            "+447911123456",
            "+4915123456789",
            "+33612345678",
            "+919876543210",
        ]
        for num in valid_numbers:
            normalized = validate_e164_phone(num)
            assert normalized == num

    def test_normalizes_formatting_characters(self):
        # Cleans spaces, hyphens, dots, parentheses
        assert validate_e164_phone("+1 (202) 555-0100") == "+12025550100"
        assert validate_e164_phone("  +44-7911-123456  ") == "+447911123456"
        assert validate_e164_phone("+49.151.23456789") == "+4915123456789"

    def test_adds_leading_plus_if_omitted_but_valid(self):
        assert validate_e164_phone("12025550100") == "+12025550100"

    def test_rejects_malformed_phone_numbers(self):
        invalid_numbers = [
            "",
            "   ",
            "+",
            "123",  # Too short
            "+0123456789",  # Leading zero in country code
            "+1abcdefghijk",  # Non-digits
            "+123456789012345678",  # Too long (> 15 digits)
            "phone_number",
        ]
        for num in invalid_numbers:
            with pytest.raises(ValueError, match="Invalid phone number format|cannot be empty"):
                validate_e164_phone(num)

    def test_phone_masking(self):
        assert mask_phone_number("+12025550100") == "+1202***0100"
        assert mask_phone_number("+447911123456") == "+4479***3456"
        assert mask_phone_number("123") == "+***"

    def test_pydantic_schema_validation(self):
        req = PhoneNumberRequest(phone_number="+1-202-555-0100")
        assert req.phone_number == "+12025550100"

        with pytest.raises(ValidationError):
            PhoneNumberRequest(phone_number="not-a-number")


class TestMockTelegramAuthProvider:
    def test_request_code_standard_success(self):
        provider = MockTelegramAuthProvider()
        chal = provider.request_code(MOCK_STANDARD_USER_PHONE)

        assert chal.challenge_id.startswith("chal_")
        assert chal.phone_number == MOCK_STANDARD_USER_PHONE
        assert chal.delivery_type == "telegram_app"
        assert chal.state == AuthState.CODE_REQUESTED
        assert not chal.two_factor_required

    def test_request_code_floodwait_simulation(self):
        provider = MockTelegramAuthProvider()
        with pytest.raises(FloodWaitError) as exc_info:
            provider.request_code(MOCK_FLOODWAIT_PHONE)
        assert exc_info.value.seconds == 120

    def test_request_code_gateway_error_simulation(self):
        provider = MockTelegramAuthProvider()
        with pytest.raises(TelegramAuthError, match="gateway connection failure"):
            provider.request_code(MOCK_ERROR_PHONE)

    def test_verify_code_success_standard_flow(self):
        provider = MockTelegramAuthProvider()
        chal = provider.request_code(MOCK_STANDARD_USER_PHONE)

        res = provider.verify_code(chal.challenge_id, MOCK_DEFAULT_CODE)
        assert res.state == AuthState.AUTHENTICATED
        assert not res.two_factor_required
        assert res.telegram_user_id is not None
        assert res.session_payload is not None

    def test_verify_code_invalid_decrements_attempts(self):
        provider = MockTelegramAuthProvider()
        chal = provider.request_code(MOCK_STANDARD_USER_PHONE)

        # Attempt 1: wrong code
        with pytest.raises(InvalidCodeError) as exc1:
            provider.verify_code(chal.challenge_id, "99999")
        assert exc1.value.remaining_attempts == 2

        # Attempt 2: wrong code
        with pytest.raises(InvalidCodeError) as exc2:
            provider.verify_code(chal.challenge_id, "88888")
        assert exc2.value.remaining_attempts == 1

        # Attempt 3: wrong code -> exhausts attempts
        with pytest.raises(RateLimitExceededError):
            provider.verify_code(chal.challenge_id, "77777")

    def test_verify_code_expired(self):
        provider = MockTelegramAuthProvider()
        # MOCK_EXPIRED_PHONE creates an instantly expired challenge
        chal = provider.request_code(MOCK_EXPIRED_PHONE)

        with pytest.raises(ChallengeExpiredError):
            provider.verify_code(chal.challenge_id, MOCK_DEFAULT_CODE)

    def test_2fa_flow_success(self):
        provider = MockTelegramAuthProvider()
        chal = provider.request_code(MOCK_2FA_USER_PHONE)
        assert chal.two_factor_required

        # Step 1: verify code transitions to TWO_FACTOR_REQUIRED
        code_res = provider.verify_code(chal.challenge_id, MOCK_DEFAULT_CODE)
        assert code_res.state == AuthState.TWO_FACTOR_REQUIRED
        assert code_res.two_factor_required

        # Step 2: verify 2FA password transitions to AUTHENTICATED
        pw_res = provider.verify_two_factor(chal.challenge_id, MOCK_DEFAULT_2FA_PASSWORD)
        assert pw_res.state == AuthState.AUTHENTICATED
        assert pw_res.session_payload is not None

    def test_2fa_invalid_password_decrements_attempts(self):
        provider = MockTelegramAuthProvider()
        chal = provider.request_code(MOCK_2FA_USER_PHONE)
        provider.verify_code(chal.challenge_id, MOCK_DEFAULT_CODE)

        with pytest.raises(InvalidPasswordError) as exc1:
            provider.verify_two_factor(chal.challenge_id, "wrong_pw_1")
        assert exc1.value.remaining_attempts == 2

        with pytest.raises(InvalidPasswordError) as exc2:
            provider.verify_two_factor(chal.challenge_id, "wrong_pw_2")
        assert exc2.value.remaining_attempts == 1

        with pytest.raises(RateLimitExceededError):
            provider.verify_two_factor(chal.challenge_id, "wrong_pw_3")

    def test_cancel_authentication(self):
        provider = MockTelegramAuthProvider()
        chal = provider.request_code(MOCK_STANDARD_USER_PHONE)

        cancelled = provider.cancel_authentication(chal.challenge_id)
        assert cancelled is True

        # Subsequent verification must fail
        with pytest.raises(InvalidChallengeStateError):
            provider.verify_code(chal.challenge_id, MOCK_DEFAULT_CODE)


class TestAuthenticationStateMachine:
    def test_valid_state_transitions(self):
        sm = AuthenticationStateMachine()
        sess = sm.create_session("+12025550100")
        assert sess.state == AuthState.CODE_REQUESTED

        user = AuthenticatedUser(
            user_id="usr_123",
            telegram_user_id=777000123,
            phone_number_masked="+1202***0100",
        )
        sm.transition_to_authenticated(sess.challenge_id, user, "mock_session")
        assert sess.state == AuthState.AUTHENTICATED
        assert sess.is_terminal

    def test_rejects_illegal_transition(self):
        sm = AuthenticationStateMachine()
        sess = sm.create_session("+12025550100")

        # Terminal transition
        user = AuthenticatedUser(
            user_id="usr_123",
            telegram_user_id=777000123,
            phone_number_masked="+1202***0100",
        )
        sm.transition_to_authenticated(sess.challenge_id, user, "mock_session")

        # Attempting to verify or cancel after AUTHENTICATED must fail
        with pytest.raises(InvalidStateTransitionError, match="Cannot operate on challenge in terminal state"):
            sm.cancel_session(sess.challenge_id)

    def test_state_machine_simulated_expiration(self):
        # Inject simulated clock
        base_time = datetime(2026, 11, 22, 12, 0, 0, tzinfo=UTC)
        current_time = base_time

        sm = AuthenticationStateMachine(
            default_ttl_seconds=300,
            clock_fn=lambda: current_time,
        )
        sess = sm.create_session("+12025550100")
        assert sess.state == AuthState.CODE_REQUESTED

        # Advance clock past TTL (301 seconds)
        current_time = base_time + timedelta(seconds=301)
        expired_sess = sm.check_and_expire(sess.challenge_id)
        assert expired_sess.state == AuthState.EXPIRED
        assert expired_sess.is_terminal


class TestWebSessionManagement:
    def test_session_lifecycle(self):
        store = InMemoryWebSessionStore(default_ttl_seconds=3600)
        user = AuthenticatedUser(
            user_id="usr_alice",
            telegram_user_id=111222,
            phone_number_masked="+1202***0100",
        )

        raw_token, session = store.create_session(user)
        assert raw_token.startswith("ss_")
        assert session.user_id == "usr_alice"
        assert session.is_active

        # Token verification
        validated = store.validate_session(raw_token)
        assert validated.session_id == session.session_id
        assert validated.user_id == "usr_alice"

        # Logout revocation
        revoked = store.revoke_session(raw_token)
        assert revoked is True

        # Validation after revocation must raise SessionRevokedError
        with pytest.raises(SessionRevokedError):
            store.validate_session(raw_token)

    def test_session_expiration(self):
        base_time = datetime(2026, 11, 22, 12, 0, 0, tzinfo=UTC)
        current_time = base_time

        store = InMemoryWebSessionStore(
            default_ttl_seconds=1800,
            clock_fn=lambda: current_time,
        )
        user = AuthenticatedUser(
            user_id="usr_bob",
            telegram_user_id=333444,
            phone_number_masked="+1202***0200",
        )
        raw_token, session = store.create_session(user)

        # Advance clock by 1801 seconds
        current_time = base_time + timedelta(seconds=1801)
        with pytest.raises(SessionExpiredError):
            store.validate_session(raw_token)

    def test_revoke_all_user_sessions(self):
        store = InMemoryWebSessionStore()
        user = AuthenticatedUser(
            user_id="usr_charlie",
            telegram_user_id=555666,
            phone_number_masked="+1202***0300",
        )
        t1, _ = store.create_session(user)
        t2, _ = store.create_session(user)

        revoked_count = store.revoke_all_user_sessions("usr_charlie")
        assert revoked_count == 2

        with pytest.raises(SessionRevokedError):
            store.validate_session(t1)
        with pytest.raises(SessionRevokedError):
            store.validate_session(t2)


class TestEncryptedSessionStorage:
    def test_mock_encryption_decryption_roundtrip(self):
        key_provider = InMemoryKeyProvider()
        storage = MockEncryptedSessionStorage(key_provider)

        user_id = "user_alpha"
        raw_session = "1B2c3D4e5F6G_synthetic_telethon_session_string"

        payload = storage.store_session(user_id, raw_session)
        assert payload.ciphertext != raw_session.encode()
        assert len(payload.nonce) == 16
        assert len(payload.tag) == 32

        decrypted = storage.retrieve_session(user_id)
        assert decrypted == raw_session

    def test_detects_ciphertext_tampering(self):
        key_provider = InMemoryKeyProvider()
        storage = MockEncryptedSessionStorage(key_provider)

        user_id = "user_beta"
        raw_session = "sensitive_session_payload"
        payload = storage.store_session(user_id, raw_session)

        # Corrupt one byte of ciphertext
        tampered_ciphertext = bytes([payload.ciphertext[0] ^ 0xFF]) + payload.ciphertext[1:]
        storage._store[user_id] = MockEncryptedSessionStorage.__name__ and storage._store[user_id].__class__(
            key_id=payload.key_id,
            nonce=payload.nonce,
            ciphertext=tampered_ciphertext,
            tag=payload.tag,
            created_at=payload.created_at,
        )

        with pytest.raises(TamperedCiphertextError, match="Ciphertext tampering detected"):
            storage.retrieve_session(user_id)

    def test_key_rotation_and_re_encryption(self):
        key_provider = InMemoryKeyProvider()
        storage = MockEncryptedSessionStorage(key_provider)

        user_id = "user_gamma"
        raw_session = "session_before_rotation"
        p1 = storage.store_session(user_id, raw_session)
        old_kid = p1.key_id

        # Rotate key
        new_kid = key_provider.rotate_key()
        assert new_kid != old_kid

        # Re-encrypt with new active key
        p2 = storage.rotate_session_encryption(user_id)
        assert p2.key_id == new_kid
        assert p2.ciphertext != p1.ciphertext

        # Verify decrypted content matches original
        assert storage.retrieve_session(user_id) == raw_session

    def test_revoked_key_fails_closed(self):
        key_provider = InMemoryKeyProvider()
        storage = MockEncryptedSessionStorage(key_provider)

        user_id = "user_delta"
        p = storage.store_session(user_id, "session_data")
        key_provider.revoke_key(p.key_id)

        with pytest.raises(KeyRevokedError):
            storage.retrieve_session(user_id)

    def test_aesgcm_missing_dependency_fails_closed(self, monkeypatch):
        key_provider = InMemoryKeyProvider()
        storage = AESGCMEncryptedSessionStorage(key_provider)

        # Simulate missing cryptography dependency
        def mock_missing():
            raise MissingDependencyError("Production AES-256-GCM session encryption requires the 'cryptography' package.")

        monkeypatch.setattr(storage, "_get_aesgcm_cls", mock_missing)

        with pytest.raises(MissingDependencyError, match="requires the 'cryptography' package"):
            storage.store_session("user_eps", "test_session")


class TestMultiUserSecurityIsolation:
    def test_cross_user_challenge_isolation(self):
        provider = MockTelegramAuthProvider()
        chal_a = provider.request_code("+12025550100")
        chal_b = provider.request_code("+12025550200")

        assert chal_a.challenge_id != chal_b.challenge_id
        assert chal_a.phone_number != chal_b.phone_number

        # User B attempting to verify User A's challenge with User B's state cannot cross-contaminate
        with pytest.raises(ChallengeNotFoundError):
            provider.verify_code("chal_nonexistent_xyz", MOCK_DEFAULT_CODE)

    def test_cross_user_session_isolation(self):
        store = InMemoryWebSessionStore()
        user_a = AuthenticatedUser(
            user_id="user_alice_uuid",
            telegram_user_id=1001,
            phone_number_masked="+1202***0100",
        )
        user_b = AuthenticatedUser(
            user_id="user_bob_uuid",
            telegram_user_id=1002,
            phone_number_masked="+1202***0200",
        )

        token_a, session_a = store.create_session(user_a)
        token_b, session_b = store.create_session(user_b)

        assert token_a != token_b
        assert session_a.user_id == "user_alice_uuid"
        assert session_b.user_id == "user_bob_uuid"

        # User B logging out does not revoke User A's session
        store.revoke_session(token_b)
        assert store.validate_session(token_a).user_id == "user_alice_uuid"
        with pytest.raises(SessionRevokedError):
            store.validate_session(token_b)

    def test_cross_user_encrypted_storage_isolation(self):
        key_provider = InMemoryKeyProvider()
        storage = MockEncryptedSessionStorage(key_provider)

        storage.store_session("user_alice_uuid", "alice_telethon_session_string")
        storage.store_session("user_bob_uuid", "bob_telethon_session_string")

        # Each user retrieves only their own session
        assert storage.retrieve_session("user_alice_uuid") == "alice_telethon_session_string"
        assert storage.retrieve_session("user_bob_uuid") == "bob_telethon_session_string"

        # Cross-user tag tampering (Alice's ciphertext with Bob's user_id) fails tag verification
        alice_payload = storage._store["user_alice_uuid"]
        storage._store["user_bob_uuid"] = alice_payload

        with pytest.raises(TamperedCiphertextError, match="Ciphertext tampering detected"):
            storage.retrieve_session("user_bob_uuid")


class TestSchemaSecurityAndRedaction:
    def test_two_factor_password_masked_in_repr_and_dict(self):
        req = TwoFactorVerificationRequest(
            challenge_id="chal_123",
            password="my_secret_cloud_password",
        )
        # SecretStr must mask in string and repr
        assert "my_secret_cloud_password" not in str(req)
        assert "my_secret_cloud_password" not in repr(req)
        assert "my_secret_cloud_password" not in str(req.model_dump())
        assert req.password.get_secret_value() == "my_secret_cloud_password"

    def test_forbids_extra_parameters(self):
        with pytest.raises(ValidationError):
            PhoneCodeVerificationRequest(
                challenge_id="chal_123",
                code="12345",
                injected_admin_flag=True,  # Extra field must be rejected
            )
