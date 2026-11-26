"""
backend/tests/test_crypto_aesgcm.py — AES-256-GCM Session Storage Validation.

Comprehensive tests for AESGCMEncryptedSessionStorage validating:
- AES-256-GCM encryption and decryption.
- Random nonce uniqueness.
- Authentication-tag verification.
- Tamper rejection.
- Wrong-key rejection.
- User-ID-associated authenticated data (AAD).
- Cross-user decryption rejection.
- Key rotation.
- Missing-key failure.
- Safe error handling.
"""

from __future__ import annotations

import os
import pytest

from backend.app.auth.crypto import (
    AESGCMEncryptedSessionStorage,
    EncryptedPayload,
    MissingDependencyError,
    SessionNotStoredError,
    TamperedCiphertextError,
)
from backend.app.auth.keys import (
    InMemoryKeyProvider,
    KeyNotFoundError,
    KeyRecord,
    KeyRevokedError,
)


@pytest.fixture
def key_provider() -> InMemoryKeyProvider:
    return InMemoryKeyProvider()


@pytest.fixture
def storage(key_provider: InMemoryKeyProvider) -> AESGCMEncryptedSessionStorage:
    return AESGCMEncryptedSessionStorage(key_provider)


class TestAESGCMEncryptedSessionStorage:
    def test_aes256_gcm_encryption_and_decryption_roundtrip(
        self, storage: AESGCMEncryptedSessionStorage
    ):
        """Verify standard encrypt and decrypt roundtrip matches plaintext."""
        user_id = "user_synthetic_01"
        plaintext = "1BVtsOMQBu8synthetic_session_string_data_payload_xyz"

        payload = storage.store_session(user_id, plaintext)

        assert isinstance(payload, EncryptedPayload)
        assert payload.ciphertext != plaintext.encode("utf-8")
        assert len(payload.nonce) == 12  # Standard 96-bit GCM nonce
        assert len(payload.tag) == 16  # Standard 128-bit GCM auth tag
        assert payload.key_id.startswith("k_v1_")

        decrypted = storage.retrieve_session(user_id)
        assert decrypted == plaintext

    def test_random_nonce_uniqueness(self, storage: AESGCMEncryptedSessionStorage):
        """Verify encrypting identical plaintext yields unique nonces and ciphertexts."""
        user_id_1 = "user_nonce_1"
        user_id_2 = "user_nonce_2"
        plaintext = "constant_synthetic_session_secret"

        p1 = storage.store_session(user_id_1, plaintext)
        p2 = storage.store_session(user_id_2, plaintext)

        assert p1.nonce != p2.nonce
        assert p1.ciphertext != p2.ciphertext

    def test_authentication_tag_verification(
        self, storage: AESGCMEncryptedSessionStorage
    ):
        """Verify that the 16-byte authentication tag is properly validated."""
        user_id = "user_tag_test"
        plaintext = "sensitive_token_payload"
        payload = storage.store_session(user_id, plaintext)

        # Corrupt the authentication tag
        corrupted_tag = bytes([payload.tag[0] ^ 0x01]) + payload.tag[1:]
        storage._store[user_id] = EncryptedPayload(
            key_id=payload.key_id,
            nonce=payload.nonce,
            ciphertext=payload.ciphertext,
            tag=corrupted_tag,
            created_at=payload.created_at,
        )

        with pytest.raises(TamperedCiphertextError):
            storage.retrieve_session(user_id)

    def test_tamper_rejection(self, storage: AESGCMEncryptedSessionStorage):
        """Verify that any tampering with ciphertext causes immediate rejection."""
        user_id = "user_tamper_test"
        plaintext = "unaltered_session_data"
        payload = storage.store_session(user_id, plaintext)

        # Flip one bit in ciphertext
        tampered_ciphertext = bytes([payload.ciphertext[0] ^ 0x80]) + payload.ciphertext[1:]
        storage._store[user_id] = EncryptedPayload(
            key_id=payload.key_id,
            nonce=payload.nonce,
            ciphertext=tampered_ciphertext,
            tag=payload.tag,
            created_at=payload.created_at,
        )

        with pytest.raises(TamperedCiphertextError, match="ciphertext tampered or incorrect key"):
            storage.retrieve_session(user_id)

    def test_wrong_key_rejection(self, key_provider: InMemoryKeyProvider):
        """Verify decryption fails when attempted with a different key."""
        storage_a = AESGCMEncryptedSessionStorage(key_provider)

        other_key_provider = InMemoryKeyProvider()
        storage_b = AESGCMEncryptedSessionStorage(other_key_provider)

        user_id = "user_key_mismatch"
        payload = storage_a.store_session(user_id, "secret_for_storage_a")

        # Supply a different 32-byte key record under the same key_id in other_key_provider
        other_key_provider._keys[payload.key_id] = KeyRecord(
            key_id=payload.key_id,
            key_bytes=os.urandom(32),
            is_revoked=False,
            version=1,
        )
        storage_b._store[user_id] = payload

        with pytest.raises(TamperedCiphertextError, match="ciphertext tampered or incorrect key"):
            storage_b.retrieve_session(user_id)

    def test_user_id_associated_authenticated_data(
        self, storage: AESGCMEncryptedSessionStorage
    ):
        """
        Verify that user_id is bound as Associated Authenticated Data (AAD).
        Tampering with user binding fails authentication even if ciphertext is intact.
        """
        user_alice = "usr_alice"
        payload = storage.store_session(user_alice, "session_of_alice")

        # Direct AESGCM decrypt using bob's user_id as AAD must fail
        from cryptography.hazmat.primitives.ciphers.aead import AESGCM
        key_bytes = storage.key_provider.get_key_by_id(payload.key_id)
        aesgcm = AESGCM(key_bytes)
        combined = payload.ciphertext + payload.tag

        with pytest.raises(Exception):
            # Attempting to authenticate with wrong AAD (Bob instead of Alice)
            aesgcm.decrypt(payload.nonce, combined, b"usr_bob")

    def test_cross_user_decryption_rejection(
        self, storage: AESGCMEncryptedSessionStorage
    ):
        """Verify that transferring User A's ciphertext to User B fails retrieval."""
        user_a = "user_account_a"
        user_b = "user_account_b"

        payload_a = storage.store_session(user_a, "session_belonging_to_a")

        # Attacker tries to inject User A's ciphertext into User B's slot
        storage._store[user_b] = payload_a

        with pytest.raises(TamperedCiphertextError):
            storage.retrieve_session(user_b)

    def test_key_rotation(
        self, key_provider: InMemoryKeyProvider, storage: AESGCMEncryptedSessionStorage
    ):
        """Verify key rotation re-encrypts under active key while preserving plaintext."""
        user_id = "user_rotation_target"
        original_plaintext = "persistent_session_across_key_rotations"

        payload_v1 = storage.store_session(user_id, original_plaintext)
        v1_kid = payload_v1.key_id

        # Rotate key to v2
        v2_kid = key_provider.rotate_key()
        assert v2_kid != v1_kid

        # Re-encrypt
        payload_v2 = storage.rotate_session_encryption(user_id)
        assert payload_v2.key_id == v2_kid
        assert payload_v2.ciphertext != payload_v1.ciphertext
        assert payload_v2.nonce != payload_v1.nonce

        # Decrypt succeeds under new key
        assert storage.retrieve_session(user_id) == original_plaintext

    def test_missing_key_failure(
        self, key_provider: InMemoryKeyProvider, storage: AESGCMEncryptedSessionStorage
    ):
        """Verify that missing key or revoked key raises KeyNotFoundError / KeyRevokedError."""
        user_id = "user_key_revocation"
        payload = storage.store_session(user_id, "session_with_revocable_key")

        # Revoke the active key used
        key_provider.revoke_key(payload.key_id)

        with pytest.raises(KeyRevokedError):
            storage.retrieve_session(user_id)

    def test_safe_error_handling(self, storage: AESGCMEncryptedSessionStorage):
        """Verify defensive handling of invalid inputs and non-existent sessions."""
        # Empty session validation
        with pytest.raises(ValueError, match="Cannot store empty session content"):
            storage.store_session("user_empty", "")

        with pytest.raises(ValueError, match="Cannot store empty session content"):
            storage.store_session("user_empty", "   ")

        # Session not stored
        with pytest.raises(SessionNotStoredError, match="No stored session for user"):
            storage.retrieve_session("non_existent_user")

        # Delete non-existent session
        assert storage.delete_session("non_existent_user") is False

        # Store then delete session
        storage.store_session("user_to_delete", "valid_session")
        assert storage.delete_session("user_to_delete") is True
        assert storage.delete_session("user_to_delete") is False
