"""
backend/app/auth/crypto.py — Encrypted Telegram Session Storage Interface.

Defines the contract and implementations for securing sensitive MTProto
session credentials at rest. Enforces authenticated encryption, nonce uniqueness,
tag verification, tamper detection, and key rotation.
"""

from __future__ import annotations

import hashlib
import hmac
import os
import secrets
from abc import ABC, abstractmethod
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import NamedTuple

from backend.app.auth.keys import IKeyProvider, KeyNotFoundError, KeyRevokedError


class CryptoError(Exception):
    """Base exception for authentication crypto errors."""


class TamperedCiphertextError(CryptoError):
    """Raised when ciphertext or authentication tag fails verification."""


class MissingDependencyError(CryptoError):
    """Raised when a required cryptographic library is not installed."""


class SessionNotStoredError(CryptoError):
    """Raised when attempting to retrieve a session that has not been stored."""


@dataclass(frozen=True)
class EncryptedPayload:
    """Immutable representation of an authenticated encrypted session record."""

    key_id: str
    nonce: bytes
    ciphertext: bytes
    tag: bytes
    created_at: datetime

    def to_envelope_bytes(self) -> bytes:
        """Serialize payload into a compact binary envelope."""
        kid_bytes = self.key_id.encode("utf-8")
        kid_len = len(kid_bytes)
        nonce_len = len(self.nonce)
        tag_len = len(self.tag)
        return (
            kid_len.to_bytes(2, "big")
            + kid_bytes
            + nonce_len.to_bytes(2, "big")
            + self.nonce
            + tag_len.to_bytes(2, "big")
            + self.tag
            + self.ciphertext
        )

    @classmethod
    def from_envelope_bytes(cls, data: bytes) -> EncryptedPayload:
        """Parse binary envelope into EncryptedPayload."""
        if len(data) < 6:
            raise TamperedCiphertextError("Invalid envelope: data too short.")
        idx = 0
        kid_len = int.from_bytes(data[idx : idx + 2], "big")
        idx += 2
        kid = data[idx : idx + kid_len].decode("utf-8")
        idx += kid_len

        nonce_len = int.from_bytes(data[idx : idx + 2], "big")
        idx += 2
        nonce = data[idx : idx + nonce_len]
        idx += nonce_len

        tag_len = int.from_bytes(data[idx : idx + 2], "big")
        idx += 2
        tag = data[idx : idx + tag_len]
        idx += tag_len

        ciphertext = data[idx:]
        return cls(
            key_id=kid,
            nonce=nonce,
            ciphertext=ciphertext,
            tag=tag,
            created_at=datetime.now(UTC),
        )


class IEncryptedSessionStorage(ABC):
    """Contract for encrypted MTProto session persistence."""

    @abstractmethod
    def store_session(self, user_id: str, plaintext_session: str) -> EncryptedPayload:
        """
        Encrypt and persist an MTProto session string for a user.

        Args:
            user_id: Unique user identifier.
            plaintext_session: Sensitive Telethon StringSession content.

        Returns:
            EncryptedPayload containing ciphertext, nonce, tag, and key ID.
        """

    @abstractmethod
    def retrieve_session(self, user_id: str) -> str:
        """
        Retrieve and decrypt the MTProto session string for a user.

        Args:
            user_id: Unique user identifier.

        Returns:
            Decrypted plaintext session string.

        Raises:
            SessionNotStoredError: If no session exists for user.
            TamperedCiphertextError: If ciphertext or tag fails authentication.
        """

    @abstractmethod
    def delete_session(self, user_id: str) -> bool:
        """
        Permanently remove a user's encrypted session data.
        Returns True if session was removed.
        """

    @abstractmethod
    def rotate_session_encryption(self, user_id: str) -> EncryptedPayload:
        """
        Re-encrypt an existing stored session with the active key version.
        """


class AESGCMEncryptedSessionStorage(IEncryptedSessionStorage):
    """
    Production AES-256-GCM authenticated session encryption.
    Delegates to the 'cryptography' library when available; fails closed with
    MissingDependencyError if 'cryptography' is not installed.
    Persists envelopes to disk when storage_dir is provided so sessions survive restarts.
    """

    def __init__(self, key_provider: IKeyProvider, storage_dir: str | None = None) -> None:
        from pathlib import Path
        self.key_provider = key_provider
        self.storage_dir = Path(storage_dir) if storage_dir else None
        self._store: dict[str, EncryptedPayload] = {}
        if self.storage_dir:
            self.storage_dir.mkdir(parents=True, exist_ok=True)

    def _get_aesgcm_cls(self):
        try:
            from cryptography.hazmat.primitives.ciphers.aead import AESGCM

            return AESGCM
        except ImportError as exc:
            raise MissingDependencyError(
                "Production AES-256-GCM session encryption requires the 'cryptography' package. "
                "Install 'cryptography' with explicit user authorization."
            ) from exc

    def _session_file(self, user_id: str):
        if not self.storage_dir:
            return None
        safe_name = "".join(c for c in user_id if c.isalnum() or c in ("-", "_"))
        return self.storage_dir / f"{safe_name}.enc"

    def store_session(self, user_id: str, plaintext_session: str) -> EncryptedPayload:
        if not plaintext_session or not plaintext_session.strip():
            raise ValueError("Cannot store empty session content.")

        aesgcm_cls = self._get_aesgcm_cls()
        kid, key_bytes = self.key_provider.get_active_key()
        nonce = secrets.token_bytes(12)  # Standard 96-bit GCM nonce
        aesgcm = aesgcm_cls(key_bytes)

        # In AESGCM.encrypt, the 16-byte authentication tag is appended to the ciphertext
        combined = aesgcm.encrypt(nonce, plaintext_session.encode("utf-8"), user_id.encode("utf-8"))
        ciphertext = combined[:-16]
        tag = combined[-16:]

        payload = EncryptedPayload(
            key_id=kid,
            nonce=nonce,
            ciphertext=ciphertext,
            tag=tag,
            created_at=datetime.now(UTC),
        )
        self._store[user_id] = payload

        file_path = self._session_file(user_id)
        if file_path:
            file_path.parent.mkdir(parents=True, exist_ok=True)
            temp_path = file_path.with_suffix(".tmp")
            temp_path.write_bytes(payload.to_envelope_bytes())
            temp_path.replace(file_path)

        return payload

    def retrieve_session(self, user_id: str) -> str:
        payload = self._store.get(user_id)
        if payload is None:
            file_path = self._session_file(user_id)
            if file_path and file_path.exists():
                try:
                    payload = EncryptedPayload.from_envelope_bytes(file_path.read_bytes())
                    self._store[user_id] = payload
                except Exception as exc:
                    raise TamperedCiphertextError(
                        f"Stored encrypted session file corrupted or tampered for user '{user_id}'."
                    ) from exc

        if payload is None:
            raise SessionNotStoredError(f"No stored session for user '{user_id}'.")

        aesgcm_cls = self._get_aesgcm_cls()
        key_bytes = self.key_provider.get_key_by_id(payload.key_id)
        aesgcm = aesgcm_cls(key_bytes)

        combined = payload.ciphertext + payload.tag
        try:
            decrypted = aesgcm.decrypt(payload.nonce, combined, user_id.encode("utf-8"))
            return decrypted.decode("utf-8")
        except Exception as exc:
            raise TamperedCiphertextError(
                f"Authentication tag verification failed for user '{user_id}': ciphertext tampered or incorrect key."
            ) from exc

    def delete_session(self, user_id: str) -> bool:
        removed = False
        if user_id in self._store:
            del self._store[user_id]
            removed = True
        file_path = self._session_file(user_id)
        if file_path and file_path.exists():
            try:
                file_path.unlink()
                removed = True
            except OSError:
                pass
        return removed

    def rotate_session_encryption(self, user_id: str) -> EncryptedPayload:
        decrypted = self.retrieve_session(user_id)
        return self.store_session(user_id, decrypted)


class MockEncryptedSessionStorage(IEncryptedSessionStorage):
    """
    Offline authenticated envelope storage for Phase 8B-1 tests.

    Uses an authenticated envelope with HMAC-SHA256 tag verification:
      tag = HMAC-SHA256(key, nonce + user_id + ciphertext)
    Guarantees:
      - 100% offline with zero external package dependencies.
      - Enforces nonce uniqueness.
      - Constant-time authentication tag verification.
      - Rejection of tampered ciphertext or wrong keys.
      - Key rotation support.
      - Zero plaintext stored in memory.
    """

    def __init__(self, key_provider: IKeyProvider) -> None:
        self.key_provider = key_provider
        self._store: dict[str, EncryptedPayload] = {}

    def _compute_tag(self, key_bytes: bytes, nonce: bytes, user_id: str, ciphertext: bytes) -> bytes:
        h = hmac.new(key_bytes, nonce + user_id.encode("utf-8") + ciphertext, hashlib.sha256)
        return h.digest()

    def store_session(self, user_id: str, plaintext_session: str) -> EncryptedPayload:
        if not plaintext_session or not plaintext_session.strip():
            raise ValueError("Cannot store empty session content.")

        kid, key_bytes = self.key_provider.get_active_key()
        nonce = secrets.token_bytes(16)

        # Deterministic synthetic keystream derived via HMAC-SHA256 for test masking
        mask_key = hmac.new(key_bytes, nonce + b"mask", hashlib.sha256).digest()
        raw_bytes = plaintext_session.encode("utf-8")
        repeated_mask = (mask_key * ((len(raw_bytes) // len(mask_key)) + 1))[: len(raw_bytes)]
        ciphertext = bytes(a ^ b for a, b in zip(raw_bytes, repeated_mask))

        tag = self._compute_tag(key_bytes, nonce, user_id, ciphertext)

        payload = EncryptedPayload(
            key_id=kid,
            nonce=nonce,
            ciphertext=ciphertext,
            tag=tag,
            created_at=datetime.now(UTC),
        )
        self._store[user_id] = payload
        return payload

    def retrieve_session(self, user_id: str) -> str:
        if user_id not in self._store:
            raise SessionNotStoredError(f"No stored session for user '{user_id}'.")

        payload = self._store[user_id]
        key_bytes = self.key_provider.get_key_by_id(payload.key_id)

        # Constant-time tag check
        expected_tag = self._compute_tag(key_bytes, payload.nonce, user_id, payload.ciphertext)
        if not hmac.compare_digest(payload.tag, expected_tag):
            raise TamperedCiphertextError(
                f"Ciphertext tampering detected for user '{user_id}': HMAC authentication tag invalid."
            )

        mask_key = hmac.new(key_bytes, payload.nonce + b"mask", hashlib.sha256).digest()
        repeated_mask = (mask_key * ((len(payload.ciphertext) // len(mask_key)) + 1))[: len(payload.ciphertext)]
        plaintext_bytes = bytes(a ^ b for a, b in zip(payload.ciphertext, repeated_mask))
        return plaintext_bytes.decode("utf-8")

    def delete_session(self, user_id: str) -> bool:
        if user_id in self._store:
            del self._store[user_id]
            return True
        return False

    def rotate_session_encryption(self, user_id: str) -> EncryptedPayload:
        decrypted = self.retrieve_session(user_id)
        return self.store_session(user_id, decrypted)
