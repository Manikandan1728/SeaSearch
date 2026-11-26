"""
backend/app/auth/keys.py — Key Management and Provider Abstractions.

Defines key-provider interfaces and in-memory key stores for managing
master and tenant encryption keys outside source code.
Guarantees key versioning, rotation, and revocation without logging secrets.
"""

from __future__ import annotations

import secrets
from abc import ABC, abstractmethod
from typing import NamedTuple


class KeyNotFoundError(Exception):
    """Raised when a requested key ID does not exist in the provider."""


class KeyRevokedError(Exception):
    """Raised when attempting to use a revoked encryption key."""


class KeyRecord(NamedTuple):
    """Internal key entry."""

    key_id: str
    key_bytes: bytes
    is_revoked: bool
    version: int


class IKeyProvider(ABC):
    """Abstract provider managing encryption keys."""

    @abstractmethod
    def get_active_key(self) -> tuple[str, bytes]:
        """
        Return the currently active key identifier and raw key bytes for encryption.
        Returns:
            Tuple of (key_id, key_bytes).
        """

    @abstractmethod
    def get_key_by_id(self, key_id: str) -> bytes:
        """
        Retrieve a specific key by its ID for decryption.

        Raises:
            KeyNotFoundError: If key_id is not found.
            KeyRevokedError: If key_id has been revoked.
        """

    @abstractmethod
    def rotate_key(self) -> str:
        """
        Generate and activate a new key version while retaining older versions for decryption.
        Returns:
            The new active key_id.
        """

    @abstractmethod
    def revoke_key(self, key_id: str) -> bool:
        """
        Revoke a key, rendering it unusable for future decryption.
        Returns:
            True if key was revoked.
        """


class InMemoryKeyProvider(IKeyProvider):
    """
    In-memory key provider for testing and offline foundations.
    Never persists keys to disk and prevents key leaking in strings/repr.
    """

    def __init__(self, key_length_bytes: int = 32) -> None:
        self.key_length_bytes = key_length_bytes
        self._keys: dict[str, KeyRecord] = {}
        self._current_version = 0
        self._active_key_id: str | None = None
        # Initialize initial root key
        self.rotate_key()

    def get_active_key(self) -> tuple[str, bytes]:
        if not self._active_key_id or self._active_key_id not in self._keys:
            raise KeyNotFoundError("No active encryption key available.")
        record = self._keys[self._active_key_id]
        if record.is_revoked:
            raise KeyRevokedError(f"Active key '{self._active_key_id}' is revoked.")
        return record.key_id, record.key_bytes

    def get_key_by_id(self, key_id: str) -> bytes:
        if key_id not in self._keys:
            raise KeyNotFoundError(f"Encryption key '{key_id}' not found.")
        record = self._keys[key_id]
        if record.is_revoked:
            raise KeyRevokedError(f"Encryption key '{key_id}' has been revoked.")
        return record.key_bytes

    def rotate_key(self) -> str:
        self._current_version += 1
        new_kid = f"k_v{self._current_version}_{secrets.token_hex(4)}"
        key_material = secrets.token_bytes(self.key_length_bytes)
        self._keys[new_kid] = KeyRecord(
            key_id=new_kid,
            key_bytes=key_material,
            is_revoked=False,
            version=self._current_version,
        )
        self._active_key_id = new_kid
        return new_kid

    def revoke_key(self, key_id: str) -> bool:
        if key_id not in self._keys:
            raise KeyNotFoundError(f"Encryption key '{key_id}' not found.")
        old_record = self._keys[key_id]
        self._keys[key_id] = KeyRecord(
            key_id=old_record.key_id,
            key_bytes=old_record.key_bytes,
            is_revoked=True,
            version=old_record.version,
        )
        if self._active_key_id == key_id:
            # Must rotate to a new active key if current one was revoked
            self.rotate_key()
        return True

    def __repr__(self) -> str:
        # Prevent secret exposure in repr or log dumps
        return f"<InMemoryKeyProvider active_kid='{self._active_key_id}' versions={len(self._keys)}>"


class PersistentKeyProvider(IKeyProvider):
    """
    Persistent key provider for production session storage.
    Stores encryption keys in a local file with atomic writes, or derives from SEASEARCH_MASTER_KEY.
    Survives application restarts while preventing key leaks.
    """

    def __init__(self, key_file_path: str = "data/.key", key_length_bytes: int = 32) -> None:
        import os
        from pathlib import Path

        self.key_file_path = Path(key_file_path)
        self.key_length_bytes = key_length_bytes
        self._keys: dict[str, KeyRecord] = {}
        self._current_version = 0
        self._active_key_id: str | None = None

        self._load_or_create()

    def _load_or_create(self) -> None:
        import json
        import os

        env_key = os.environ.get("SEASEARCH_MASTER_KEY", "").strip()
        if env_key:
            import hashlib
            derived = hashlib.sha256(env_key.encode("utf-8")).digest()
            kid = "k_env_v1"
            self._keys[kid] = KeyRecord(
                key_id=kid,
                key_bytes=derived,
                is_revoked=False,
                version=1,
            )
            self._active_key_id = kid
            self._current_version = 1
            return

        if self.key_file_path.exists():
            try:
                content = self.key_file_path.read_text(encoding="utf-8")
                data = json.loads(content)
                self._current_version = data.get("current_version", 0)
                self._active_key_id = data.get("active_key_id")
                for item in data.get("keys", []):
                    rec = KeyRecord(
                        key_id=item["key_id"],
                        key_bytes=bytes.fromhex(item["key_bytes_hex"]),
                        is_revoked=item["is_revoked"],
                        version=item["version"],
                    )
                    self._keys[rec.key_id] = rec
                if self._active_key_id and self._active_key_id in self._keys:
                    return
            except Exception:
                pass

        # If not loaded from env or valid file, create root key
        self.rotate_key()

    def _persist(self) -> None:
        import json
        import os

        # Don't overwrite if using env key exclusively
        if os.environ.get("SEASEARCH_MASTER_KEY", "").strip():
            return

        self.key_file_path.parent.mkdir(parents=True, exist_ok=True)
        data = {
            "current_version": self._current_version,
            "active_key_id": self._active_key_id,
            "keys": [
                {
                    "key_id": k.key_id,
                    "key_bytes_hex": k.key_bytes.hex(),
                    "is_revoked": k.is_revoked,
                    "version": k.version,
                }
                for k in self._keys.values()
            ],
        }
        # Atomic write
        temp_path = self.key_file_path.with_suffix(".tmp")
        temp_path.write_text(json.dumps(data), encoding="utf-8")
        temp_path.replace(self.key_file_path)

    def get_active_key(self) -> tuple[str, bytes]:
        if not self._active_key_id or self._active_key_id not in self._keys:
            raise KeyNotFoundError("No active encryption key available.")
        record = self._keys[self._active_key_id]
        if record.is_revoked:
            raise KeyRevokedError(f"Active key '{self._active_key_id}' is revoked.")
        return record.key_id, record.key_bytes

    def get_key_by_id(self, key_id: str) -> bytes:
        if key_id not in self._keys:
            raise KeyNotFoundError(f"Encryption key '{key_id}' not found.")
        record = self._keys[key_id]
        if record.is_revoked:
            raise KeyRevokedError(f"Encryption key '{key_id}' has been revoked.")
        return record.key_bytes

    def rotate_key(self) -> str:
        self._current_version += 1
        new_kid = f"k_v{self._current_version}_{secrets.token_hex(4)}"
        key_material = secrets.token_bytes(self.key_length_bytes)
        self._keys[new_kid] = KeyRecord(
            key_id=new_kid,
            key_bytes=key_material,
            is_revoked=False,
            version=self._current_version,
        )
        self._active_key_id = new_kid
        self._persist()
        return new_kid

    def revoke_key(self, key_id: str) -> bool:
        if key_id not in self._keys:
            raise KeyNotFoundError(f"Encryption key '{key_id}' not found.")
        old_record = self._keys[key_id]
        self._keys[key_id] = KeyRecord(
            key_id=old_record.key_id,
            key_bytes=old_record.key_bytes,
            is_revoked=True,
            version=old_record.version,
        )
        if self._active_key_id == key_id:
            self.rotate_key()
        else:
            self._persist()
        return True

    def __repr__(self) -> str:
        return f"<PersistentKeyProvider active_kid='{self._active_key_id}' versions={len(self._keys)}>"
