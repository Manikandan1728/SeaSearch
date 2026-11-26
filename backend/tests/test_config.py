"""
backend/tests/test_config.py

Tests:
  - Settings load successfully with defaults.
  - Telegram credentials are optional (app starts without them).
  - Invalid TELEGRAM_API_ID values are rejected.
  - Secret values are not leaked through safe_dict().
  - Relative paths are resolved to absolute paths.
"""

from __future__ import annotations

import os
from pathlib import Path
from unittest.mock import patch


class TestDefaultSettings:
    def test_settings_load_without_env_file(self) -> None:
        """Settings must load successfully even when no .env file exists."""
        # Clear the lru_cache to get a fresh instance with controlled env.
        from backend.app.core import config as config_module

        config_module.get_settings.cache_clear()
        try:
            with patch.dict(os.environ, {}, clear=False):
                settings = config_module.Settings()
            assert settings.app_name == "SeaSearch"
            assert settings.app_env == "development"
            assert settings.debug is False
            assert settings.host == "127.0.0.1"
            assert settings.port == 8000
            assert settings.log_level == "INFO"
        finally:
            config_module.get_settings.cache_clear()

    def test_telegram_credentials_optional(self) -> None:
        """Application must configure successfully without Telegram credentials."""
        from backend.app.core import config as config_module

        config_module.get_settings.cache_clear()
        try:
            env_override = {
                "TELEGRAM_API_ID": "",
                "TELEGRAM_API_HASH": "",
            }
            with patch.dict(os.environ, env_override):
                settings = config_module.Settings()

            assert settings.telegram_api_id is None
            assert settings.telegram_api_hash is None
            assert settings.has_telegram_credentials is False
        finally:
            config_module.get_settings.cache_clear()

    def test_has_telegram_credentials_true_when_set(self) -> None:
        from backend.app.core import config as config_module

        config_module.get_settings.cache_clear()
        try:
            env_override = {
                "TELEGRAM_API_ID": "12345678",
                "TELEGRAM_API_HASH": "abcdef1234567890abcdef1234567890",
            }
            with patch.dict(os.environ, env_override):
                settings = config_module.Settings()

            assert settings.telegram_api_id == 12345678
            assert settings.has_telegram_credentials is True
        finally:
            config_module.get_settings.cache_clear()


class TestCredentialValidation:
    def test_invalid_api_id_string_rejected(self) -> None:
        """Non-numeric API IDs must raise a validation error."""
        import pytest
        from pydantic import ValidationError

        from backend.app.core import config as config_module

        config_module.get_settings.cache_clear()
        try:
            with pytest.raises(ValidationError):
                with patch.dict(os.environ, {"TELEGRAM_API_ID": "not-a-number"}):
                    config_module.Settings()
        finally:
            config_module.get_settings.cache_clear()

    def test_negative_api_id_rejected(self) -> None:
        """Negative API IDs must raise a validation error."""
        import pytest
        from pydantic import ValidationError

        from backend.app.core import config as config_module

        config_module.get_settings.cache_clear()
        try:
            with pytest.raises(ValidationError):
                with patch.dict(os.environ, {"TELEGRAM_API_ID": "-1"}):
                    config_module.Settings()
        finally:
            config_module.get_settings.cache_clear()

    def test_zero_api_id_treated_as_not_set(self) -> None:
        """API ID of 0 should be treated as unconfigured (None)."""
        from backend.app.core import config as config_module

        config_module.get_settings.cache_clear()
        try:
            with patch.dict(os.environ, {"TELEGRAM_API_ID": "0"}):
                settings = config_module.Settings()
            assert settings.telegram_api_id is None
        finally:
            config_module.get_settings.cache_clear()


class TestSecretSafety:
    def test_safe_dict_does_not_expose_api_hash(self) -> None:
        """safe_dict() must not contain the Telegram API hash."""
        from backend.app.core import config as config_module

        config_module.get_settings.cache_clear()
        try:
            secret_hash = "abcdef1234567890abcdef1234567890"
            env_override = {
                "TELEGRAM_API_ID": "12345678",
                "TELEGRAM_API_HASH": secret_hash,
            }
            with patch.dict(os.environ, env_override):
                settings = config_module.Settings()

            safe = settings.safe_dict()
            safe_str = str(safe)
            assert secret_hash not in safe_str, (
                "The API hash was found in safe_dict() output — secret exposure!"
            )
        finally:
            config_module.get_settings.cache_clear()

    def test_safe_dict_does_not_expose_api_id_directly(self) -> None:
        """safe_dict() should not expose raw API ID (only 'telegram_configured' flag)."""
        from backend.app.core import config as config_module

        config_module.get_settings.cache_clear()
        try:
            with patch.dict(os.environ, {"TELEGRAM_API_ID": "99887766"}):
                settings = config_module.Settings()

            safe = settings.safe_dict()
            assert "telegram_api_id" not in safe
            assert "telegram_configured" in safe
        finally:
            config_module.get_settings.cache_clear()


class TestPathResolution:
    def test_sqlite_path_is_absolute(self) -> None:
        """SQLite path must resolve to an absolute path."""
        from backend.app.core import config as config_module

        config_module.get_settings.cache_clear()
        try:
            settings = config_module.Settings()
            assert Path(settings.sqlite_db_path).is_absolute(), (
                f"sqlite_db_path is not absolute: {settings.sqlite_db_path}"
            )
        finally:
            config_module.get_settings.cache_clear()

    def test_chroma_path_is_absolute(self) -> None:
        """ChromaDB path must resolve to an absolute path."""
        from backend.app.core import config as config_module

        config_module.get_settings.cache_clear()
        try:
            settings = config_module.Settings()
            assert Path(settings.chroma_persist_dir).is_absolute()
        finally:
            config_module.get_settings.cache_clear()

    def test_session_path_is_absolute(self) -> None:
        """Telegram session path must resolve to an absolute path."""
        from backend.app.core import config as config_module

        config_module.get_settings.cache_clear()
        try:
            settings = config_module.Settings()
            # session path is a file prefix; check its parent directory
            assert Path(settings.telegram_session_path).is_absolute()
        finally:
            config_module.get_settings.cache_clear()
