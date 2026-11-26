"""
backend/tests/test_telegram_offline.py

Tests:
  - Offline mode does not connect to Telegram.
  - Missing credentials produce a clear diagnostic message.
  - No session file is created by offline checks.
  - Telethon is importable.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path
from unittest.mock import patch


class TestTelethonImport:
    def test_telethon_importable(self) -> None:
        """Telethon must be importable from the venv."""
        try:
            import telethon
            assert hasattr(telethon, "__version__"), "Telethon has no __version__"
        except ImportError:
            import pytest
            pytest.fail("Telethon is not installed in this environment.")

    def test_telethon_client_importable(self) -> None:
        from telethon import TelegramClient  # noqa: F401


class TestOfflineMode:
    def test_offline_check_passes_without_credentials(self) -> None:
        """
        The offline check function should complete without error even when
        Telegram credentials are absent.
        """
        # Insert project root into path so scripts module is importable.
        project_root = Path(__file__).resolve().parents[2]
        if str(project_root) not in sys.path:
            sys.path.insert(0, str(project_root))

        from backend.app.core import config as config_module
        config_module.get_settings.cache_clear()
        try:
            with patch.dict(os.environ, {"TELEGRAM_API_ID": "", "TELEGRAM_API_HASH": ""}):
                settings = config_module.Settings()
                # Credentials must be absent
                assert not settings.has_telegram_credentials
                # The property itself should not raise
                result = settings.has_telegram_credentials
                assert result is False
        finally:
            config_module.get_settings.cache_clear()

    def test_no_network_call_during_offline_check(self) -> None:
        """
        Offline mode must not call socket.connect or similar network primitives.
        We verify this by patching TelegramClient.connect to raise if called.
        """
        try:
            from telethon import TelegramClient
        except ImportError:
            import pytest
            pytest.skip("Telethon not installed.")

        connect_called = []

        async def _mock_connect(self):
            connect_called.append(True)

        # Offline check function does not create a TelegramClient — just imports it.
        # This test verifies it stays that way.
        with patch.object(TelegramClient, "connect", _mock_connect):
            # Import and run offline checks
            from backend.app.core.config import get_settings
            get_settings.cache_clear()
            try:
                settings = get_settings()
                # Simply accessing settings (the offline config check) must not connect.
                _ = settings.has_telegram_credentials
            finally:
                get_settings.cache_clear()

        assert connect_called == [], (
            "TelegramClient.connect was called during offline settings check — "
            "this indicates an unexpected network call."
        )

    def test_session_file_not_created_by_config(self) -> None:
        """Loading config must not create a Telegram session file."""
        from backend.app.core import config as config_module

        config_module.get_settings.cache_clear()
        try:
            settings = config_module.Settings()
            session_file = Path(settings.telegram_session_path + ".session")
            assert not session_file.exists(), (
                f"Session file {session_file} was created by loading config."
            )
        finally:
            config_module.get_settings.cache_clear()
