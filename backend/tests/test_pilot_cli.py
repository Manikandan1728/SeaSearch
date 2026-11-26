"""
backend/tests/test_pilot_cli.py — Offline Unit Tests for the Pilot Ingestion CLI.

Tests:
  - Dry-run validation (passes cleanly, makes no network calls, creates no files).
  - Safety bounds: Channel count enforcement (max 2 channels).
  - Safety bounds: Channel message limit (max 50 per channel).
  - Safety bounds: Total message limit (max 100 overall).
  - Production path rejection via CLI argument.
  - Missing credentials behavior (fails closed when not in dry-run).
"""

from __future__ import annotations

import os
from pathlib import Path
from unittest.mock import patch

import pytest

from backend.app.core import config as config_module
from scripts.ingest_telegram_pilot import main


class TestPilotCLI:
    """Tests verifying CLI argument validation and dry-run safety."""

    def test_dry_run_success_without_network_or_files(
        self, tmp_path: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        target_db = tmp_path / "pilot" / "sqlite" / "seasearch_pilot.db"

        exit_code = main(
            [
                "--dry-run",
                "--channels",
                "@telegram",
                "@durov",
                "--limit-per-channel",
                "25",
                "--max-total",
                "50",
                "--pilot-db",
                str(target_db),
            ]
        )

        assert exit_code == 0
        assert not target_db.exists(), "Dry run must NOT create persistent database file!"

        captured = capsys.readouterr().out
        assert "DRY-RUN VERIFIED" in captured
        assert "@telegram, @durov" in captured
        assert "25 messages" in captured

    def test_reject_more_than_two_channels(self, tmp_path: Path) -> None:
        target_db = tmp_path / "pilot" / "sqlite" / "seasearch_pilot.db"

        exit_code = main(
            [
                "--dry-run",
                "--channels",
                "@ch1",
                "@ch2",
                "@ch3",
                "--pilot-db",
                str(target_db),
            ]
        )

        assert exit_code == 1

    def test_reject_excessive_limit_per_channel(self, tmp_path: Path) -> None:
        target_db = tmp_path / "pilot" / "sqlite" / "seasearch_pilot.db"

        exit_code = main(
            [
                "--dry-run",
                "--channels",
                "@telegram",
                "--limit-per-channel",
                "51",  # Max is 50
                "--pilot-db",
                str(target_db),
            ]
        )

        assert exit_code == 1

    def test_reject_excessive_max_total(self, tmp_path: Path) -> None:
        target_db = tmp_path / "pilot" / "sqlite" / "seasearch_pilot.db"

        exit_code = main(
            [
                "--dry-run",
                "--channels",
                "@telegram",
                "--max-total",
                "101",  # Max is 100
                "--pilot-db",
                str(target_db),
            ]
        )

        assert exit_code == 1

    def test_reject_production_db_path(self) -> None:
        exit_code = main(
            [
                "--dry-run",
                "--channels",
                "@telegram",
                "--pilot-db",
                r"C:\Dev\seasearch-data\sqlite\seasearch.db",
            ]
        )

        assert exit_code == 1

    def test_reject_wildcard_or_invalid_channel_name(self, tmp_path: Path) -> None:
        target_db = tmp_path / "pilot" / "sqlite" / "seasearch_pilot.db"

        exit_code = main(
            [
                "--dry-run",
                "--channels",
                "*",
                "--pilot-db",
                str(target_db),
            ]
        )
        assert exit_code == 1

    def test_dry_run_never_prints_secrets_or_session(
        self, tmp_path: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        target_db = tmp_path / "pilot" / "sqlite" / "seasearch_pilot.db"

        exit_code = main(
            [
                "--dry-run",
                "--channels",
                "@telegram",
                "--pilot-db",
                str(target_db),
            ]
        )
        assert exit_code == 0
        captured = capsys.readouterr().out
        assert "api_hash" not in captured.lower()
        assert "session" not in captured.lower()
        assert ".session" not in captured

    def test_live_execution_fails_closed_without_credentials(self, tmp_path: Path) -> None:
        target_db = tmp_path / "pilot" / "sqlite" / "seasearch_pilot.db"

        with patch.dict(os.environ, {"TELEGRAM_API_ID": "", "TELEGRAM_API_HASH": ""}):
            config_module.get_settings.cache_clear()
            try:
                exit_code = main(
                    [
                        "--channels",
                        "@telegram",
                        "--pilot-db",
                        str(target_db),
                    ]
                )
                assert exit_code == 1
                assert not target_db.exists()
            finally:
                config_module.get_settings.cache_clear()
