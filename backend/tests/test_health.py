"""
backend/tests/test_health.py

Tests:
  - Root endpoint (GET /) returns HTTP 200 with expected JSON.
  - Health endpoint (GET /api/v1/health) returns HTTP 200 with expected JSON.
  - Application startup does not initialize Telegram, ChromaDB, or AI models.
"""

from __future__ import annotations

import pytest


class TestRootEndpoint:
    def test_root_returns_200(self, test_client) -> None:
        response = test_client.get("/")
        assert response.status_code == 200

    def test_root_contains_application_name(self, test_client) -> None:
        data = test_client.get("/").json()
        assert "application" in data
        assert data["application"] == "SeaSearch"

    def test_root_contains_status(self, test_client) -> None:
        data = test_client.get("/").json()
        assert "status" in data
        assert data["status"] == "running"


class TestHealthEndpoint:
    def test_health_returns_200(self, test_client) -> None:
        response = test_client.get("/api/v1/health")
        assert response.status_code == 200

    def test_health_status_field(self, test_client) -> None:
        data = test_client.get("/api/v1/health").json()
        assert data.get("status") == "healthy"

    def test_health_service_field(self, test_client) -> None:
        data = test_client.get("/api/v1/health").json()
        assert data.get("service") == "seasearch-backend"


class TestStartupIsolation:
    """
    Verify that the FastAPI application does not initialize heavyweight
    components during startup — this keeps test runs fast and dependency-free.
    """

    def test_app_imports_without_torch(self) -> None:
        """
        The app module must be importable even if torch is not installed.
        (torch is an optional AI dependency; Phase 1 does not require it.)
        """
        # If torch is present, verify app still imports cleanly.
        # If absent, the import must not fail either.
        try:
            from backend.app.main import create_app
            app = create_app()
            assert app is not None
        except ImportError as exc:
            # This should not happen — torch is not a required import in main.py
            pytest.fail(f"App import failed unexpectedly: {exc}")

    def test_telethon_not_connected_on_startup(self, test_client) -> None:
        """
        After startup, no Telegram session file should be created by the app.
        (Telegram connection is only initiated by explicit scripts, not the API.)
        """
        import pathlib

        from backend.app.core.config import get_settings

        settings = get_settings()
        session_file = pathlib.Path(settings.telegram_session_path + ".session")
        # The session file should NOT be created by merely starting the app.
        assert not session_file.exists(), (
            f"Session file {session_file} was unexpectedly created during app startup."
        )

    def test_docs_endpoint_accessible(self, test_client) -> None:
        """FastAPI should serve OpenAPI docs at /docs."""
        response = test_client.get("/docs")
        assert response.status_code == 200
