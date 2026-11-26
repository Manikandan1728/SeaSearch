"""
backend/tests/conftest.py — Shared pytest fixtures.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

# Ensure the project root is on sys.path for all tests.
_PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))


@pytest.fixture(scope="session")
def project_root() -> Path:
    """Return the absolute project root path."""
    return _PROJECT_ROOT


@pytest.fixture(scope="module")
def test_client():
    """
    Create a synchronous TestClient for the FastAPI application.
    Uses module scope to avoid repeated app construction within a test file.
    """
    # Import here to avoid importing at collection time before sys.path is set.
    from backend.app.main import create_app

    application = create_app()
    with TestClient(application) as client:
        yield client
