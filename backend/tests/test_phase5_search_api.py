"""
Tests for Phase 5 FastAPI Search Endpoint with Reranking Parameters.

Validates query parameter handling, validation limits, and schema response.
"""

from __future__ import annotations

from unittest.mock import MagicMock

from fastapi.testclient import TestClient

from backend.app.api.routes.search import get_search_service
from backend.app.main import app
from backend.app.retrieval.schemas import HybridSearchResponse


def test_search_api_rerank_disabled_by_default() -> None:
    mock_service = MagicMock()
    mock_service.search.return_value = HybridSearchResponse(
        query="test query",
        mode="hybrid",
        mode_executed="hybrid",
        reranked=False,
        results=[],
    )

    app.dependency_overrides[get_search_service] = lambda: mock_service
    client = TestClient(app)

    response = client.get("/api/v1/search?q=test")
    assert response.status_code == 200
    data = response.json()
    assert data["reranked"] is False
    assert data["rerank_diagnostics"] is None

    # Service was called with rerank=None
    mock_service.search.assert_called_once()
    call_kwargs = mock_service.search.call_args.kwargs
    assert call_kwargs["rerank"] is None


def test_search_api_rerank_parameters_forwarding() -> None:
    mock_service = MagicMock()
    mock_service.search.return_value = HybridSearchResponse(
        query="test query",
        mode="hybrid",
        mode_executed="hybrid",
        reranked=True,
        rerank_diagnostics={"pool_size": 25, "latency_ms": 34.2},
        results=[],
    )

    app.dependency_overrides[get_search_service] = lambda: mock_service
    client = TestClient(app)

    response = client.get("/api/v1/search?q=test&rerank=true&rerank_pool_size=25")
    assert response.status_code == 200
    data = response.json()
    assert data["reranked"] is True
    assert data["rerank_diagnostics"]["pool_size"] == 25

    call_kwargs = mock_service.search.call_args.kwargs
    assert call_kwargs["rerank"] is True
    assert call_kwargs["rerank_pool_size"] == 25

    app.dependency_overrides.clear()


def test_search_api_rerank_pool_size_validation() -> None:
    client = TestClient(app)

    # ge=1, le=500
    res_zero = client.get("/api/v1/search?q=test&rerank_pool_size=0")
    assert res_zero.status_code == 422

    res_large = client.get("/api/v1/search?q=test&rerank_pool_size=999")
    assert res_large.status_code == 422
