"""
Tests for FastAPI Search Endpoints (GET /api/v1/search).
"""

from __future__ import annotations

from datetime import UTC, datetime
from unittest.mock import MagicMock

import pytest
from fastapi.testclient import TestClient

from backend.app.api.routes.search import get_search_service
from backend.app.main import app
from backend.app.retrieval.hybrid import ServiceUnavailableError
from backend.app.retrieval.schemas import (
    HybridSearchResponse,
    HybridSearchResult,
)


def _dummy_result(doc_id: str) -> HybridSearchResult:
    return HybridSearchResult(
        document_id=doc_id,
        rank=1,
        fusion_score=0.032,
        final_score=0.032,
        original_text="Python FastAPI Search Engine",
        channel_title="Tech",
        published_at=datetime.now(UTC),
        source_type="test",
        source_dataset="test",
    )


class TestSearchAPI:
    @pytest.fixture
    def client(self) -> TestClient:
        return TestClient(app)

    @pytest.fixture
    def mock_service(self) -> MagicMock:
        mock = MagicMock()
        app.dependency_overrides[get_search_service] = lambda: mock
        yield mock
        app.dependency_overrides.clear()

    def test_search_endpoint_success(self, client: TestClient, mock_service: MagicMock) -> None:
        mock_service.search.return_value = HybridSearchResponse(
            query="fastapi",
            mode="hybrid",
            mode_executed="hybrid",
            total_candidates=1,
            returned_count=1,
            latency_ms=12.5,
            results=[_dummy_result("doc1")],
            index_coverage_status="operational",
            degraded=False,
        )

        response = client.get("/api/v1/search?q=fastapi")
        assert response.status_code == 200
        data = response.json()
        assert data["query"] == "fastapi"
        assert data["mode"] == "hybrid"
        assert len(data["results"]) == 1
        assert data["results"][0]["document_id"] == "doc1"
        assert data["results"][0]["channel_title"] == "Tech"

    def test_search_endpoint_empty_query(self, client: TestClient) -> None:
        response = client.get("/api/v1/search?q=")
        assert response.status_code == 422  # Query min_length=1

    def test_search_endpoint_whitespace_query(self, client: TestClient, mock_service: MagicMock) -> None:
        response = client.get("/api/v1/search?q=   ")
        assert response.status_code == 400
        assert "empty or pure whitespace" in response.json()["detail"]

    def test_search_endpoint_invalid_mode(self, client: TestClient) -> None:
        response = client.get("/api/v1/search?q=test&mode=unknown_mode")
        assert response.status_code == 422

    def test_search_endpoint_service_unavailable(
        self, client: TestClient, mock_service: MagicMock
    ) -> None:
        mock_service.search.side_effect = ServiceUnavailableError("Vector index corrupted")
        response = client.get("/api/v1/search?q=test")
        assert response.status_code == 503
        assert "Vector index corrupted" in response.json()["detail"]
