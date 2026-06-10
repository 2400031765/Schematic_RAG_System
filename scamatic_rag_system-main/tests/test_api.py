"""
Tests for FastAPI Endpoints
============================
Verifies all API endpoints using httpx TestClient.
"""

import pytest
from fastapi.testclient import TestClient
from pathlib import Path

from main import app, engine


@pytest.fixture(scope="module")
def client():
    """Create a test client."""
    return TestClient(app)


class TestHealthEndpoint:
    """Test the /health endpoint."""

    def test_health_returns_200(self, client):
        """Test health check returns 200."""
        response = client.get("/health")
        assert response.status_code == 200
        data = response.json()
        assert data["status"] == "healthy"


class TestIngestEndpoint:
    """Test the /ingest endpoint."""

    def test_ingest_success(self, client):
        """Test document ingestion succeeds."""
        data_dir = str(Path(__file__).resolve().parent.parent / "data")
        response = client.post("/ingest", json={"data_dir": data_dir})
        assert response.status_code == 200
        data = response.json()
        assert data["status"] == "success"
        assert data["documents_loaded"] > 0
        assert data["chunks_created"] > 0
        assert data["vectors_indexed"] > 0

    def test_ingest_invalid_dir(self, client):
        """Test ingestion with invalid directory returns 404."""
        response = client.post("/ingest", json={"data_dir": "/nonexistent/path"})
        assert response.status_code == 404


class TestSearchEndpoints:
    """Test the /search/raw and /search/enhanced endpoints."""

    def test_raw_search(self, client):
        """Test raw vector search returns results."""
        response = client.post(
            "/search/raw",
            json={"query": "vector embeddings", "top_k": 3}
        )
        assert response.status_code == 200
        data = response.json()
        assert data["strategy"] == "Strategy A: Raw Vector Search"
        assert len(data["results"]) == 3

    def test_enhanced_search(self, client):
        """Test enhanced search returns results with expansion."""
        response = client.post(
            "/search/enhanced",
            json={"query": "How does the system handle peak load?", "top_k": 3}
        )
        assert response.status_code == 200
        data = response.json()
        assert data["strategy"] == "Strategy B: AI-Enhanced Retrieval"
        assert data["expanded_query"] is not None
        assert len(data["results"]) == 3


class TestBenchmarkEndpoint:
    """Test the /benchmark endpoint."""

    def test_benchmark_runs(self, client):
        """Test benchmark endpoint returns comparisons."""
        response = client.get("/benchmark")
        assert response.status_code == 200
        data = response.json()
        assert data["status"] == "success"
        assert data["total_queries"] >= 3
        assert len(data["comparisons"]) >= 3
