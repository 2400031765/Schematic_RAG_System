"""
Tests for Retrieval Engine
============================
Verifies the full RAG pipeline: ingestion, Strategy A, Strategy B, and benchmarking.
"""

import pytest
from pathlib import Path
from app.retrieval.engine import RetrievalEngine


@pytest.fixture(scope="module")
def initialized_engine():
    """Create and initialize engine with test data."""
    engine = RetrievalEngine()
    data_dir = str(Path(__file__).resolve().parent.parent / "data")
    engine.ingest_documents(data_dir)
    return engine


class TestRetrievalEngine:
    """Test suite for the RetrievalEngine orchestration class."""

    def test_ingestion(self, initialized_engine):
        """Test that documents are ingested successfully."""
        assert initialized_engine.is_initialized
        assert initialized_engine.vector_store.get_total_vectors() > 0

    def test_raw_search_returns_results(self, initialized_engine):
        """Test Strategy A returns results."""
        result = initialized_engine.raw_search("vector embeddings", top_k=3)
        assert result["strategy"] == "Strategy A: Raw Vector Search"
        assert len(result["results"]) == 3
        assert result["latency_ms"] > 0

    def test_raw_search_has_scores(self, initialized_engine):
        """Test Strategy A results have similarity scores."""
        result = initialized_engine.raw_search("load balancing", top_k=2)
        for r in result["results"]:
            assert "score" in r
            assert r["score"] > 0

    def test_enhanced_search_returns_results(self, initialized_engine):
        """Test Strategy B returns results with expanded query."""
        result = initialized_engine.enhanced_search(
            "How does the system handle peak load?", top_k=3
        )
        assert result["strategy"] == "Strategy B: AI-Enhanced Retrieval"
        assert result["expanded_query"] is not None
        assert len(result["results"]) == 3

    def test_enhanced_search_expands_query(self, initialized_engine):
        """Test that Strategy B actually expands the query."""
        result = initialized_engine.enhanced_search(
            "How does the system handle peak load?"
        )
        assert result["expanded_query"] != result["query"]
        assert len(result["expanded_query"]) > len(result["query"])

    def test_benchmark_runs(self, initialized_engine):
        """Test that benchmark runs with default queries."""
        results = initialized_engine.benchmark()
        assert len(results) >= 3
        for r in results:
            assert "strategy_a" in r
            assert "strategy_b" in r

    def test_results_are_ranked(self, initialized_engine):
        """Test results are properly ranked by score."""
        result = initialized_engine.raw_search("database sharding", top_k=3)
        scores = [r["score"] for r in result["results"]]
        assert scores == sorted(scores, reverse=True)


class TestQueryExpansionMock:
    """Test mock query expansion behavior."""

    def test_known_query_expansion(self, initialized_engine):
        """Test expansion of a known query."""
        result = initialized_engine.enhanced_search(
            "How does the system handle peak load?"
        )
        expanded = result["expanded_query"]
        assert "autoscaling" in expanded.lower() or "scaling" in expanded.lower()

    def test_keyword_fallback_expansion(self, initialized_engine):
        """Test keyword-based expansion for unknown queries."""
        result = initialized_engine.enhanced_search(
            "How to deploy the application?"
        )
        assert result["expanded_query"] is not None
