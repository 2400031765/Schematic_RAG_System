"""
Tests for FAISS Vector Store
==============================
Verifies insert, search, save/load, and error handling.
"""

import os
import tempfile
import numpy as np
import pytest
from app.vectorstore.faiss_store import FAISSVectorStore


@pytest.fixture
def store():
    """Create a fresh FAISS vector store for each test."""
    return FAISSVectorStore(dimension=384)


@pytest.fixture
def populated_store():
    """Create a store with sample data."""
    store = FAISSVectorStore(dimension=4)
    vectors = np.array([
        [1.0, 0.0, 0.0, 0.0],
        [0.0, 1.0, 0.0, 0.0],
        [0.7071, 0.7071, 0.0, 0.0],
    ], dtype=np.float32)
    # Normalize
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    vectors = vectors / norms
    texts = ["chunk about AI", "chunk about databases", "chunk about AI and databases"]
    metadata = [
        {"chunk_id": "c_001"}, {"chunk_id": "c_002"}, {"chunk_id": "c_003"}
    ]
    store.insert(vectors, texts, metadata)
    return store, vectors


class TestFAISSVectorStore:
    """Test suite for FAISSVectorStore."""

    def test_insert_vectors(self, store):
        """Test inserting vectors increases total count."""
        vectors = np.random.randn(5, 384).astype(np.float32)
        norms = np.linalg.norm(vectors, axis=1, keepdims=True)
        vectors = vectors / norms
        texts = [f"text_{i}" for i in range(5)]
        total = store.insert(vectors, texts)
        assert total == 5
        assert store.get_total_vectors() == 5

    def test_search_returns_results(self, populated_store):
        """Test search returns correct number of results."""
        store, vectors = populated_store
        query = vectors[0]  # Query with first vector
        results = store.search(query, top_k=2)
        assert len(results) == 2
        assert results[0]["rank"] == 1
        assert results[0]["score"] >= results[1]["score"]

    def test_search_best_match(self, populated_store):
        """Test that searching with a vector returns itself as top match."""
        store, vectors = populated_store
        query = vectors[0]
        results = store.search(query, top_k=1)
        assert results[0]["chunk"] == "chunk about AI"
        assert results[0]["score"] > 0.99  # Near perfect match

    def test_dimension_mismatch_raises(self, store):
        """Test that wrong dimension raises ValueError."""
        wrong_dim = np.random.randn(1, 128).astype(np.float32)
        with pytest.raises(ValueError, match="Dimension mismatch"):
            store.insert(wrong_dim, ["text"])

    def test_texts_count_mismatch_raises(self, store):
        """Test that mismatched texts count raises ValueError."""
        vectors = np.random.randn(2, 384).astype(np.float32)
        with pytest.raises(ValueError, match="Texts count"):
            store.insert(vectors, ["only one text"])

    def test_empty_store_search(self, store):
        """Test searching empty store returns empty list."""
        query = np.random.randn(384).astype(np.float32)
        results = store.search(query)
        assert results == []

    def test_save_and_load(self, populated_store):
        """Test saving and loading the index preserves data."""
        store, _ = populated_store
        with tempfile.TemporaryDirectory() as tmpdir:
            idx_path = os.path.join(tmpdir, "test.bin")
            meta_path = os.path.join(tmpdir, "test.json")
            store.save(idx_path, meta_path)

            new_store = FAISSVectorStore(dimension=4)
            new_store.load(idx_path, meta_path)

            assert new_store.get_total_vectors() == 3
            assert len(new_store.chunk_texts) == 3

    def test_clear(self, populated_store):
        """Test clearing the store removes all data."""
        store, _ = populated_store
        store.clear()
        assert store.get_total_vectors() == 0
        assert len(store.chunk_texts) == 0
