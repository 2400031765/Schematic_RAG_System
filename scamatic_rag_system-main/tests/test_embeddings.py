"""
Tests for Embedding Engine
===========================
Verifies embedding generation, normalization, and batch processing.
"""

import numpy as np
import pytest
from app.embeddings.engine import EmbeddingEngine


@pytest.fixture(scope="module")
def engine():
    """Create a shared embedding engine for all tests."""
    return EmbeddingEngine()


class TestEmbeddingEngine:
    """Test suite for the EmbeddingEngine class."""

    def test_single_embedding_shape(self, engine):
        """Test that a single text produces correct embedding shape."""
        embedding = engine.embed_text("Hello world")
        assert embedding.shape == (engine.dimension,)
        assert embedding.dtype == np.float32

    def test_embedding_is_normalized(self, engine):
        """Test that embeddings are L2-normalized (unit vectors)."""
        embedding = engine.embed_text("Test normalization")
        norm = np.linalg.norm(embedding)
        assert abs(norm - 1.0) < 1e-5, f"Expected norm ~1.0, got {norm}"

    def test_batch_embedding_shape(self, engine):
        """Test batch embedding produces correct shape."""
        texts = ["First text", "Second text", "Third text"]
        embeddings = engine.embed_batch(texts)
        assert embeddings.shape == (3, engine.dimension)
        assert embeddings.dtype == np.float32

    def test_batch_embeddings_normalized(self, engine):
        """Test all batch embeddings are L2-normalized."""
        texts = ["Text A", "Text B"]
        embeddings = engine.embed_batch(texts)
        norms = np.linalg.norm(embeddings, axis=1)
        np.testing.assert_allclose(norms, 1.0, atol=1e-5)

    def test_empty_batch(self, engine):
        """Test empty batch returns empty array."""
        embeddings = engine.embed_batch([])
        assert embeddings.shape == (0, engine.dimension)

    def test_semantic_similarity(self, engine):
        """Test that semantically similar texts have higher cosine similarity."""
        emb_a = engine.embed_text("machine learning algorithms")
        emb_b = engine.embed_text("deep learning neural networks")
        emb_c = engine.embed_text("cooking recipes for dinner")

        sim_ab = np.dot(emb_a, emb_b)
        sim_ac = np.dot(emb_a, emb_c)

        assert sim_ab > sim_ac, "Similar texts should have higher similarity"

    def test_normalize_static_method(self, engine):
        """Test the static normalize method."""
        vectors = np.array([[3.0, 4.0]], dtype=np.float32)
        normalized = EmbeddingEngine.normalize(vectors)
        norm = np.linalg.norm(normalized)
        assert abs(norm - 1.0) < 1e-5

    def test_get_dimension(self, engine):
        """Test dimension accessor."""
        assert engine.get_dimension() == 384
