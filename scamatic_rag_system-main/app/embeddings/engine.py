"""
Embedding Engine Module
========================
Generates dense vector embeddings from text using sentence-transformers.
Uses the all-MiniLM-L6-v2 model by default (384-dimensional vectors).

Design Decision:
    We use cosine similarity (via normalized vectors + inner product in FAISS)
    because it measures the angle between vectors, capturing semantic similarity
    regardless of vector magnitude. This is superior to Euclidean distance for
    text embeddings because sentence length variation causes magnitude differences
    that don't reflect semantic differences.
"""

import numpy as np
from typing import List, Optional, Union
from sentence_transformers import SentenceTransformer

from app.config.settings import settings


class EmbeddingEngine:
    """
    Generates and manages text embeddings using sentence-transformers.

    This engine wraps the HuggingFace sentence-transformers library to provide:
    - Single text embedding
    - Batch embedding generation
    - L2 normalization for cosine similarity via inner product

    Attributes:
        model_name: The HuggingFace model identifier.
        dimension: The dimensionality of output embeddings.
        model: The loaded SentenceTransformer model instance.
    """

    def __init__(
        self,
        model_name: Optional[str] = None,
        dimension: Optional[int] = None,
    ):
        """
        Initialize the EmbeddingEngine.

        Args:
            model_name: HuggingFace model name (default: from settings).
            dimension: Expected embedding dimension (default: from settings).
        """
        self.model_name = model_name or settings.embedding_model_name
        self.dimension = dimension or settings.embedding_dimension
        self._model: Optional[SentenceTransformer] = None

    @property
    def model(self) -> SentenceTransformer:
        """
        Lazy-load the SentenceTransformer model.

        Returns:
            Loaded SentenceTransformer model instance.
        """
        if self._model is None:
            self._model = SentenceTransformer(self.model_name)
        return self._model

    def embed_text(self, text: str) -> np.ndarray:
        """
        Generate a normalized embedding for a single text string.

        Args:
            text: The input text to embed.

        Returns:
            1D numpy array of shape (dimension,) with L2-normalized embedding.
        """
        embedding = self.model.encode(
            text,
            convert_to_numpy=True,
            normalize_embeddings=True,
        )
        return embedding.astype(np.float32)

    def embed_batch(self, texts: List[str], batch_size: int = 32) -> np.ndarray:
        """
        Generate normalized embeddings for a batch of texts.

        Args:
            texts: List of input texts to embed.
            batch_size: Number of texts to process in each batch.

        Returns:
            2D numpy array of shape (num_texts, dimension) with
            L2-normalized embeddings.
        """
        if not texts:
            return np.empty((0, self.dimension), dtype=np.float32)

        embeddings = self.model.encode(
            texts,
            batch_size=batch_size,
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        return embeddings.astype(np.float32)

    @staticmethod
    def normalize(vectors: np.ndarray) -> np.ndarray:
        """
        L2-normalize vectors for cosine similarity via inner product.

        When vectors are L2-normalized, the inner product equals cosine similarity:
            cos(a, b) = (a · b) / (||a|| * ||b||)
        If ||a|| = ||b|| = 1, then cos(a, b) = a · b

        Args:
            vectors: Array of vectors to normalize.

        Returns:
            L2-normalized vectors.
        """
        if vectors.ndim == 1:
            vectors = vectors.reshape(1, -1)

        norms = np.linalg.norm(vectors, axis=1, keepdims=True)
        # Avoid division by zero
        norms = np.maximum(norms, 1e-10)
        return (vectors / norms).astype(np.float32)

    def get_dimension(self) -> int:
        """
        Return the embedding dimension.

        Returns:
            Integer dimension of the embedding vectors.
        """
        return self.dimension
