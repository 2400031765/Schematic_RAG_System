"""
Retrieval Engine — Orchestration Module
=========================================
Central orchestration class that manages the full RAG pipeline:
- Document ingestion
- Embedding generation
- Vector storage
- Strategy A: Raw Vector Search
- Strategy B: AI-Enhanced Retrieval (Mock Query Expansion)
- Benchmarking
"""

import time
from typing import List, Dict, Optional
from pathlib import Path

import numpy as np

from app.config.settings import settings
from app.ingestion.loader import DocumentLoader, TextChunk
from app.embeddings.engine import EmbeddingEngine
from app.vectorstore.faiss_store import FAISSVectorStore
from app.mocks.vertex_mocks import MockGenerativeModel, MockTextEmbeddingModel


class RetrievalEngine:
    """
    Orchestrates the entire semantic RAG pipeline.

    Provides unified interface for:
    - ingest_documents(): Load, chunk, embed, and index documents
    - raw_search(): Strategy A — direct embedding search
    - enhanced_search(): Strategy B — query expansion + search
    - benchmark(): Compare strategies across multiple queries
    """

    def __init__(self):
        self.loader = DocumentLoader()
        self.embedding_engine = EmbeddingEngine()
        self.vector_store = FAISSVectorStore()
        self.mock_generative_model = MockGenerativeModel()
        self.mock_embedding_model = MockTextEmbeddingModel()
        self._is_initialized = False
        self._chunks: List[TextChunk] = []

    def ingest_documents(self, data_dir: Optional[str] = None) -> Dict:
        """
        Full ingestion pipeline: load → chunk → embed → index.

        Args:
            data_dir: Optional path to document directory.

        Returns:
            Dictionary with ingestion statistics.
        """
        # Step 1: Load and chunk documents
        self._chunks = self.loader.ingest(data_dir)
        chunk_texts = self.loader.get_chunk_texts()
        chunk_metadata = self.loader.get_chunk_metadata()

        # Step 2: Generate embeddings
        embeddings = self.generate_embeddings(chunk_texts)

        # Step 3: Store in FAISS
        self.store_vectors(embeddings, chunk_texts, chunk_metadata)
        self._is_initialized = True

        return {
            "documents_loaded": len(self.loader.documents),
            "chunks_created": len(self._chunks),
            "vectors_indexed": self.vector_store.get_total_vectors(),
            "embedding_dimension": self.embedding_engine.get_dimension(),
        }

    def generate_embeddings(self, texts: List[str]) -> np.ndarray:
        """
        Generate normalized embeddings for a list of texts.

        Args:
            texts: List of text strings to embed.

        Returns:
            2D numpy array of embeddings.
        """
        return self.embedding_engine.embed_batch(texts)

    def store_vectors(self, vectors: np.ndarray, texts: List[str],
                      metadata: Optional[List[Dict]] = None) -> int:
        """
        Store vectors in the FAISS index.

        Args:
            vectors: Embedding vectors to store.
            texts: Associated text content.
            metadata: Optional metadata for each vector.

        Returns:
            Total vectors in the index.
        """
        return self.vector_store.insert(vectors, texts, metadata)

    def raw_search(self, query: str, top_k: Optional[int] = None) -> Dict:
        """
        Strategy A — Raw Vector Search.

        Flow: Query → Embed → FAISS Search → Top-K Results

        Args:
            query: The user's search query.
            top_k: Number of results to return.

        Returns:
            Dictionary with query, results, and latency.
        """
        start_time = time.time()

        # Embed the query directly
        query_embedding = self.embedding_engine.embed_text(query)

        # Search FAISS
        results = self.vector_store.search(query_embedding, top_k)

        latency = time.time() - start_time

        return {
            "strategy": "Strategy A: Raw Vector Search",
            "query": query,
            "expanded_query": None,
            "results": results,
            "latency_ms": round(latency * 1000, 2),
            "top_k": top_k or settings.top_k,
        }

    def enhanced_search(self, query: str, top_k: Optional[int] = None) -> Dict:
        """
        Strategy B — AI-Enhanced Retrieval (Mock Query Expansion).

        Flow: Query → MockGenerativeModel.expand → Embed → FAISS Search → Top-K

        Args:
            query: The user's search query.
            top_k: Number of results to return.

        Returns:
            Dictionary with original query, expanded query, results, and latency.
        """
        start_time = time.time()

        # Step 1: Expand the query using mock generative model
        expansion_prompt = (
            f"Rewrite the following query to be more detailed and specific "
            f"for semantic search. Add relevant technical terms.\n\n"
            f"Query: \"{query}\""
        )
        expansion_response = self.mock_generative_model.generate_content(
            expansion_prompt
        )
        expanded_query = expansion_response.text

        # Step 2: Embed the expanded query
        query_embedding = self.embedding_engine.embed_text(expanded_query)

        # Step 3: Search FAISS
        results = self.vector_store.search(query_embedding, top_k)

        latency = time.time() - start_time

        return {
            "strategy": "Strategy B: AI-Enhanced Retrieval",
            "query": query,
            "expanded_query": expanded_query,
            "results": results,
            "latency_ms": round(latency * 1000, 2),
            "top_k": top_k or settings.top_k,
        }

    def benchmark(self, queries: Optional[List[str]] = None,
                  top_k: Optional[int] = None) -> List[Dict]:
        """
        Run benchmark comparing Strategy A vs Strategy B.

        Args:
            queries: List of test queries. Uses defaults if not provided.
            top_k: Number of results per query.

        Returns:
            List of benchmark result dictionaries.
        """
        if queries is None:
            queries = [
                "How does the system handle peak load?",
                "What is the best way to store embeddings?",
                "How to monitor distributed systems?",
            ]

        benchmark_results = []
        for query in queries:
            result_a = self.raw_search(query, top_k)
            result_b = self.enhanced_search(query, top_k)
            benchmark_results.append({
                "query": query,
                "strategy_a": result_a,
                "strategy_b": result_b,
            })

        return benchmark_results

    @property
    def is_initialized(self) -> bool:
        """Check if the engine has been initialized with documents."""
        return self._is_initialized
