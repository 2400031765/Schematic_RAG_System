"""
Mock Vertex AI Models
======================
Local mock implementations of Vertex AI SDK classes:
- TextEmbeddingModel: Mocks vertexai.language_models.TextEmbeddingModel
- GenerativeModel: Mocks vertexai.generative_models.GenerativeModel

These mocks use local sentence-transformers for embeddings and a
rule-based query expansion for the generative model.
"""

from typing import List, Dict, Optional
from dataclasses import dataclass


@dataclass
class MockEmbeddingValue:
    """Mimics the Vertex AI TextEmbedding response object."""
    values: List[float]


class MockTextEmbeddingModel:
    """
    Mocks vertexai.language_models.TextEmbeddingModel.

    Instead of calling the Vertex AI API, this class uses the local
    sentence-transformers model to generate embeddings, providing
    an identical interface for testing and development.
    """

    def __init__(self, model_name: str = "textembedding-gecko@003"):
        """
        Initialize the mock embedding model.

        Args:
            model_name: The Vertex AI model name (for interface compatibility).
        """
        self.model_name = model_name
        self._engine = None

    @property
    def engine(self):
        """Lazy-load the local embedding engine."""
        if self._engine is None:
            from app.embeddings.engine import EmbeddingEngine
            self._engine = EmbeddingEngine()
        return self._engine

    @classmethod
    def from_pretrained(cls, model_name: str) -> "MockTextEmbeddingModel":
        """
        Factory method matching Vertex AI SDK interface.

        Args:
            model_name: Vertex AI model name.

        Returns:
            MockTextEmbeddingModel instance.
        """
        return cls(model_name=model_name)

    def get_embeddings(self, texts: List[str]) -> List[MockEmbeddingValue]:
        """
        Generate embeddings matching the Vertex AI SDK response format.

        Args:
            texts: List of texts to embed.

        Returns:
            List of MockEmbeddingValue objects with .values attribute.
        """
        embeddings = self.engine.embed_batch(texts)
        return [
            MockEmbeddingValue(values=emb.tolist())
            for emb in embeddings
        ]


# ---------------------------------------------------------------
# Query Expansion Mappings
# ---------------------------------------------------------------

QUERY_EXPANSION_MAP: Dict[str, str] = {
    "How does the system handle peak load?": (
        "How does the distributed system scale during high traffic periods "
        "using horizontal autoscaling, load balancing algorithms, and "
        "container orchestration to handle peak load and maintain availability?"
    ),
    "What is the best way to store embeddings?": (
        "What are the optimal strategies for storing high-dimensional vector "
        "embeddings using specialized vector databases like FAISS, Pinecone, "
        "or Milvus with approximate nearest neighbor indexing for fast retrieval?"
    ),
    "How to improve search relevance?": (
        "How to improve semantic search relevance in retrieval-augmented "
        "generation systems using query expansion, embedding quality "
        "optimization, chunking strategies, and reranking techniques?"
    ),
    "How to monitor distributed systems?": (
        "How to implement comprehensive observability and monitoring for "
        "distributed microservices systems using metrics collection with "
        "Prometheus, structured logging, distributed tracing with Jaeger, "
        "and anomaly detection with alerting?"
    ),
    "How does caching improve performance?": (
        "How do multi-level caching strategies including CDN caching, "
        "application-level caching with Redis or Memcached, and database "
        "query caching improve latency and performance in distributed "
        "systems with proper cache invalidation?"
    ),
}


@dataclass
class MockGenerationResponse:
    """Mimics the Vertex AI GenerateContentResponse."""
    text: str


class MockGenerativeModel:
    """
    Mocks vertexai.generative_models.GenerativeModel.

    Uses a deterministic keyword-based query expansion strategy
    instead of calling the Gemini API. This ensures reproducible
    benchmarking results.
    """

    def __init__(self, model_name: str = "gemini-1.5-pro"):
        self.model_name = model_name

    def generate_content(self, prompt: str) -> MockGenerationResponse:
        """
        Expand a user query into a more detailed, embedding-friendly query.

        Uses exact match first, then falls back to keyword-based expansion.

        Args:
            prompt: The original user query (or prompt containing the query).

        Returns:
            MockGenerationResponse with the expanded query text.
        """
        # Extract query from prompt if wrapped in instruction format
        query = self._extract_query(prompt)

        # Try exact match
        if query in QUERY_EXPANSION_MAP:
            return MockGenerationResponse(text=QUERY_EXPANSION_MAP[query])

        # Keyword-based expansion fallback
        expanded = self._keyword_expand(query)
        return MockGenerationResponse(text=expanded)

    def _extract_query(self, prompt: str) -> str:
        """Extract the actual query from a formatted prompt."""
        if "Query:" in prompt:
            parts = prompt.split("Query:")
            return parts[-1].strip().strip('"').strip("'")
        return prompt.strip()

    def _keyword_expand(self, query: str) -> str:
        """
        Expand query using keyword detection.

        Adds relevant technical context based on keywords found in the query.
        """
        query_lower = query.lower()
        expansions = []

        keyword_map = {
            "load": "horizontal autoscaling, load balancing, traffic distribution",
            "scale": "horizontal and vertical scaling, container orchestration",
            "cache": "Redis, Memcached, CDN caching, cache invalidation strategies",
            "embed": "vector embeddings, sentence-transformers, FAISS indexing",
            "search": "semantic similarity search, approximate nearest neighbor",
            "monitor": "metrics, distributed tracing, logging, observability",
            "deploy": "CI/CD pipelines, container deployment, Kubernetes",
            "database": "sharding, replication, consistency models",
            "api": "API gateway, rate limiting, authentication, routing",
            "retriev": "RAG pipeline, vector search, embedding-based retrieval",
        }

        for keyword, expansion in keyword_map.items():
            if keyword in query_lower:
                expansions.append(expansion)

        if expansions:
            return f"{query} including aspects of {', '.join(expansions)}"
        return query
