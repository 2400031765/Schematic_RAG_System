"""
FAISS Vector Store Module
==========================
Manages FAISS index for vector storage, search, and persistence.
Uses IndexFlatIP (Inner Product) on L2-normalized vectors for cosine similarity.
"""

import json
import os
from pathlib import Path
from typing import List, Dict, Optional

import faiss
import numpy as np

from app.config.settings import settings


class FAISSVectorStore:
    """FAISS-based vector store for semantic search."""

    def __init__(self, dimension: Optional[int] = None):
        self.dimension = dimension or settings.embedding_dimension
        self.index: faiss.IndexFlatIP = faiss.IndexFlatIP(self.dimension)
        self.metadata: List[Dict] = []
        self.chunk_texts: List[str] = []

    def insert(self, vectors: np.ndarray, texts: List[str],
               metadata: Optional[List[Dict]] = None) -> int:
        """Insert vectors with texts/metadata into the index."""
        if vectors.ndim == 1:
            vectors = vectors.reshape(1, -1)
        if vectors.shape[1] != self.dimension:
            raise ValueError(f"Dimension mismatch: expected {self.dimension}, got {vectors.shape[1]}")
        if len(texts) != vectors.shape[0]:
            raise ValueError(f"Texts count ({len(texts)}) != vectors count ({vectors.shape[0]})")

        vectors = vectors.astype(np.float32)
        self.index.add(vectors)
        self.chunk_texts.extend(texts)

        if metadata:
            self.metadata.extend(metadata)
        else:
            start_id = len(self.metadata)
            for i in range(vectors.shape[0]):
                self.metadata.append({"id": start_id + i})

        return self.index.ntotal

    def search(self, query_vector: np.ndarray, top_k: Optional[int] = None) -> List[Dict]:
        """Search for top-K most similar vectors."""
        top_k = top_k or settings.top_k
        if self.index.ntotal == 0:
            return []
        if query_vector.ndim == 1:
            query_vector = query_vector.reshape(1, -1)

        query_vector = query_vector.astype(np.float32)
        actual_k = min(top_k, self.index.ntotal)
        scores, indices = self.index.search(query_vector, actual_k)

        results = []
        for rank, (idx, score) in enumerate(zip(indices[0], scores[0]), start=1):
            if idx == -1:
                continue
            results.append({
                "rank": rank,
                "chunk": self.chunk_texts[idx],
                "score": float(score),
                "chunk_id": self.metadata[idx].get("chunk_id", f"chunk_{idx}"),
                "metadata": self.metadata[idx],
            })
        return results

    def save(self, index_path: Optional[str] = None, metadata_path: Optional[str] = None) -> None:
        """Persist FAISS index and metadata to disk."""
        index_path = index_path or settings.faiss_index_path
        metadata_path = metadata_path or settings.faiss_metadata_path
        Path(index_path).parent.mkdir(parents=True, exist_ok=True)
        Path(metadata_path).parent.mkdir(parents=True, exist_ok=True)
        faiss.write_index(self.index, index_path)
        with open(metadata_path, "w", encoding="utf-8") as f:
            json.dump({"metadata": self.metadata, "chunk_texts": self.chunk_texts, "dimension": self.dimension}, f, indent=2, ensure_ascii=False)

    def load(self, index_path: Optional[str] = None, metadata_path: Optional[str] = None) -> None:
        """Load FAISS index and metadata from disk."""
        index_path = index_path or settings.faiss_index_path
        metadata_path = metadata_path or settings.faiss_metadata_path
        if not os.path.exists(index_path):
            raise FileNotFoundError(f"FAISS index not found: {index_path}")
        if not os.path.exists(metadata_path):
            raise FileNotFoundError(f"Metadata not found: {metadata_path}")
        self.index = faiss.read_index(index_path)
        with open(metadata_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        self.metadata = data["metadata"]
        self.chunk_texts = data["chunk_texts"]
        self.dimension = data["dimension"]

    def get_total_vectors(self) -> int:
        """Return total indexed vectors."""
        return self.index.ntotal

    def clear(self) -> None:
        """Reset the vector store."""
        self.index = faiss.IndexFlatIP(self.dimension)
        self.metadata = []
        self.chunk_texts = []
