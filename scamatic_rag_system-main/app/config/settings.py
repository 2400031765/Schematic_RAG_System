"""
Configuration Settings Module
==============================
Centralized configuration management using pydantic-settings and dotenv.
All system parameters are loaded from .env file with sensible defaults.
"""

import os
from pathlib import Path
from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    """
    Application settings loaded from environment variables and .env file.

    Attributes:
        embedding_model_name: HuggingFace model identifier for embeddings.
        embedding_dimension: Dimensionality of embedding vectors.
        faiss_index_path: File path to persist the FAISS index.
        faiss_metadata_path: File path to persist chunk metadata.
        chunk_size: Number of characters per text chunk.
        chunk_overlap: Number of overlapping characters between chunks.
        top_k: Number of top results to retrieve.
        api_host: FastAPI server host.
        api_port: FastAPI server port.
        data_dir: Directory containing source documents.
    """

    # Embedding Configuration
    embedding_model_name: str = "all-MiniLM-L6-v2"
    embedding_dimension: int = 384

    # FAISS Configuration
    faiss_index_path: str = "data/faiss_index.bin"
    faiss_metadata_path: str = "data/faiss_metadata.json"

    # Chunking Configuration
    chunk_size: int = 300
    chunk_overlap: int = 50

    # Retrieval Configuration
    top_k: int = 3

    # FastAPI Configuration
    api_host: str = "0.0.0.0"
    api_port: int = 8000

    # Data Configuration
    data_dir: str = "data"

    class Config:
        env_file = ".env"
        env_file_encoding = "utf-8"
        case_sensitive = False


def get_settings() -> Settings:
    """
    Factory function to create and return a Settings instance.
    Ensures the .env file is loaded relative to the project root.

    Returns:
        Settings: Configured application settings.
    """
    # Resolve project root (where main.py lives)
    project_root = Path(__file__).resolve().parent.parent.parent
    env_path = project_root / ".env"

    if env_path.exists():
        return Settings(_env_file=str(env_path))
    return Settings()


# Singleton settings instance
settings = get_settings()
