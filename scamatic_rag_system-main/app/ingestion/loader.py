"""
Document Ingestion & Loading Module
=====================================
Handles loading documents from TXT and Markdown files,
preprocessing them, and splitting into chunks for embedding.
"""

import os
from pathlib import Path
from typing import List, Dict, Optional
from dataclasses import dataclass, field

from app.utils.helpers import clean_text, chunk_text
from app.config.settings import settings


@dataclass
class Document:
    """
    Represents a loaded document with its metadata.

    Attributes:
        content: The raw text content of the document.
        source: The file path or identifier of the source.
        doc_id: Unique identifier for the document.
    """
    content: str
    source: str
    doc_id: str


@dataclass
class TextChunk:
    """
    Represents a text chunk derived from a document.

    Attributes:
        text: The chunk text content.
        chunk_id: Unique identifier for the chunk.
        doc_id: Parent document identifier.
        source: Source file path.
        chunk_index: Index of this chunk within the document.
    """
    text: str
    chunk_id: str
    doc_id: str
    source: str
    chunk_index: int


class DocumentLoader:
    """
    Loads and processes documents from the data directory.

    Supports TXT and Markdown file formats. Documents are cleaned,
    split into chunks with configurable size and overlap, and returned
    as structured TextChunk objects.
    """

    SUPPORTED_EXTENSIONS = {".txt", ".md", ".markdown"}

    def __init__(
        self,
        data_dir: Optional[str] = None,
        chunk_size: Optional[int] = None,
        chunk_overlap: Optional[int] = None,
    ):
        """
        Initialize the DocumentLoader.

        Args:
            data_dir: Path to the directory containing documents.
            chunk_size: Maximum characters per chunk.
            chunk_overlap: Overlapping characters between chunks.
        """
        self.data_dir = Path(data_dir or settings.data_dir)
        self.chunk_size = chunk_size or settings.chunk_size
        self.chunk_overlap = chunk_overlap or settings.chunk_overlap
        self.documents: List[Document] = []
        self.chunks: List[TextChunk] = []

    def load_documents(self, data_dir: Optional[str] = None) -> List[Document]:
        """
        Load all supported documents from the data directory.

        Args:
            data_dir: Optional override for the data directory path.

        Returns:
            List of Document objects loaded from disk.

        Raises:
            FileNotFoundError: If the data directory does not exist.
        """
        target_dir = Path(data_dir) if data_dir else self.data_dir

        if not target_dir.exists():
            raise FileNotFoundError(
                f"Data directory not found: {target_dir.resolve()}"
            )

        self.documents = []
        doc_counter = 0

        for file_path in sorted(target_dir.iterdir()):
            if file_path.suffix.lower() in self.SUPPORTED_EXTENSIONS:
                content = file_path.read_text(encoding="utf-8")
                cleaned = clean_text(content)

                if cleaned:
                    doc = Document(
                        content=cleaned,
                        source=str(file_path),
                        doc_id=f"doc_{doc_counter:03d}",
                    )
                    self.documents.append(doc)
                    doc_counter += 1

        return self.documents

    def load_text(self, text: str, source: str = "inline") -> List[Document]:
        """
        Load text directly as a document (useful for testing).

        Args:
            text: Raw text content.
            source: Identifier for the text source.

        Returns:
            List containing the single loaded Document.
        """
        cleaned = clean_text(text)
        doc = Document(
            content=cleaned,
            source=source,
            doc_id=f"doc_{len(self.documents):03d}",
        )
        self.documents.append(doc)
        return [doc]

    def create_chunks(self) -> List[TextChunk]:
        """
        Split all loaded documents into overlapping text chunks.

        Returns:
            List of TextChunk objects derived from all documents.
        """
        self.chunks = []

        for doc in self.documents:
            raw_chunks = chunk_text(
                text=doc.content,
                chunk_size=self.chunk_size,
                chunk_overlap=self.chunk_overlap,
            )

            for idx, chunk_text_content in enumerate(raw_chunks):
                chunk = TextChunk(
                    text=chunk_text_content,
                    chunk_id=f"{doc.doc_id}_chunk_{idx:03d}",
                    doc_id=doc.doc_id,
                    source=doc.source,
                    chunk_index=idx,
                )
                self.chunks.append(chunk)

        return self.chunks

    def ingest(self, data_dir: Optional[str] = None) -> List[TextChunk]:
        """
        Full ingestion pipeline: load documents → create chunks.

        Args:
            data_dir: Optional override for the data directory path.

        Returns:
            List of TextChunk objects ready for embedding.
        """
        self.load_documents(data_dir)
        return self.create_chunks()

    def get_chunk_texts(self) -> List[str]:
        """
        Extract plain text from all chunks.

        Returns:
            List of chunk text strings.
        """
        return [chunk.text for chunk in self.chunks]

    def get_chunk_metadata(self) -> List[Dict[str, str]]:
        """
        Extract metadata for all chunks.

        Returns:
            List of metadata dictionaries for each chunk.
        """
        return [
            {
                "chunk_id": chunk.chunk_id,
                "doc_id": chunk.doc_id,
                "source": chunk.source,
                "chunk_index": chunk.chunk_index,
            }
            for chunk in self.chunks
        ]
