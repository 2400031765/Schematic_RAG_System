"""
Utility Helpers Module
=======================
Text cleaning, preprocessing, and general utility functions
used across the semantic RAG pipeline.
"""

import re
from typing import List


def clean_text(text: str) -> str:
    """
    Clean and normalize raw text for embedding generation.

    Operations:
        - Strip leading/trailing whitespace
        - Collapse multiple whitespace into single spaces
        - Remove control characters (except newlines)
        - Normalize unicode

    Args:
        text: Raw input text to clean.

    Returns:
        Cleaned and normalized text string.
    """
    # Remove control characters except newlines and tabs
    text = re.sub(r'[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]', '', text)

    # Collapse multiple whitespace (spaces, tabs) into single space
    text = re.sub(r'[ \t]+', ' ', text)

    # Collapse multiple newlines into double newline (paragraph break)
    text = re.sub(r'\n{3,}', '\n\n', text)

    # Strip leading/trailing whitespace
    text = text.strip()

    return text


def chunk_text(
    text: str,
    chunk_size: int = 300,
    chunk_overlap: int = 50
) -> List[str]:
    """
    Split text into overlapping chunks using a sliding window approach.

    This method preserves semantic coherence by:
    1. Splitting on sentence boundaries when possible
    2. Using character-level overlap to maintain context across chunks

    Args:
        text: The input text to split into chunks.
        chunk_size: Maximum number of characters per chunk.
        chunk_overlap: Number of overlapping characters between adjacent chunks.

    Returns:
        List of text chunks with specified overlap.

    Raises:
        ValueError: If chunk_size <= 0 or chunk_overlap >= chunk_size.
    """
    if chunk_size <= 0:
        raise ValueError("chunk_size must be a positive integer.")
    if chunk_overlap >= chunk_size:
        raise ValueError("chunk_overlap must be less than chunk_size.")
    if not text or not text.strip():
        return []

    chunks: List[str] = []
    start = 0
    text_length = len(text)

    while start < text_length:
        end = start + chunk_size

        # If we're not at the end of the text, try to break at a sentence boundary
        if end < text_length:
            # Look for sentence-ending punctuation near the end of the chunk
            search_region = text[max(start, end - 80):end]
            last_period = search_region.rfind('. ')
            last_question = search_region.rfind('? ')
            last_exclaim = search_region.rfind('! ')

            # Find the best break point
            best_break = max(last_period, last_question, last_exclaim)

            if best_break != -1:
                # Adjust end to break at sentence boundary
                end = max(start, end - 80) + best_break + 2

        # Extract the chunk and clean it
        chunk = text[start:end].strip()

        if chunk:
            chunks.append(chunk)

        # Move start forward by (chunk_end - overlap)
        step = max(1, (end - start) - chunk_overlap)
        start += step

    return chunks


def format_results_table(results: List[dict]) -> str:
    """
    Format retrieval results as a readable text table.

    Args:
        results: List of result dictionaries with keys:
                 'rank', 'chunk', 'score', 'chunk_id'.

    Returns:
        Formatted string table of results.
    """
    if not results:
        return "No results found."

    header = f"{'Rank':<6}{'Score':<10}{'Chunk ID':<12}{'Content (truncated)'}"
    separator = "-" * 80
    rows = []

    for r in results:
        content_preview = r.get("chunk", "")[:60].replace("\n", " ") + "..."
        row = f"{r.get('rank', '-'):<6}{r.get('score', 0.0):<10.4f}{r.get('chunk_id', '-'):<12}{content_preview}"
        rows.append(row)

    return f"\n{header}\n{separator}\n" + "\n".join(rows) + f"\n{separator}\n"
