"""Word-based overlapping text chunker for document ingestion."""

from __future__ import annotations

from app.config import CHUNK_OVERLAP_WORDS, CHUNK_WORDS


def chunk_text(
    text: str,
    chunk_words: int = CHUNK_WORDS,
    overlap_words: int = CHUNK_OVERLAP_WORDS,
) -> list[str]:
    """Split text into overlapping word chunks matching the original C++ logic."""
    words = text.split()
    if not words:
        return []
    if chunk_words <= 0:
        raise ValueError("chunk_words must be positive")
    if overlap_words < 0 or overlap_words >= chunk_words:
        raise ValueError("overlap_words must be >= 0 and < chunk_words")

    if len(words) <= chunk_words:
        return [text.strip()]

    chunks: list[str] = []
    step = chunk_words - overlap_words
    for start in range(0, len(words), step):
        end = min(start + chunk_words, len(words))
        chunks.append(" ".join(words[start:end]))
        if end == len(words):
            break
    return chunks
