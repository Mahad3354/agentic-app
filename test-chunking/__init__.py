"""Split page text into small overlapping chunks with page metadata."""

from .chunker import MAX_CHARS, MIN_CHARS, OVERLAP, split_text
from .metadata import chunk_page, chunk_pages

__all__ = ["split_text", "chunk_page", "chunk_pages", "MIN_CHARS", "MAX_CHARS", "OVERLAP"]
