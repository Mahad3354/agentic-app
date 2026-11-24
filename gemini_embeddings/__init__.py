"""Gemini embeddings for Story 2 chunks: batched, retried, cached on disk."""

import logging

from .cache import EmbeddingCache
from .client import GeminiApiError, GeminiClient, TransientApiError
from .config import ConfigError, Settings, load_settings
from .embedder import EmbeddingError, EmbeddingResult, embed_chunks, embed_document

# Library best practice: stay silent unless the host app configures logging.
logging.getLogger("gemini_embeddings").addHandler(logging.NullHandler())

__all__ = [
    "embed_document",
    "embed_chunks",
    "EmbeddingCache",
    "EmbeddingError",
    "EmbeddingResult",
    "GeminiClient",
    "GeminiApiError",
    "TransientApiError",
    "ConfigError",
    "Settings",
    "load_settings",
]
