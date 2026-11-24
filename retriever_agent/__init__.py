"""Retriever agent: top-3 relevant passages across all indexed documents."""

import logging

from .agent import RetrievalResult, RetrieverAgent, gemini_query_embedder
from .filters import (
    DEFAULT_MIN_SCORE,
    NO_RELEVANT_CONTENT,
    RetrieverError,
    UnknownDocumentError,
    load_min_score,
)

logging.getLogger("retriever_agent").addHandler(logging.NullHandler())

__all__ = [
    "RetrieverAgent",
    "RetrievalResult",
    "gemini_query_embedder",
    "RetrieverError",
    "UnknownDocumentError",
    "NO_RELEVANT_CONTENT",
    "DEFAULT_MIN_SCORE",
    "load_min_score",
]
