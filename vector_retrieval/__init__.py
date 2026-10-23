"""Local FAISS vector index and top-3 similarity retrieval for embedded chunks."""

import logging

from .retriever import RetrievalError, RetrievalResult, Retriever, gemini_query_embedder
from .store import VectorStore, VectorStoreError, index_dir, load_or_build

# Library best practice: stay silent unless the host app configures logging.
logging.getLogger("vector_retrieval").addHandler(logging.NullHandler())

__all__ = [
    "VectorStore",
    "VectorStoreError",
    "load_or_build",
    "index_dir",
    "Retriever",
    "RetrievalResult",
    "RetrievalError",
    "gemini_query_embedder",
]
