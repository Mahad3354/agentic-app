"""SUBTASK 2 - Query vectorisation and top-K similarity retrieval.

retrieve(question):
  1. embed the question: ONE embedding call (task type RETRIEVAL_QUERY)
  2. search the FAISS index for the K=3 nearest chunks
  3. return them with chunk_id, page_number, text and similarity_score

similarity_score is cosine similarity, rounded to 4 decimals: 1.0 = same
direction, 0 = unrelated. Results are sorted best first; ties keep index order.
Time spent embedding and searching is measured and logged for every query.
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field
from typing import Callable, Sequence

from .store import VectorStore, VectorStoreError

logger = logging.getLogger("vector_retrieval")

TOP_K = 3
QueryEmbedder = Callable[[str], Sequence[float]]  # question -> vector (one API call)


class RetrievalError(Exception):
    """A search could not be completed. `str(exc)` is user-readable."""


@dataclass
class RetrievalResult:
    question: str
    chunks: list[dict] = field(default_factory=list)  # rank, chunk_id, page_number, text, similarity_score
    embed_ms: float = 0.0  # time for the query embedding call
    search_ms: float = 0.0  # time for the local FAISS search
    total_ms: float = 0.0

    @property
    def pages(self) -> list[int]:
        return [c["page_number"] for c in self.chunks]


class Retriever:
    def __init__(self, store: VectorStore, embed_query: QueryEmbedder, k: int = TOP_K):
        if k < 1:
            raise ValueError("k must be at least 1")
        self.store, self.embed_query, self.k = store, embed_query, k

    def retrieve(self, question: str, k: int | None = None) -> RetrievalResult:
        question = (question or "").strip()
        if not question:
            raise RetrievalError("Please type a question")
        k = k or self.k

        start = time.perf_counter()
        vector = self.embed_query(question)  # the only network call
        embedded = time.perf_counter()
        try:
            hits = self.store.search(vector, k=k)
        except VectorStoreError as exc:
            raise RetrievalError(str(exc)) from None
        done = time.perf_counter()

        result = RetrievalResult(
            question=question,
            chunks=[
                {
                    "rank": rank,
                    "chunk_id": chunk["chunk_id"],
                    "page_number": chunk["page_number"],
                    "text": chunk["text"],
                    "similarity_score": round(score, 4),
                }
                for rank, (chunk, score) in enumerate(hits, start=1)
            ],
            embed_ms=(embedded - start) * 1000,
            search_ms=(done - embedded) * 1000,
            total_ms=(done - start) * 1000,
        )
        logger.info(
            "retrieve: top-%d pages=%s embed=%.1fms search=%.2fms total=%.1fms",
            k, result.pages, result.embed_ms, result.search_ms, result.total_ms,
        )
        return result


def gemini_query_embedder(settings=None) -> QueryEmbedder:
    """Question -> vector using Story 3's Gemini client (with its 3-retry logic).

    Needs the gemini_embeddings package from Story 3 (present once combined).
    """
    try:
        from gemini_embeddings import GeminiClient, load_settings
        from gemini_embeddings.embedder import EmbeddingError, call_with_retry
    except ImportError:
        raise RetrievalError(
            "gemini_embeddings (Story 3) is not installed. Copy it into this repository."
        ) from None

    settings = settings or load_settings()
    client = GeminiClient(settings)

    def embed(question: str) -> list[float]:
        try:
            vectors, _ = call_with_retry(client.embed, [question], task_type="RETRIEVAL_QUERY")
        except EmbeddingError as exc:
            raise RetrievalError(str(exc)) from None
        return vectors[0]

    return embed
