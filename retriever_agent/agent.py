"""SUBTASK 1 - RetrieverAgent: top-3 passages across all indexed documents.

    agent = RetrieverAgent.from_library()                 # data/library + Gemini from .env
    result = agent.retrieve("What is a TCP handshake?")   # all documents
    result = agent.retrieve("...", doc_filter="Computer Networks.pdf")

retrieve(query, doc_filter=None) is the one entry point the orchestrator calls. It:
  1. checks the query, the library and the filter (no API call is spent on bad input)
  2. embeds the query: exactly ONE embedding call (task type RETRIEVAL_QUERY)
  3. scores every chunk in the library (Sprint 2 multi-document FAISS index)
  4. keeps chunks from the filtered document(s) that score >= min_score, best first
  5. returns the top 3, or found=False with "no relevant content found"

Each returned chunk: rank, chunk_id, document_name, doc_id, page_number, text,
similarity_score (cosine, 4 decimals). Timings are measured and logged.
"""

from __future__ import annotations

import logging
import time
from dataclasses import asdict, dataclass, field
from typing import Callable, Optional, Sequence

from .filters import (
    NO_RELEVANT_CONTENT,
    DocFilter,
    RetrieverError,
    apply_threshold,
    load_min_score,
    resolve_doc_filter,
)

logger = logging.getLogger("retriever_agent")

TOP_K = 3
QueryEmbedder = Callable[[str], Sequence[float]]  # question -> vector (one API call)


@dataclass
class RetrievalResult:
    query: str
    found: bool
    chunks: list[dict] = field(default_factory=list)
    message: str = ""  # NO_RELEVANT_CONTENT when found is False
    doc_filter: Optional[list[str]] = None  # document names searched, None = all documents
    min_score: float = 0.0
    best_score: Optional[float] = None  # highest score seen, even if below the threshold
    embed_ms: float = 0.0
    search_ms: float = 0.0
    total_ms: float = 0.0

    @property
    def documents(self) -> list[str]:
        return sorted({c["document_name"] for c in self.chunks})

    @property
    def pages(self) -> list[tuple[str, int]]:
        return [(c["document_name"], c["page_number"]) for c in self.chunks]

    def to_dict(self) -> dict:
        return asdict(self)


class RetrieverAgent:
    def __init__(self, library, embed_query: QueryEmbedder, top_k: int = TOP_K, min_score: Optional[float] = None):
        """library: anything with .search(vector, k), .documents and len() (multi_ingest.Library)."""
        if top_k < 1:
            raise ValueError("top_k must be at least 1")
        self.library = library
        self.embed_query = embed_query
        self.top_k = top_k
        self.min_score = load_min_score() if min_score is None else float(min_score)

    # ---- the orchestrator's entry point ---------------------------------------
    def retrieve(self, query: str, doc_filter: DocFilter = None) -> RetrievalResult:
        query = (query or "").strip()
        if not query:
            raise RetrieverError("Please type a question")
        if len(self.library) == 0:
            raise RetrieverError("The library is empty. Ingest some PDFs first (python -m multi_ingest ingest ...)")
        allowed = resolve_doc_filter(self.library.documents, doc_filter)  # before any API call

        start = time.perf_counter()
        vector = self.embed_query(query)  # the only network call
        embedded = time.perf_counter()
        try:
            hits = self.library.search(vector, k=len(self.library))  # every chunk, best first
        except Exception as exc:  # e.g. vector size does not match the library
            raise RetrieverError(f"Search failed: {exc}") from None
        if allowed is not None:
            hits = [(c, s) for c, s in hits if c["doc_id"] in allowed]
        best = max((s for _, s in hits), default=None)
        strong = apply_threshold(hits, self.min_score)[: self.top_k]
        done = time.perf_counter()

        result = RetrievalResult(
            query=query,
            found=bool(strong),
            chunks=[
                {
                    "rank": rank,
                    "chunk_id": chunk["chunk_id"],
                    "document_name": chunk["document_name"],
                    "doc_id": chunk["doc_id"],
                    "page_number": chunk["page_number"],
                    "text": chunk["text"],
                    "similarity_score": round(score, 4),
                }
                for rank, (chunk, score) in enumerate(strong, start=1)
            ],
            message="" if strong else NO_RELEVANT_CONTENT,
            doc_filter=sorted({self.library.documents[d]["document_name"] for d in allowed}) if allowed is not None else None,
            min_score=self.min_score,
            best_score=round(best, 4) if best is not None else None,
            embed_ms=(embedded - start) * 1000,
            search_ms=(done - embedded) * 1000,
            total_ms=(done - start) * 1000,
        )
        logger.info(
            "retrieve: found=%s pages=%s best=%s min=%.2f embed=%.0fms search=%.2fms total=%.0fms",
            result.found, result.pages, result.best_score, self.min_score,
            result.embed_ms, result.search_ms, result.total_ms,
        )
        return result

    # ---- wiring for the real app --------------------------------------------------
    @classmethod
    def from_library(cls, library_dir=None, settings=None, top_k: int = TOP_K,
                     min_score: Optional[float] = None) -> "RetrieverAgent":
        """Load the Sprint 2 library from disk (no re-embedding) and connect to Gemini."""
        try:
            from multi_ingest import DEFAULT_LIBRARY_DIR, Library
        except ImportError:
            raise RetrieverError("multi_ingest (Sprint 2 ingestion) is not in this repository") from None
        library = Library.open(library_dir or DEFAULT_LIBRARY_DIR)
        return cls(library, gemini_query_embedder(settings), top_k=top_k, min_score=min_score)


def gemini_query_embedder(settings=None) -> QueryEmbedder:
    """Question -> vector with Story 3's Gemini client: one call, Story 3's 3-retry logic."""
    try:
        from gemini_embeddings import GeminiClient, load_settings
        from gemini_embeddings.embedder import EmbeddingError, call_with_retry
    except ImportError:
        raise RetrieverError("gemini_embeddings (Story 3) is not in this repository") from None

    settings = settings or load_settings()  # ConfigError if GEMINI_API_KEY is missing
    client = GeminiClient(settings)

    def embed(question: str) -> list[float]:
        try:
            vectors, _ = call_with_retry(client.embed, [question], task_type="RETRIEVAL_QUERY")
        except EmbeddingError as exc:
            raise RetrieverError(str(exc)) from None
        return vectors[0]

    return embed
