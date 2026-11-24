"""Question -> answer for one indexed document, with timings.

QASession.ask(question):
  Story 4 retrieval (1 embedding call, top 3)  ->  grounded Gemini answer (1 call)
and records retrieve_ms / generate_ms / total_ms for the 15-second NFR.

open_session() wires the real pieces from Stories 3 and 4 (imported only here).
"""

from __future__ import annotations

import logging
import time
from typing import Optional

from .answer import Generate, generate_grounded_answer

logger = logging.getLogger("qa_cli")

ANSWER_TIME_LIMIT_S = 15.0
TOP_K = 3


class QASession:
    def __init__(self, retriever, generate: Generate, doc_id: str = "document", pages: Optional[list[int]] = None):
        self.retriever = retriever  # anything with .retrieve(question, k) -> object with .chunks
        self.generate = generate
        self.doc_id = doc_id
        self.pages = sorted(set(pages or []))

    def ask(self, question: str) -> dict:
        start = time.perf_counter()
        retrieval = self.retriever.retrieve(question, k=TOP_K)
        retrieved = time.perf_counter()
        result = generate_grounded_answer(question, retrieval.chunks, generate=self.generate)
        done = time.perf_counter()

        result.update(
            retrieve_ms=(retrieved - start) * 1000,
            generate_ms=(done - retrieved) * 1000,
            total_ms=(done - start) * 1000,
        )
        logger.info(
            "answered in %.0f ms (retrieve %.0f ms, generate %.0f ms) found=%s pages=%s",
            result["total_ms"], result["retrieve_ms"], result["generate_ms"], result["found"], result["pages"],
        )
        if result["total_ms"] > ANSWER_TIME_LIMIT_S * 1000:
            logger.warning("answer took %.1f s (target %.0f s)", result["total_ms"] / 1000, ANSWER_TIME_LIMIT_S)
        return result


class StartupError(Exception):
    """The CLI cannot start (missing story, key or index). User-readable."""


def open_session(doc_id: Optional[str] = None, pdf: Optional[str] = None, index_root: Optional[str] = None) -> QASession:
    """Load (or, with pdf=, build) the Story 4 index and connect to Gemini."""
    try:
        from gemini_embeddings import load_settings
        from vector_retrieval import Retriever, VectorStore, gemini_query_embedder, index_dir, load_or_build
        from vector_retrieval.cli import embed_pdf, slug
        from vector_retrieval.store import DEFAULT_INDEX_ROOT
    except ImportError as exc:
        raise StartupError(f"Missing earlier story package ({exc.name}). Combine Stories 1-4 first.") from None

    from .answer import gemini_generator

    if not doc_id and not pdf:
        raise StartupError("Give --doc-id of an indexed document, or --pdf to index one first.")
    settings = load_settings()  # ConfigError (missing key) stops start-up cleanly
    root = index_root or DEFAULT_INDEX_ROOT
    doc_id = doc_id or slug(pdf)
    directory = index_dir(doc_id, root)

    if pdf:
        store, built = load_or_build(directory, lambda: embed_pdf(pdf, doc_id))
        if built:
            print(f"Indexed {pdf}: {len(store)} chunks.")
    else:
        store = VectorStore.load(directory)

    retriever = Retriever(store, gemini_query_embedder(settings))
    pages = [c["page_number"] for c in store.chunks]
    return QASession(retriever, gemini_generator(settings), doc_id=doc_id, pages=pages)
