"""Adapters to the Sprint 1 pipeline (Stories 1-3), imported only when used.

    extract_pages(path)          Story 1  ingest_pdf: validation + text per page
    chunk_pages(pages, doc_id)   Story 2  ~500-1000 char chunks with page_number + chunk_id
    gemini_embedder()(chunks)    Story 3  batched, retried, disk-cached Gemini embeddings

Pipeline bundles the three, so tests can swap any step for a fake.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Sequence

# chunks -> (chunks with "embedding", number of API requests made)
Embedder = Callable[[Sequence[dict]], tuple[list[dict], int]]


class DocumentRejected(Exception):
    """The file is not a usable PDF. `str(exc)` is the reason shown to the user."""


class MissingStoryError(Exception):
    """A Sprint 1 package is not installed in this repository."""


def _need(module: str, story: str):
    try:
        return __import__(module, fromlist=["*"])
    except ImportError:
        raise MissingStoryError(f"{module} ({story}) is not installed. Combine the Sprint 1 stories first.") from None


def extract_pages(path) -> tuple[list, list[str]]:
    """Story 1. Returns (pages, warnings); raises DocumentRejected with Story 1's message."""
    pdf_ingest = _need("pdf_ingest", "Story 1")
    result = pdf_ingest.ingest_pdf(path)
    if not result.ok:
        raise DocumentRejected(result.error)
    return list(result.pages), list(result.warnings)


def chunk_pages(pages, doc_id: str) -> list[dict]:
    """Story 2. [{"chunk_id": "<doc_id>_p1_c0", "page_number": 1, "text": ...}, ...]"""
    return _need("text_chunking", "Story 2").chunk_pages(pages, doc_id=doc_id)


def gemini_embedder(settings=None, client=None, cache=None) -> Embedder:
    """Story 3, set up once: settings from .env, Gemini client, embedding cache on disk."""
    gemini = _need("gemini_embeddings", "Story 3")
    settings = settings or gemini.load_settings()  # ConfigError if GEMINI_API_KEY is missing
    client = client or gemini.GeminiClient(settings)
    cache = cache if cache is not None else gemini.EmbeddingCache.from_settings(settings)

    def embed(chunks: Sequence[dict]) -> tuple[list[dict], int]:
        result = gemini.embed_chunks(chunks, client, cache=cache, batch_size=settings.batch_size)
        return result.chunks, result.api_calls

    return embed


@dataclass
class Pipeline:
    extract: Callable = extract_pages
    chunk: Callable = chunk_pages
    embed: Embedder = None  # created on first use (needs the API key)

    def embedder(self) -> Embedder:
        if self.embed is None:
            self.embed = gemini_embedder()
        return self.embed
