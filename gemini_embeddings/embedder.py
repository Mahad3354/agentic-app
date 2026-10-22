"""SUBTASK 2 - Batching and resilient embedding (retry with exponential backoff).
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field
from typing import Callable, Optional, Sequence

from .client import GeminiApiError, TransientApiError

logger = logging.getLogger("gemini_embeddings")

MAX_RETRIES = 3
BASE_DELAY_SECONDS = 2.0
MAX_DELAY_SECONDS = 60.0
PAUSE_BETWEEN_BATCHES = 1.0  # gentle on free-tier per-minute limits
TASK_TYPE = "RETRIEVAL_DOCUMENT"  # chunks are documents; questions use RETRIEVAL_QUERY


class EmbeddingError(Exception):
    """Embedding failed. `str(exc)` is safe to show to the user."""


@dataclass
class EmbeddingResult:
    chunks: list[dict] = field(default_factory=list)  # Story 2 chunks + "embedding"
    from_cache: int = 0  # chunks answered by the disk cache
    from_api: int = 0  # unique texts embedded by Gemini in this run
    api_calls: int = 0  # requests sent, retries included


def make_batches(items: Sequence, size: int) -> list[list]:
    if size < 1:
        raise ValueError("batch size must be at least 1")
    return [list(items[i : i + size]) for i in range(0, len(items), size)]


def call_with_retry(
    fn: Callable,
    *args,
    max_retries: int = MAX_RETRIES,
    base_delay: float = BASE_DELAY_SECONDS,
    max_delay: float = MAX_DELAY_SECONDS,
    sleep: Callable[[float], None] = time.sleep,
    **kwargs,
):
    """Call fn; retry TransientApiError up to max_retries times.

    Returns (result, attempts). Raises EmbeddingError with a readable message.
    """
    for attempt in range(max_retries + 1):
        try:
            return fn(*args, **kwargs), attempt + 1
        except TransientApiError as exc:
            if attempt == max_retries:
                raise EmbeddingError(
                    f"{exc}. Still failing after {max_retries} retries. "
                    "Wait a minute and run again: batches that already finished are cached."
                ) from None
            delay = min(max(base_delay * 2**attempt, exc.retry_after or 0), max_delay)
            logger.warning(
                "%s; retrying in %.0fs (retry %d of %d)", exc, delay, attempt + 1, max_retries
            )
            sleep(delay)
        except GeminiApiError as exc:  # bad key, unknown model...: retrying won't help
            raise EmbeddingError(str(exc)) from None


def _check_chunks(chunks: Sequence[dict]) -> None:
    for i, chunk in enumerate(chunks):
        if not isinstance(chunk, dict) or not str(chunk.get("text") or "").strip():
            cid = chunk.get("chunk_id", f"#{i}") if isinstance(chunk, dict) else f"#{i}"
            raise EmbeddingError(f"Chunk {cid} has no text to embed")


def embed_chunks(
    chunks: Sequence[dict],
    client,
    cache=None,
    batch_size: int = 16,
    task_type: str = TASK_TYPE,
    max_retries: int = MAX_RETRIES,
    base_delay: float = BASE_DELAY_SECONDS,
    pause: float = PAUSE_BETWEEN_BATCHES,
    sleep: Callable[[float], None] = time.sleep,
) -> EmbeddingResult:
    chunks = list(chunks)
    _check_chunks(chunks)
    texts = [c["text"] for c in chunks]

    vectors: dict[str, list[float]] = {}
    if cache is not None:
        for text in dict.fromkeys(texts):
            hit = cache.get(text)
            if hit is not None:
                vectors[text] = hit

    result = EmbeddingResult(from_cache=sum(t in vectors for t in texts))
    missing = [t for t in dict.fromkeys(texts) if t not in vectors]  # unique, in order
    batches = make_batches(missing, batch_size)

    for number, batch in enumerate(batches, start=1):
        if number > 1 and pause:
            sleep(pause)
        logger.info("Embedding batch %d of %d (%d chunks)", number, len(batches), len(batch))
        new_vectors, attempts = call_with_retry(
            client.embed,
            batch,
            task_type=task_type,
            max_retries=max_retries,
            base_delay=base_delay,
            sleep=sleep,
        )
        result.api_calls += attempts
        fresh = dict(zip(batch, new_vectors))
        vectors.update(fresh)
        if cache is not None:
            cache.put_many(fresh)
            cache.save()  # persist immediately

    result.from_api = len(missing)
    result.chunks = [{**c, "embedding": vectors[c["text"]]} for c in chunks]
    return result


def embed_document(chunks: Sequence[dict], settings=None, client=None, cache=None) -> EmbeddingResult:
    """Convenience: settings from .env, Gemini client and disk cache wired together."""
    from .cache import EmbeddingCache
    from .client import GeminiClient
    from .config import load_settings

    settings = settings or load_settings()
    client = client or GeminiClient(settings)
    cache = cache if cache is not None else EmbeddingCache.from_settings(settings)
    return embed_chunks(chunks, client, cache=cache, batch_size=settings.batch_size)
