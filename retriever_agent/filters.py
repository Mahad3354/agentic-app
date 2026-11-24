"""SUBTASK 2 - Document filter and relevance threshold.

resolve_doc_filter(): turns doc_filter into the set of doc_ids allowed in the results.
    A document can be named by its file name ("Data Structures.pdf", any case, ".pdf"
    optional) or by its doc_id ("data-structures-5fb954c3"); a list selects several.
    An unknown name raises UnknownDocumentError listing what IS in the library.

apply_threshold(): keeps only hits scoring at least min_score, so weak matches for an
    unrelated question are dropped and the agent answers NO_RELEVANT_CONTENT.

load_min_score(): the threshold comes from RETRIEVER_MIN_SCORE (.env or environment),
    default DEFAULT_MIN_SCORE. Calibrate it for your documents with
    `python -m retriever_agent.calibrate` (see README).
"""

from __future__ import annotations

import os
from typing import Iterable, Mapping, Optional, Sequence, Union

NO_RELEVANT_CONTENT = "no relevant content found"
DEFAULT_MIN_SCORE = 0.55  # cosine similarity; a starting point, calibrate on your own PDFs
MIN_SCORE_ENV = "RETRIEVER_MIN_SCORE"

DocFilter = Union[None, str, Iterable[str]]


class RetrieverError(Exception):
    """The agent cannot run this retrieval. `str(exc)` is user-readable."""


class UnknownDocumentError(RetrieverError):
    """doc_filter names a document that is not in the library."""


def _normalise(name: str) -> str:
    name = name.strip().lower()
    return name[:-4] if name.endswith(".pdf") else name


def resolve_doc_filter(documents: Mapping[str, dict], doc_filter: DocFilter) -> Optional[set[str]]:
    """None (no filter) or the doc_ids that results may come from."""
    if doc_filter is None or (isinstance(doc_filter, str) and not doc_filter.strip()):
        return None
    wanted = [doc_filter] if isinstance(doc_filter, str) else list(doc_filter)
    if not wanted:
        return None

    allowed: set[str] = set()
    for item in wanted:
        if item in documents:  # exact doc_id
            allowed.add(item)
            continue
        matches = {d for d, info in documents.items() if _normalise(info["document_name"]) == _normalise(item)}
        if not matches:
            available = ", ".join(sorted(info["document_name"] for info in documents.values())) or "none"
            raise UnknownDocumentError(f"Document '{item}' is not in the library. Available: {available}")
        allowed |= matches  # two different files with the same name: both are allowed
    return allowed


def apply_threshold(hits: Sequence[tuple[dict, float]], min_score: float) -> list[tuple[dict, float]]:
    return [(chunk, score) for chunk, score in hits if score >= min_score]


def load_min_score(env: Optional[Mapping[str, str]] = None) -> float:
    """RETRIEVER_MIN_SCORE from the given mapping, the environment or .env; else the default."""
    if env is None:
        env = dict(os.environ)
        try:
            from dotenv import dotenv_values, find_dotenv

            path = find_dotenv(usecwd=True)
            if path:
                env = {**{k: v for k, v in dotenv_values(path).items() if v is not None}, **env}
        except ImportError:
            pass
    raw = (env.get(MIN_SCORE_ENV) or "").strip()
    if not raw:
        return DEFAULT_MIN_SCORE
    try:
        value = float(raw)
    except ValueError:
        raise RetrieverError(f"{MIN_SCORE_ENV} must be a number between -1 and 1, got {raw!r}") from None
    if not -1.0 <= value <= 1.0:
        raise RetrieverError(f"{MIN_SCORE_ENV} must be between -1 and 1, got {value}")
    return value
