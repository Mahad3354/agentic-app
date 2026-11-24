"""SUBTASK 3 - Error boundary: every failure becomes one friendly line.

friendly_error(exc) never raises and never returns a stack trace or an API key.
It recognises errors by status code / type name / message, so it works for:
  - raw google-genai errors       (ClientError with code 429, ...)
  - Story 3 errors                (TransientApiError, GeminiApiError, EmbeddingError, ConfigError)
  - Story 4 errors                (RetrievalError, VectorStoreError)
  - httpx / httpx2 / built-in timeouts and network drops
"""

from __future__ import annotations

import logging
import re

logger = logging.getLogger("qa_cli")

RATE_LIMIT_MESSAGE = "Rate limit reached, please wait and try again."
TIMEOUT_MESSAGE = "The request timed out. Please check your connection and try again."
NETWORK_MESSAGE = "Could not reach the Gemini API. Please check your internet connection and try again."
GENERIC_MESSAGE = "Something went wrong while answering. Please try again."

# Errors from our own stories already carry a clean, readable message.
READABLE_ERRORS = {
    "GenerationError",
    "GeminiApiError",
    "TransientApiError",
    "EmbeddingError",
    "ConfigError",
    "RetrievalError",
    "VectorStoreError",
}
_KEY = re.compile(r"AIza[0-9A-Za-z_\-]{20,}")


def _text(exc: BaseException) -> str:
    return _KEY.sub("****", str(exc))


def _type_names(exc: BaseException) -> set[str]:
    return {cls.__name__ for cls in type(exc).__mro__}


def is_rate_limit(exc: BaseException) -> bool:
    if getattr(exc, "code", None) == 429 or getattr(exc, "status_code", None) == 429:
        return True
    text = _text(exc).lower()
    return any(s in text for s in ("429", "rate limit", "resource_exhausted", "resource exhausted", "quota"))


def is_timeout(exc: BaseException) -> bool:
    names = _type_names(exc)
    return bool(names & {"TimeoutError", "TimeoutException"}) or "timed out" in _text(exc).lower()


def is_network(exc: BaseException) -> bool:
    return "TransportError" in _type_names(exc) or "could not reach" in _text(exc).lower()


def friendly_error(exc: BaseException) -> str:
    """One line for the user. Order matters: the specific cases win."""
    if is_rate_limit(exc):
        message = RATE_LIMIT_MESSAGE
    elif is_timeout(exc):
        message = TIMEOUT_MESSAGE
    elif is_network(exc):
        message = NETWORK_MESSAGE
    elif _type_names(exc) & READABLE_ERRORS:
        message = f"Error: {_text(exc)}"
    else:
        message = GENERIC_MESSAGE
    logger.debug("handled %s: %s", type(exc).__name__, _text(exc))
    return message
