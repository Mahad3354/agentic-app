"""SUBTASK 1 - Thin, secure wrapper around the google-genai SDK.

Every SDK / network exception is turned into one of two readable errors:
  - TransientApiError: worth retrying (429 rate limit, timeout, 500/503 busy)
  - GeminiApiError:    not worth retrying (bad key, unknown model, bad request)
The API key is never part of an error message.
"""

from __future__ import annotations

import logging
import math
import re
from typing import Optional, Sequence

from google import genai
from google.genai import types

from .config import Settings, install_log_redaction, redact

logger = logging.getLogger("gemini_embeddings")

RETRYABLE_STATUS = {429, 500, 503}
_RETRY_DELAY = re.compile(r"retryDelay['\"]?\s*:\s*['\"]?(\d+(?:\.\d+)?)s")


class GeminiApiError(Exception):
    """A Gemini call failed. `str(exc)` is safe to show to the user."""


class TransientApiError(GeminiApiError):
    """A failure that may succeed if we wait and try again."""

    def __init__(self, message: str, retry_after: Optional[float] = None):
        super().__init__(message)
        self.retry_after = retry_after  # seconds the server asked us to wait, if any


def _retry_after(exc: Exception) -> Optional[float]:
    match = _RETRY_DELAY.search(str(exc))
    return float(match.group(1)) if match else None


def _type_names(exc: Exception) -> set:
    return {cls.__name__ for cls in type(exc).__mro__}


def to_api_error(exc: Exception, secrets: Sequence[str] = ()) -> GeminiApiError:
    """Translate any SDK / HTTP-library exception into a readable GeminiApiError.

    Timeouts and network errors are recognised by class name, so this works with
    httpx (google-genai 1.x/2.x) and httpx2 (google-genai 3.x) alike.
    """
    if isinstance(exc, GeminiApiError):
        return exc
    names = _type_names(exc)
    if isinstance(exc, TimeoutError) or "TimeoutException" in names:
        return TransientApiError("Request to the Gemini API timed out")
    if "TransportError" in names:
        return GeminiApiError("Could not reach the Gemini API. Check your internet connection.")

    code = getattr(exc, "code", None)
    text = str(exc)
    if code == 429:
        return TransientApiError("Gemini API rate limit reached (429)", _retry_after(exc))
    if code in RETRYABLE_STATUS:
        return TransientApiError(f"Gemini API is temporarily unavailable ({code})")
    if code in (400, 401, 403) and ("API key" in text or "API_KEY" in text):
        return GeminiApiError("Gemini API key is invalid. Check GEMINI_API_KEY in your .env file.")
    if code == 403:
        return GeminiApiError("Gemini API refused the request (403). Check the key's permissions.")
    if code == 404:
        return GeminiApiError("Gemini model not found (404). Check the model names in .env.")
    message = getattr(exc, "message", None) or text
    label = f"error {code}" if code else type(exc).__name__
    return GeminiApiError(f"Gemini API {label}: {redact(str(message), secrets)}")


def l2_normalize(vector: Sequence[float]) -> list[float]:
    """gemini-embedding-001 vectors below 3072 dims must be normalised by hand."""
    norm = math.sqrt(sum(v * v for v in vector))
    if norm == 0:
        raise GeminiApiError("Gemini returned an empty (all-zero) embedding")
    return [v / norm for v in vector]


class GeminiClient:
    """embed() and generate() with readable errors. No retries here: see embedder."""

    def __init__(self, settings: Settings, sdk_client=None):
        self.settings = settings
        install_log_redaction(settings.api_key)
        self._sdk = sdk_client or genai.Client(
            api_key=settings.api_key,
            http_options=types.HttpOptions(timeout=int(settings.timeout_seconds * 1000)),
        )

    def __repr__(self) -> str:
        return f"GeminiClient(model={self.settings.embedding_model!r}, key={self.settings.masked_key})"

    def _fail(self, exc: Exception) -> GeminiApiError:
        return to_api_error(exc, [self.settings.api_key])

    def embed(self, texts: Sequence[str], task_type: str = "RETRIEVAL_DOCUMENT") -> list[list[float]]:
        """One normalised vector per text, in the same order. One API request."""
        texts = list(texts)
        try:
            response = self._sdk.models.embed_content(
                model=self.settings.embedding_model,
                contents=texts,
                config=types.EmbedContentConfig(
                    task_type=task_type,
                    output_dimensionality=self.settings.embedding_dim,
                ),
            )
        except Exception as exc:
            raise self._fail(exc) from None  # `from None`: no SDK trace, no key

        vectors = [list(e.values or []) for e in (response.embeddings or [])]
        if len(vectors) != len(texts):
            raise GeminiApiError(
                f"Gemini returned {len(vectors)} embeddings for {len(texts)} texts. "
                "Use a model that embeds each text separately, such as gemini-embedding-001."
            )
        return [l2_normalize(v) for v in vectors]

    def generate(self, prompt: str, max_tokens: int = 16) -> str:
        """Small text generation call (used by the healthcheck)."""
        try:
            response = self._sdk.models.generate_content(
                model=self.settings.generation_model,
                contents=prompt,
                config=types.GenerateContentConfig(max_output_tokens=max_tokens),
            )
        except Exception as exc:
            raise self._fail(exc) from None
        return (getattr(response, "text", None) or "").strip()
