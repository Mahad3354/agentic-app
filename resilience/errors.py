"""Gemini errors -> a few clear types, each with a message a student can understand."""

from __future__ import annotations

import re

SETUP_GUIDE = """Gemini API key not set up.
1. Get a free key at https://aistudio.google.com/apikey
2. In the project folder, open (or create) the file .env
3. Add this line:  GEMINI_API_KEY=your-key-here
4. Save the file and restart the app."""


class GeminiError(Exception):
    """Base class. .friendly is safe to show in the UI (never contains the key)."""

    friendly = "Something went wrong while talking to Gemini. Please try again."
    retryable = False

    def __init__(self, detail: str = ""):
        super().__init__(detail or self.friendly)
        self.detail = detail


class MissingKeyError(GeminiError):
    friendly = SETUP_GUIDE


class InvalidKeyError(GeminiError):
    friendly = "Your Gemini API key was rejected. Check GEMINI_API_KEY in the .env file (no spaces or quotes), then restart."


class RateLimitError(GeminiError):
    friendly = "Free-tier limit reached, please wait a minute and try again."
    retryable = True


class GeminiTimeoutError(GeminiError):
    friendly = "Gemini took too long to answer. Check your internet connection and try again."
    retryable = True


class ServiceError(GeminiError):
    friendly = "Gemini is busy or unavailable right now. Please try again in a minute."
    retryable = True


class EmptyResponseError(GeminiError):
    friendly = "Gemini returned an empty answer. Please try again or rephrase."
    retryable = True


class NetworkError(GeminiError):
    friendly = "Could not reach Gemini. Check your internet connection."
    retryable = True


def _code(exc: Exception):
    for attr in ("code", "status_code"):
        value = getattr(exc, attr, None)
        if isinstance(value, int):
            return value
    m = re.match(r"\s*(\d{3})\b", str(exc))
    return int(m.group(1)) if m else None


def classify(exc: Exception) -> GeminiError:
    """Any exception from the SDK / network -> one GeminiError subclass (already one: unchanged)."""
    if isinstance(exc, GeminiError):
        return exc
    code = _code(exc)
    text = f"{type(exc).__name__} {getattr(exc, 'status', '')} {exc}".lower()
    names = {c.__name__.lower() for c in type(exc).__mro__}
    if code == 429 or "resource_exhausted" in text or "quota" in text or "rate limit" in text:
        return RateLimitError(f"rate limit ({code or 429})")
    if code in (401, 403) or "api key not valid" in text or "api_key_invalid" in text or "permission_denied" in text:
        return InvalidKeyError(f"invalid key ({code})")
    if code in (408, 504) or "timeout" in text or "timed out" in text or any("timeout" in n for n in names):
        return GeminiTimeoutError(f"timeout ({type(exc).__name__})")
    if code is not None and code >= 500:
        return ServiceError(f"server error {code}")
    if any(n in names for n in ("connecterror", "connectionerror", "networkerror", "remoteprotocolerror")):
        return NetworkError(type(exc).__name__)
    return GeminiError(f"{type(exc).__name__}: {code or ''}".strip())


def friendly_message(exc: Exception) -> str:
    """What to show the student for any error (setup guide for a missing key, no stack traces)."""
    if isinstance(exc, GeminiError):
        return exc.friendly
    name = type(exc).__name__
    if name in ("ConfigError",) or "GEMINI_API_KEY" in str(exc):
        return SETUP_GUIDE
    return classify(exc).friendly
