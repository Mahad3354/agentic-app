"""SUBTASK 1 - Configuration: API key from .env, settings, secret masking.

- The key is read from `.env` (python-dotenv). A real environment variable with
  the same name wins, so CI can inject it without a file.
- A missing key stops the app at startup with a clear ConfigError message.
- The key never appears in repr(), error messages or log output.
"""

from __future__ import annotations

import logging
import os
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable, Mapping, Optional

from dotenv import dotenv_values, find_dotenv

logger = logging.getLogger("gemini_embeddings")

DEFAULT_EMBEDDING_MODEL = "gemini-embedding-001"  # one vector per text, so batching works
DEFAULT_GENERATION_MODEL = "gemini-3.5-flash-lite"  # cheapest free-tier text model
DEFAULT_EMBEDDING_DIM = 768  # model supports 128-3072; 768 keeps the cache small
DEFAULT_BATCH_SIZE = 16  # story: 10-20 chunks per request
DEFAULT_TIMEOUT_SECONDS = 30.0
DEFAULT_CACHE_PATH = ".cache/embeddings.json"

PLACEHOLDER_KEYS = {"", "your-api-key-here", "changeme", "xxx"}
# Google API keys look like "AIza" + 35 chars; also catch them in any text.
GOOGLE_KEY_PATTERN = re.compile(r"AIza[0-9A-Za-z_\-]{20,}")


class ConfigError(Exception):
    """Bad or missing configuration. `str(exc)` is safe to show to the user."""


@dataclass(frozen=True)
class Settings:
    api_key: str = field(repr=False)  # repr=False: never shown by print(settings)
    embedding_model: str = DEFAULT_EMBEDDING_MODEL
    generation_model: str = DEFAULT_GENERATION_MODEL
    embedding_dim: int = DEFAULT_EMBEDDING_DIM
    batch_size: int = DEFAULT_BATCH_SIZE
    timeout_seconds: float = DEFAULT_TIMEOUT_SECONDS
    cache_path: str = DEFAULT_CACHE_PATH

    @property
    def masked_key(self) -> str:
        return mask(self.api_key)


# --------------------------------------------------------------------------
# Loading
# --------------------------------------------------------------------------
def _read_env(dotenv_path: Optional[str]) -> dict:
    path = dotenv_path or find_dotenv(usecwd=True)
    values = {k: v for k, v in dotenv_values(path).items() if v is not None} if path else {}
    values.update({k: v for k, v in os.environ.items() if v})  # real env vars win
    return values


def _int(env: Mapping[str, str], name: str, default: int, lo: int, hi: int) -> int:
    raw = env.get(name, "")
    if not str(raw).strip():
        return default
    try:
        value = int(raw)
    except ValueError:
        raise ConfigError(f"{name} must be a whole number, got {raw!r}") from None
    if not lo <= value <= hi:
        raise ConfigError(f"{name} must be between {lo} and {hi}, got {value}")
    return value


def load_settings(
    env: Optional[Mapping[str, str]] = None, dotenv_path: Optional[str] = None
) -> Settings:
    """Read settings from `.env` (or the given mapping). Raises ConfigError."""
    env = _read_env(dotenv_path) if env is None else env

    api_key = (env.get("GEMINI_API_KEY") or "").strip()
    if api_key.lower() in PLACEHOLDER_KEYS:
        raise ConfigError(
            "GEMINI_API_KEY is not set. Copy .env.example to .env and add your key "
            "from https://aistudio.google.com/apikey"
        )

    try:
        timeout = float(env.get("REQUEST_TIMEOUT_SECONDS") or DEFAULT_TIMEOUT_SECONDS)
    except ValueError:
        raise ConfigError("REQUEST_TIMEOUT_SECONDS must be a number") from None
    if timeout <= 0:
        raise ConfigError("REQUEST_TIMEOUT_SECONDS must be greater than 0")

    return Settings(
        api_key=api_key,
        embedding_model=env.get("GEMINI_EMBEDDING_MODEL") or DEFAULT_EMBEDDING_MODEL,
        generation_model=env.get("GEMINI_GENERATION_MODEL") or DEFAULT_GENERATION_MODEL,
        embedding_dim=_int(env, "EMBEDDING_DIM", DEFAULT_EMBEDDING_DIM, 128, 3072),
        batch_size=_int(env, "EMBEDDING_BATCH_SIZE", DEFAULT_BATCH_SIZE, 1, 100),
        timeout_seconds=timeout,
        cache_path=env.get("EMBEDDING_CACHE_PATH") or DEFAULT_CACHE_PATH,
    )


# --------------------------------------------------------------------------
# Secret masking
# --------------------------------------------------------------------------
def mask(secret: Optional[str]) -> str:
    """'AIzaSy...abcd' -> '****abcd' (only the last 4 characters are shown)."""
    if not secret or len(secret) <= 8:
        return "****"
    return "****" + secret[-4:]


def redact(text: str, secrets: Iterable[str] = ()) -> str:
    """Remove the given secrets and anything that looks like a Google API key."""
    for s in secrets:
        if s:
            text = text.replace(s, mask(s))
    return GOOGLE_KEY_PATTERN.sub("****", text)


class RedactingFilter(logging.Filter):
    """Logging filter that scrubs secrets from every record before it is output."""

    def __init__(self, secrets: Iterable[str] = ()):
        super().__init__()
        self.secrets = [s for s in secrets if s]

    def filter(self, record: logging.LogRecord) -> bool:
        message = record.getMessage()
        clean = redact(message, self.secrets)
        if clean != message:
            record.msg, record.args = clean, ()
        return True


# Our logger plus the HTTP / SDK loggers that could ever print request details.
REDACTED_LOGGERS = ("gemini_embeddings", "google_genai", "httpx", "httpx2", "httpcore")
_installed: set = set()


def install_log_redaction(secret: str) -> None:
    """Attach a RedactingFilter for `secret` to the relevant loggers (idempotent)."""
    if not secret or secret in _installed:
        return
    redacting = RedactingFilter([secret])
    for name in REDACTED_LOGGERS:
        logging.getLogger(name).addFilter(redacting)
    for handler in logging.getLogger().handlers:
        handler.addFilter(redacting)
    _installed.add(secret)


def project_root() -> Path:
    return Path(__file__).resolve().parent.parent
