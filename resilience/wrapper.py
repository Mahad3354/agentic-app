"""SUBTASK 1 (SCRUM-84) - ONE place for every Gemini call: retries with backoff, timeouts,
key checks, empty-response checks, safe logging; plus the cache from SUBTASK 2 (SCRUM-85).

    gemini = shared_client()                  # one wrapper for the whole app
    gemini.generate_text("Explain TCP")       # -> str
    gemini.embed(["text 1", "text 2"])        # -> normalised vectors

It is also a DROP-IN `sdk_client` for the earlier stories, so their code does not change:
    gemini_generator(settings, sdk_client=gemini)          # qa_cli answers / summaries
    gemini_quiz_generator(settings, sdk_client=gemini)     # quiz agent
    GeminiClient(settings, sdk_client=gemini)              # embeddings (Story 3)
or, with no edits anywhere:  resilience.install()  (every genai.Client(...) becomes this wrapper)
"""

from __future__ import annotations

import logging
import math
import os
import threading
import time
from dataclasses import dataclass, field
from types import SimpleNamespace
from typing import Any, Callable, Optional, Sequence

from .cache import ResponseCache
from .errors import EmptyResponseError, MissingKeyError, classify
from .safe_log import LOGGER_NAME, redact, setup_error_log

logger = logging.getLogger(LOGGER_NAME)

DEFAULT_GENERATION_MODEL = "gemini-3.5-flash-lite"
DEFAULT_EMBEDDING_MODEL = "gemini-embedding-001"


@dataclass
class WrapperConfig:
    api_key: str = field(default="", repr=False)
    generation_model: str = DEFAULT_GENERATION_MODEL
    embedding_model: str = DEFAULT_EMBEDDING_MODEL
    embedding_dim: int = 768
    timeout_seconds: float = 30.0
    max_retries: int = 3  # retries AFTER the first try -> at most 4 attempts
    base_delay: float = 2.0  # backoff: 2 s, 4 s, 8 s (capped at max_delay)
    max_delay: float = 30.0
    cache_enabled: bool = True
    cache_dir: str = ".cache/gemini"
    log_path: str = "logs/app.log"

    @classmethod
    def from_env(cls, env: Optional[dict] = None) -> "WrapperConfig":
        if env is None:
            env = dict(os.environ)
            try:
                from dotenv import dotenv_values, find_dotenv

                found = find_dotenv(usecwd=True)
                if found:
                    env = {**{k: v for k, v in dotenv_values(found).items() if v is not None}, **env}
            except ImportError:
                pass

        def num(name, default, cast=float):
            try:
                return cast(env.get(name) or default)
            except ValueError:
                return default

        return cls(
            api_key=(env.get("GEMINI_API_KEY") or env.get("GOOGLE_API_KEY") or "").strip().strip('"').strip("'"),
            generation_model=env.get("GEMINI_GENERATION_MODEL") or DEFAULT_GENERATION_MODEL,
            embedding_model=env.get("GEMINI_EMBEDDING_MODEL") or DEFAULT_EMBEDDING_MODEL,
            embedding_dim=num("GEMINI_EMBEDDING_DIM", 768, int),
            timeout_seconds=num("GEMINI_TIMEOUT_SECONDS", 30.0),
            max_retries=max(0, min(3, num("GEMINI_MAX_RETRIES", 3, int))),
            cache_enabled=(env.get("GEMINI_CACHE") or "on").strip().lower() not in ("off", "false", "0", "no"),
            cache_dir=env.get("GEMINI_CACHE_DIR") or ".cache/gemini",
            log_path=env.get("APP_LOG_PATH") or "logs/app.log",
        )


def _normalise(vector: Sequence[float]) -> list[float]:
    norm = math.sqrt(sum(x * x for x in vector)) or 1.0
    return [x / norm for x in vector]


def _config_dict(config: Any) -> dict:
    if config is None:
        return {}
    if hasattr(config, "model_dump"):
        return config.model_dump(exclude_none=True, mode="json")
    return dict(config) if isinstance(config, dict) else {"repr": repr(config)}


def _response_text(response: Any) -> str:
    try:
        return (response.text or "").strip() if response is not None else ""
    except Exception:  # SDK raises when the answer was blocked / has no text part
        return ""


class _Models:
    """Same method names as genai.Client().models, so it can be passed as sdk_client."""

    def __init__(self, owner: "ResilientGemini"):
        self._owner = owner

    def generate_content(self, model: str, contents: Any, config: Any = None):
        return self._owner._generate_content(model, contents, config)

    def embed_content(self, model: str, contents: Any, config: Any = None):
        return self._owner._embed_content(model, contents, config)


class ResilientGemini:
    def __init__(self, config: Optional[WrapperConfig] = None, sdk_client: Any = None,
                 sleep: Callable[[float], None] = time.sleep, cache: Optional[ResponseCache] = None):
        self.config = config or WrapperConfig.from_env()
        self._sdk = sdk_client
        self._sleep = sleep
        self.cache = cache or ResponseCache(self.config.cache_dir, self.config.cache_enabled)
        self.models = _Models(self)
        self.stats = {"api_calls": 0, "retries": 0, "cache_hits": 0, "failures": 0}
        self._lock = threading.Lock()
        try:
            setup_error_log(self.config.log_path, [self.config.api_key])
        except OSError:
            pass

    def __repr__(self) -> str:  # never shows the key
        key = self.config.api_key
        masked = f"{key[:4]}...{key[-4:]}" if len(key) > 8 else ("set" if key else "missing")
        return f"ResilientGemini(model={self.config.generation_model!r}, key={masked})"

    # ---- setup -----------------------------------------------------------------------------
    @property
    def has_key(self) -> bool:
        return bool(self.config.api_key)

    def _client(self):
        if not self.config.api_key:
            raise MissingKeyError("GEMINI_API_KEY is not set")
        if self._sdk is None:
            from google import genai
            from google.genai import types

            client_class = getattr(genai, "_original_client_class", genai.Client)  # see install()
            self._sdk = client_class(api_key=self.config.api_key,
                                     http_options=types.HttpOptions(timeout=int(self.config.timeout_seconds * 1000)))
        return self._sdk

    # ---- retry -------------------------------------------------------------------------------
    def call_with_retry(self, what: str, fn: Callable[[], Any], check: Callable[[Any], bool] = lambda r: True):
        """Run fn(); retry rate limits, timeouts, 5xx and empty answers up to max_retries times."""
        attempts = self.config.max_retries + 1
        for attempt in range(1, attempts + 1):
            try:
                self.stats["api_calls"] += 1
                result = fn()
                if not check(result):
                    raise EmptyResponseError("empty response")
                return result
            except Exception as exc:
                error = classify(exc)
                can_retry = error.retryable and attempt < attempts
                logger.warning("%s failed (%s: %s), attempt %d/%d%s", what, type(error).__name__,
                               redact(error.detail, [self.config.api_key]), attempt, attempts,
                               ", retrying" if can_retry else "")
                if not can_retry:
                    self.stats["failures"] += 1
                    logger.error("%s gave up: %s", what, type(error).__name__)
                    raise error from None  # `from None`: no SDK traceback (it can hold the request URL)
                delay = min(self.config.max_delay, self.config.base_delay * 2 ** (attempt - 1))
                self.stats["retries"] += 1
                self._sleep(delay)

    # ---- raw (sdk_client compatible) ---------------------------------------------------------
    def _generate_content(self, model, contents, config):
        model = model or self.config.generation_model
        params = _config_dict(config)
        kind = "json" if params.get("response_mime_type") == "application/json" else "text"
        key = self.cache.make_key(kind, model, contents=contents, config=params)
        cached = self.cache.get(key)
        if cached is not None:
            self.stats["cache_hits"] += 1
            return SimpleNamespace(text=cached, cached=True)
        client = self._client()
        response = self.call_with_retry(f"generate ({model})",
                                        lambda: client.models.generate_content(model=model, contents=contents, config=config),
                                        check=lambda r: bool(_response_text(r)))
        self.cache.set(key, _response_text(response))
        return response

    def _embed_content(self, model, contents, config):
        model = model or self.config.embedding_model
        texts = [contents] if isinstance(contents, str) else list(contents)
        params = _config_dict(config)
        keys = [self.cache.make_key("embedding", model, text=t, config=params) for t in texts]
        vectors: list = [self.cache.get(k) for k in keys]
        missing = [i for i, v in enumerate(vectors) if v is None]
        self.stats["cache_hits"] += len(texts) - len(missing)
        if missing:
            client = self._client()
            todo = [texts[i] for i in missing]
            response = self.call_with_retry(
                f"embed {len(todo)} text(s) ({model})",
                lambda: client.models.embed_content(model=model, contents=todo, config=config),
                check=lambda r: len(getattr(r, "embeddings", None) or []) == len(todo)
                and all(getattr(e, "values", None) for e in r.embeddings))
            for i, e in zip(missing, response.embeddings):
                vectors[i] = list(e.values)
                self.cache.set(keys[i], vectors[i])
        return SimpleNamespace(embeddings=[SimpleNamespace(values=v) for v in vectors])

    # ---- simple helpers ----------------------------------------------------------------------
    def generate_text(self, prompt: str, system: Optional[str] = None, temperature: float = 0.2,
                      max_tokens: int = 1024) -> str:
        from google.genai import types

        config = types.GenerateContentConfig(system_instruction=system, temperature=temperature,
                                             max_output_tokens=max_tokens)
        return _response_text(self._generate_content(self.config.generation_model, prompt, config))

    def generate_json(self, system: str, prompt: str, json_schema: dict, temperature: float = 0.0,
                      max_tokens: int = 4096) -> str:
        from google.genai import types

        fields = types.GenerateContentConfig.model_fields
        schema_field = "response_json_schema" if "response_json_schema" in fields else "response_schema"
        config = types.GenerateContentConfig(
            system_instruction=system, temperature=temperature, max_output_tokens=max_tokens,
            response_mime_type="application/json",
            automatic_function_calling=types.AutomaticFunctionCallingConfig(disable=True), **{schema_field: json_schema})
        return _response_text(self._generate_content(self.config.generation_model, prompt, config))

    def embed(self, texts: Sequence[str], task_type: str = "RETRIEVAL_DOCUMENT") -> list[list[float]]:
        from google.genai import types

        config = types.EmbedContentConfig(task_type=task_type, output_dimensionality=self.config.embedding_dim)
        response = self._embed_content(self.config.embedding_model, list(texts), config)
        return [_normalise(e.values) for e in response.embeddings]

    # adapters with the signatures the earlier stories expect
    def text_generator(self) -> Callable[[str, str], str]:
        """(system_prompt, user_prompt) -> text   (like qa_cli.answer.gemini_generator)"""
        return lambda system, prompt: self.generate_text(prompt, system=system)

    def json_generator(self) -> Callable[[str, str, dict], str]:
        """(system_prompt, user_prompt, json_schema) -> JSON text   (like the quiz / grounding generators)"""
        return lambda system, prompt, schema: self.generate_json(system, prompt, schema)

    def query_embedder(self) -> Callable[[str], list[float]]:
        """question -> vector   (for RetrieverAgent(library, embed))"""
        return lambda question: self.embed([question], task_type="RETRIEVAL_QUERY")[0]


_shared: Optional[ResilientGemini] = None
_shared_lock = threading.Lock()


def shared_client() -> ResilientGemini:
    """The one wrapper the whole app uses (created on first use from .env)."""
    global _shared
    with _shared_lock:
        if _shared is None:
            _shared = ResilientGemini()
        return _shared


def reset_shared_client() -> None:
    global _shared
    _shared = None


def install() -> ResilientGemini:
    """Route EVERY genai.Client(...) in the app through the shared wrapper (no other code changes).

    Call once at start-up, e.g. first lines of app.py:  import resilience; resilience.install()
    """
    from google import genai

    if not hasattr(genai, "_original_client_class"):
        genai._original_client_class = genai.Client

    def client_factory(*args, **kwargs):
        return shared_client()

    genai.Client = client_factory
    return shared_client()


def uninstall() -> None:
    from google import genai

    if hasattr(genai, "_original_client_class"):
        genai.Client = genai._original_client_class
        del genai._original_client_class
