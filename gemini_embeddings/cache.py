"""SUBTASK 3 - Local disk cache so each chunk is embedded only once.

Format: one JSON file (default .cache/embeddings.json, git-ignored)
    {"version": 1, "entries": {"<sha256>": [0.012, -0.034, ...], ...}}

Key = sha256(model + dimensions + task type + chunk text). So:
  - the same text is never sent twice, even across documents or runs
  - edited text -> new key -> re-embedded automatically   (invalidation)
  - different model or dimension -> new keys -> nothing stale is reused
  - clear() wipes the cache by hand
Writes are atomic (temp file + rename), so a crash cannot corrupt the file.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import tempfile
from pathlib import Path
from typing import Mapping, Optional

logger = logging.getLogger("gemini_embeddings")

CACHE_VERSION = 1


class EmbeddingCache:
    def __init__(self, path, model: str, dim: int, task_type: str = "RETRIEVAL_DOCUMENT"):
        self.path = Path(path)
        self.model, self.dim, self.task_type = model, dim, task_type
        self._entries: dict[str, list[float]] = self._load()

    @classmethod
    def from_settings(cls, settings, task_type: str = "RETRIEVAL_DOCUMENT") -> "EmbeddingCache":
        return cls(settings.cache_path, settings.embedding_model, settings.embedding_dim, task_type)

    # ---- keys --------------------------------------------------------------
    def key(self, text: str) -> str:
        raw = f"{self.model}\n{self.dim}\n{self.task_type}\n{text}"
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()

    # ---- lookup / store ----------------------------------------------------
    def get(self, text: str) -> Optional[list[float]]:
        return self._entries.get(self.key(text))

    def put(self, text: str, vector: list[float]) -> None:
        self._entries[self.key(text)] = list(vector)

    def put_many(self, vectors: Mapping[str, list[float]]) -> None:
        for text, vector in vectors.items():
            self.put(text, vector)

    def __contains__(self, text: str) -> bool:
        return self.key(text) in self._entries

    def __len__(self) -> int:
        return len(self._entries)

    # ---- disk --------------------------------------------------------------
    def _load(self) -> dict:
        if not self.path.exists():
            return {}
        try:
            data = json.loads(self.path.read_text(encoding="utf-8"))
            if data.get("version") != CACHE_VERSION or not isinstance(data.get("entries"), dict):
                raise ValueError("unknown cache format")
            return data["entries"]
        except (OSError, ValueError, AttributeError) as exc:  # JSONDecodeError is a ValueError
            logger.warning(
                "Embedding cache %s could not be read (%s); starting with an empty cache",
                self.path.name,
                exc.__class__.__name__,
            )
            return {}

    def save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp = tempfile.mkstemp(dir=self.path.parent, prefix=".embeddings-", suffix=".tmp")
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as f:
                json.dump({"version": CACHE_VERSION, "entries": self._entries}, f)
            os.replace(tmp, self.path)
        except BaseException:
            Path(tmp).unlink(missing_ok=True)
            raise

    def clear(self) -> None:
        self._entries = {}
        self.path.unlink(missing_ok=True)
