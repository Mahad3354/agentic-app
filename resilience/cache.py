"""Disk cache for Gemini responses (summaries, quizzes, embeddings) to save free-tier quota.

Key = sha256 of (kind, model, every parameter, the full prompt / text). Same input -> no API call.
Turn off with GEMINI_CACHE=off in .env. Delete the folder .cache/gemini to clear it.
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import Any, Optional


class ResponseCache:
    def __init__(self, directory: str | os.PathLike = ".cache/gemini", enabled: bool = True):
        self.directory = Path(directory)
        self.enabled = enabled
        self.hits = self.misses = 0

    @staticmethod
    def make_key(kind: str, model: str, **params: Any) -> str:
        blob = json.dumps({"kind": kind, "model": model, **params}, sort_keys=True, default=str, ensure_ascii=False)
        return f"{kind}-{hashlib.sha256(blob.encode('utf-8')).hexdigest()[:40]}"

    def _path(self, key: str) -> Path:
        return self.directory / key[:len(key.split('-')[0])] / f"{key}.json"

    def get(self, key: str) -> Optional[Any]:
        if not self.enabled:
            return None
        try:
            value = json.loads(self._path(key).read_text(encoding="utf-8"))["value"]
        except (OSError, ValueError, KeyError):
            self.misses += 1
            return None
        self.hits += 1
        return value

    def set(self, key: str, value: Any) -> None:
        if not self.enabled or value in (None, "", []):
            return
        path = self._path(key)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps({"value": value}, ensure_ascii=False), encoding="utf-8")
        os.replace(tmp, path)
