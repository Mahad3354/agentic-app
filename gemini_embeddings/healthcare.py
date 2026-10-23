"""SUBTASK 1 - Healthcheck: one small generation call + one embedding call.

    python healthcheck.py
    python -m gemini_embeddings.healthcheck

Prints one line per check, then PASS or FAIL. Exit code 0 = PASS, 1 = FAIL.
Never prints the API key (only its last 4 characters).
"""

from __future__ import annotations

import sys
import time
from typing import Callable, Optional

from .client import GeminiApiError, GeminiClient
from .config import ConfigError, Settings, load_settings


def run_healthcheck(
    settings: Optional[Settings] = None,
    client=None,
    out: Callable[[str], None] = print,
) -> bool:
    try:
        settings = settings or load_settings()
    except ConfigError as exc:
        out(f"Config      FAIL  {exc}")
        out("FAIL")
        return False
    out(f"Config      OK    key {settings.masked_key}")

    client = client or GeminiClient(settings)
    ok = True

    start = time.perf_counter()
    try:
        client.generate("Reply with the single word OK.")
        out(f"Generation  OK    {settings.generation_model} ({time.perf_counter() - start:.1f}s)")
    except GeminiApiError as exc:
        ok = False
        out(f"Generation  FAIL  {exc}")

    start = time.perf_counter()
    try:
        vector = client.embed(["healthcheck"])[0]
        if len(vector) != settings.embedding_dim:
            raise GeminiApiError(
                f"expected {settings.embedding_dim} dimensions, got {len(vector)}"
            )
        out(
            f"Embedding   OK    {settings.embedding_model}, {len(vector)} dims "
            f"({time.perf_counter() - start:.1f}s)"
        )
    except GeminiApiError as exc:
        ok = False
        out(f"Embedding   FAIL  {exc}")

    out("PASS" if ok else "FAIL")
    return ok


def main() -> int:
    return 0 if run_healthcheck() else 1


if __name__ == "__main__":
    sys.exit(main())
