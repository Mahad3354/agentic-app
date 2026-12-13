"""Errors are written to logs/app.log with the API key removed."""

from __future__ import annotations

import logging
import os
import re
from pathlib import Path
from typing import Iterable

KEY_PATTERN = re.compile(r"AIza[0-9A-Za-z_\-]{20,}")
LOGGER_NAME = "resilience"


def redact(text: str, secrets: Iterable[str] = ()) -> str:
    text = str(text)
    for s in secrets:
        if s and len(s) >= 8:
            text = text.replace(s, "***")
    text = re.sub(r"(key=)[^&\s\"']+", r"\1***", text)
    return KEY_PATTERN.sub("AIza***", text)


class RedactingFilter(logging.Filter):
    def __init__(self, secrets: Iterable[str] = ()):
        super().__init__()
        self.secrets = [s for s in secrets if s]

    def filter(self, record: logging.LogRecord) -> bool:
        message = redact(record.getMessage(), self.secrets)
        record.msg, record.args = message, ()
        if record.exc_info:  # keep the error type, drop the traceback (it can contain request URLs)
            record.msg = f"{message} [{record.exc_info[0].__name__}]"
            record.exc_info, record.exc_text = None, None
        return True


def setup_error_log(path: str | os.PathLike = "logs/app.log", secrets: Iterable[str] = (), level=logging.INFO):
    """Adds one file handler (once) to the 'resilience' logger. Returns the log path."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger(LOGGER_NAME)
    logger.setLevel(level)
    for h in logger.handlers:
        if isinstance(h, logging.FileHandler) and Path(h.baseFilename) == path.resolve():
            h.filters = [RedactingFilter(secrets)]
            return path
    handler = logging.FileHandler(path, encoding="utf-8")
    handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s"))
    handler.addFilter(RedactingFilter(secrets))
    logger.addHandler(handler)
    return path
