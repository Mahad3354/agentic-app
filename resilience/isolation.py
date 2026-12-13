"""SUBTASK 3 (SCRUM-86) - a failure in one agent never stops the rest of the app.

    outcome = run_agent("Quiz agent", quiz.generate_quiz, document="Networks.pdf")
    if outcome.ok: use outcome.value      else: show outcome.message (friendly, no stack trace)
"""

from __future__ import annotations

import functools
import logging
from dataclasses import dataclass
from typing import Any, Callable, Optional

from .errors import GeminiError, MissingKeyError, RateLimitError, classify, friendly_message
from .safe_log import LOGGER_NAME

logger = logging.getLogger(LOGGER_NAME)


@dataclass
class AgentOutcome:
    agent: str
    ok: bool
    value: Any = None
    message: str = ""
    error_type: Optional[str] = None  # e.g. "RateLimitError"

    @property
    def needs_setup(self) -> bool:
        return self.error_type in ("MissingKeyError", "InvalidKeyError", "ConfigError")

    @property
    def is_rate_limit(self) -> bool:
        return self.error_type == "RateLimitError"


def _error_type(exc: Exception) -> str:
    """The GeminiError class name for API problems, or the exception's own name for other bugs."""
    if isinstance(exc, GeminiError) or type(exc).__name__ == "ConfigError":
        return type(exc).__name__
    if "GEMINI_API_KEY" in str(exc):
        return MissingKeyError.__name__
    known = classify(exc)
    return type(known).__name__ if type(known) is not GeminiError else type(exc).__name__


def run_agent(agent: str, fn: Callable, *args, **kwargs) -> AgentOutcome:
    """Call fn(*args, **kwargs). Never raises (except Ctrl+C): errors become a friendly message."""
    try:
        return AgentOutcome(agent, True, fn(*args, **kwargs))
    except (KeyboardInterrupt, SystemExit):
        raise
    except Exception as exc:
        error_type = _error_type(exc)
        api_problem = isinstance(exc, GeminiError) or error_type != type(exc).__name__ or error_type == "ConfigError"
        if api_problem:
            message = friendly_message(exc)
        else:  # an unexpected bug inside the agent: log its type, keep the app running
            message = f"The {agent} hit a problem and was skipped. The rest of the app still works."
        logger.error("%s failed: %s", agent, error_type)
        return AgentOutcome(agent, False, None, message, error_type)


def isolated(agent: str):
    """Decorator version: @isolated("Summary agent") -> the function returns an AgentOutcome."""

    def wrap(fn):
        @functools.wraps(fn)
        def inner(*args, **kwargs):
            return run_agent(agent, fn, *args, **kwargs)

        return inner

    return wrap


__all__ = ["AgentOutcome", "run_agent", "isolated", "RateLimitError"]
