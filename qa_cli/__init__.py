"""Command-line Q&A over one indexed PDF, with answers grounded in the document."""

import logging

from .answer import GenerationError, gemini_generator, generate_grounded_answer
from .errors import RATE_LIMIT_MESSAGE, friendly_error
from .prompt import NOT_FOUND_MESSAGE, SYSTEM_PROMPT, build_prompt
from .session import QASession, StartupError, open_session

logging.getLogger("qa_cli").addHandler(logging.NullHandler())

__all__ = [
    "generate_grounded_answer",
    "gemini_generator",
    "GenerationError",
    "QASession",
    "open_session",
    "StartupError",
    "friendly_error",
    "build_prompt",
    "SYSTEM_PROMPT",
    "NOT_FOUND_MESSAGE",
    "RATE_LIMIT_MESSAGE",
]
