"""Hallucination check. Subtasks 1 + 2 (config, similarity, verifier) add their imports here."""
"""Hallucination check: is each answer (and quiz question) supported by the source text?"""

import logging

from .config import (
    GROUNDED,
    NOT_CHECKED,
    NOT_GROUNDED,
    PARTIAL,
    STATUSES,
    GroundingConfig,
    GroundingConfigError,
    GroundingResult,
)
from .display import present_answer, render_grounding, status_line
from .similarity import lexical_check
from .verifier import HallucinationChecker, VerifiedQuiz, checker_from_settings, gemini_json_generator

logging.getLogger("grounding_check").addHandler(logging.NullHandler())

__all__ = [
    "GROUNDED", "PARTIAL", "NOT_GROUNDED", "NOT_CHECKED", "STATUSES",
    "GroundingConfig", "GroundingConfigError", "GroundingResult",
    "HallucinationChecker", "VerifiedQuiz", "checker_from_settings", "gemini_json_generator",
    "lexical_check", "present_answer", "status_line", "render_grounding",
]
