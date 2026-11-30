"""Quiz generator agent: cited multiple-choice quizzes from the student's documents."""

import logging

from .agent import (
    ERROR,
    NOT_ENOUGH,
    NOT_ENOUGH_MESSAGE,
    OK,
    SMALLER,
    QuizAgent,
    QuizError,
    QuizResult,
    gemini_quiz_generator,
)
from .schema import QUIZ_JSON_SCHEMA, Question, QuizFormatError, parse_quiz

logging.getLogger("quiz_agent").addHandler(logging.NullHandler())

__all__ = [
    "QuizAgent",
    "QuizResult",
    "QuizError",
    "Question",
    "QuizFormatError",
    "parse_quiz",
    "gemini_quiz_generator",
    "QUIZ_JSON_SCHEMA",
    "OK",
    "SMALLER",
    "NOT_ENOUGH",
    "ERROR",
    "NOT_ENOUGH_MESSAGE",
]
