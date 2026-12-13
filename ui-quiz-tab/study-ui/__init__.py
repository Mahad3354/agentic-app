"""SCRUM-54 - Study Copilot UI: Chat, Summary and Quiz tabs (Streamlit)."""

from .backend import BackendError, DemoBackend, RealBackend
from .logic import (
    badge_markdown,
    citations_line,
    format_citation,
    grounding_status,
    option_labels,
    score_quiz,
    unique_citations,
)

__all__ = ["RealBackend", "DemoBackend", "BackendError", "badge_markdown", "citations_line", "format_citation",
           "grounding_status", "option_labels", "score_quiz", "unique_citations"]
