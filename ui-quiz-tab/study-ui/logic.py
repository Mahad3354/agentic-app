"""Pure functions behind the UI (no Streamlit here, so they are easy to test).

SCRUM-89: quiz scoring          SCRUM-90: citations + grounding badges
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterable, Optional

GROUNDED, PARTIAL, NOT_GROUNDED, NOT_CHECKED = "Grounded", "Partially grounded", "Not grounded", "Not checked"
BADGES = {  # status -> (icon, Streamlit colour)
    GROUNDED: ("✅", "green"),
    PARTIAL: ("⚠️", "orange"),
    NOT_GROUNDED: ("❌", "red"),
    NOT_CHECKED: ("ℹ️", "gray"),
}


# ---- grounding badge (SCRUM-90) -------------------------------------------------------------------
def grounding_status(grounding) -> str:
    """Status text from any checker result: {"status": ...}, {"grounded": True/False}, or None."""
    if grounding is None:
        return NOT_CHECKED
    if hasattr(grounding, "to_dict"):
        grounding = grounding.to_dict()
    status = grounding.get("status")
    if status in BADGES:
        return status
    return {True: GROUNDED, False: NOT_GROUNDED}.get(grounding.get("grounded"), NOT_CHECKED)


def badge_markdown(grounding) -> str:
    """Coloured badge for st.markdown, e.g. ':green-background[✅ Grounded]'."""
    status = grounding_status(grounding)
    icon, colour = BADGES[status]
    return f":{colour}-background[{icon} {status}]"


# ---- citations (SCRUM-90) -------------------------------------------------------------------------
def unique_citations(items: Iterable[dict]) -> list[dict]:
    """[{document_name, page_number}] without repeats, sorted by document then page."""
    seen = set()
    for c in items or []:
        name = c.get("document_name") or c.get("source", {}).get("document_name") or "Document"
        page = c.get("page_number") or c.get("source", {}).get("page_number")
        seen.add((name, int(page) if page is not None else 0))
    return [{"document_name": n, "page_number": p} for n, p in sorted(seen)]


def format_citation(citation: dict) -> str:
    page = citation.get("page_number")
    return f"📄 {citation.get('document_name', 'Document')} · page {page}" if page else f"📄 {citation.get('document_name')}"


def citations_line(citations: Iterable[dict]) -> str:
    """'Data Structures.pdf p. 1, 3 · Networks.pdf p. 2'"""
    by_doc: dict[str, list[int]] = {}
    for c in unique_citations(citations):
        by_doc.setdefault(c["document_name"], []).append(c["page_number"])
    return " · ".join(f"{doc} p. {', '.join(str(p) for p in pages)}" for doc, pages in by_doc.items())


# ---- quiz scoring (SCRUM-89) ----------------------------------------------------------------------
@dataclass
class QuestionResult:
    number: int
    question: str
    your_answer: Optional[str]
    your_answer_text: str
    correct_answer: str
    correct_answer_text: str
    is_correct: bool
    explanation: str
    citation: dict


@dataclass
class QuizScore:
    correct: int
    total: int
    unanswered: int
    results: list = field(default_factory=list)

    @property
    def percent(self) -> int:
        return round(100 * self.correct / self.total) if self.total else 0

    @property
    def label(self) -> str:
        return f"{self.correct} / {self.total} ({self.percent}%)"


def _q(q) -> dict:
    return q if isinstance(q, dict) else q.to_dict()


def score_quiz(questions: Iterable, answers: dict) -> QuizScore:
    """answers: {question number: "A".."D" or None}. Unanswered counts as wrong."""
    results = []
    for raw in questions:
        q = _q(raw)
        number = int(q["number"])
        mine = answers.get(number)
        letter = mine[0].upper() if mine else None  # accept "B" or "B) text"
        correct = str(q["answer"]).strip().upper()[:1]
        results.append(QuestionResult(
            number=number, question=q["question"], your_answer=letter,
            your_answer_text=q["options"].get(letter, "") if letter else "",
            correct_answer=correct, correct_answer_text=q.get("answer_text") or q["options"].get(correct, ""),
            is_correct=letter == correct, explanation=q.get("explanation", ""),
            citation=unique_citations([q.get("source") or {}])[0]))
    return QuizScore(sum(r.is_correct for r in results), len(results),
                     sum(r.your_answer is None for r in results), results)


def option_labels(question) -> list[str]:
    """['A) Stack', 'B) Queue', ...] for st.radio."""
    return [f"{k}) {v}" for k, v in sorted(_q(question)["options"].items())]
