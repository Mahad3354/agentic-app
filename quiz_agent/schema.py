"""The agreed JSON quiz format, and the parser that checks what Gemini returns.

Gemini is asked to return (and is constrained by QUIZ_JSON_SCHEMA to):

    {"questions": [
        {"question": "...", "options": ["...", "...", "...", "..."],
         "answer": "B", "explanation": "one line", "source_id": "S3"}
    ]}

source_id must be one of the [S1]..[Sn] labels of the chunks we sent, and we map
it back to the real document name and page ourselves. So every citation points at
a chunk Gemini was actually given, and a question citing anything else is dropped.

The quiz the app receives (Question.to_dict()):

    {"number": 1, "question": "...", "options": {"A": "...", "B": "...", "C": "...", "D": "..."},
     "answer": "B", "answer_text": "...", "explanation": "...",
     "source": {"document_name": "Lecture 1.pdf", "page_number": 3, "chunk_id": "..."}}
"""

from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass
from typing import Mapping, Optional

LETTERS = ("A", "B", "C", "D")
MAX_EXPLANATION_CHARS = 200

QUIZ_JSON_SCHEMA = {
    "type": "object",
    "properties": {
        "questions": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "question": {"type": "string"},
                    "options": {"type": "array", "items": {"type": "string"}, "minItems": 4, "maxItems": 4},
                    "answer": {"type": "string", "enum": list(LETTERS)},
                    "explanation": {"type": "string"},
                    "source_id": {"type": "string"},
                },
                "required": ["question", "options", "answer", "explanation", "source_id"],
            },
        }
    },
    "required": ["questions"],
}


class QuizFormatError(Exception):
    """Gemini's reply is not a usable quiz (bad JSON or no valid question)."""


@dataclass
class Question:
    number: int
    question: str
    options: dict  # {"A": ..., "B": ..., "C": ..., "D": ...}
    answer: str  # "A".."D"
    answer_text: str
    explanation: str
    source: dict  # {"document_name", "page_number", "chunk_id"}

    def to_dict(self) -> dict:
        return asdict(self)


def _strip_fences(text: str) -> str:
    text = text.strip()
    match = re.match(r"^```(?:json)?\s*(.*?)\s*```$", text, re.DOTALL | re.IGNORECASE)
    return match.group(1) if match else text


def _one_line(text: str) -> str:
    line = " ".join(str(text).split())
    return line if len(line) <= MAX_EXPLANATION_CHARS else line[: MAX_EXPLANATION_CHARS - 3].rstrip() + "..."


def _answer_letter(answer, options: list) -> Optional[str]:
    """'B', 'b', 'B)', 'B. text', 1 (index) or the option text itself -> 'B'."""
    if isinstance(answer, int) and 0 <= answer < 4:
        return LETTERS[answer]
    text = str(answer or "").strip()
    match = re.match(r"^\(?([A-Da-d])\)?(?:[.):\s]|$)", text)
    if match:
        return match.group(1).upper()
    for letter, option in zip(LETTERS, options):
        if text.lower() == option.lower():
            return letter
    return None


def _check_question(raw, sources: Mapping[str, dict]) -> Optional[dict]:
    """A cleaned question dict, or None if it breaks a rule."""
    if not isinstance(raw, dict):
        return None
    question = " ".join(str(raw.get("question") or "").split())
    options = raw.get("options")
    explanation = _one_line(raw.get("explanation") or "")
    source = sources.get(str(raw.get("source_id") or "").strip().strip("[]"))
    if not question or not explanation or source is None:
        return None
    if not isinstance(options, list) or len(options) != 4:
        return None
    options = [" ".join(str(o).split()) for o in options]
    options = [re.sub(r"^[A-Da-d][.)]\s+", "", o) for o in options]  # drop "A) " prefixes
    if any(not o for o in options) or len({o.lower() for o in options}) != 4:
        return None
    letter = _answer_letter(raw.get("answer"), options)
    if letter is None:
        return None
    return {"question": question, "options": options, "answer": letter, "explanation": explanation, "source": source}


def parse_quiz(text: str, sources: Mapping[str, dict], limit: int) -> tuple[list[Question], int]:
    """Parse Gemini's reply. Returns (valid questions up to `limit`, number dropped).

    sources maps "S1".. -> {"document_name", "page_number", "chunk_id"}.
    Raises QuizFormatError when the reply is not JSON, has the wrong shape, or has
    no valid question at all (the caller retries once).
    """
    try:
        data = json.loads(_strip_fences(text or ""))
    except (json.JSONDecodeError, TypeError):
        raise QuizFormatError("Gemini's reply was not valid JSON") from None
    items = data.get("questions") if isinstance(data, dict) else data if isinstance(data, list) else None
    if not isinstance(items, list):
        raise QuizFormatError("Gemini's reply has no 'questions' list")

    valid, seen, dropped = [], set(), 0
    for raw in items:
        q = _check_question(raw, sources)
        if q is None or q["question"].lower() in seen:
            dropped += 1
            continue
        seen.add(q["question"].lower())
        valid.append(q)
    if not valid:
        raise QuizFormatError("Gemini's reply contained no valid question")

    questions = [
        Question(number=n, question=q["question"], options=dict(zip(LETTERS, q["options"])), answer=q["answer"],
                 answer_text=q["options"][LETTERS.index(q["answer"])], explanation=q["explanation"],
                 source=dict(q["source"]))
        for n, q in enumerate(valid[:limit], start=1)
    ]
    return questions, dropped + max(0, len(valid) - limit)
