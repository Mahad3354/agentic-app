"""SCRUM-89 / SCRUM-90 - quiz scoring, citations and grounding badges (no Streamlit needed)."""

from dataclasses import dataclass

import pytest

from fakes_ui import DOC, QUESTIONS
from study_ui import badge_markdown, citations_line, format_citation, grounding_status, option_labels, score_quiz
from study_ui.backend import DemoBackend


def test_all_correct():
    score = score_quiz(QUESTIONS, {1: "A) SYN, SYN-ACK, ACK", 2: "B) UDP"})
    assert (score.correct, score.total, score.percent, score.label) == (2, 2, 100, "2 / 2 (100%)")


def test_wrong_and_blank_answers_show_the_correct_answer_and_page():
    score = score_quiz(QUESTIONS, {1: "B) GET, POST", 2: None})
    assert score.correct == 0 and score.unanswered == 1 and score.percent == 0
    first = score.results[0]
    assert (first.your_answer, first.your_answer_text, first.correct_answer, first.correct_answer_text) == \
        ("B", "GET, POST", "A", "SYN, SYN-ACK, ACK")
    assert first.citation == {"document_name": DOC, "page_number": 1}
    assert score.results[1].your_answer is None and not score.results[1].is_correct


def test_score_accepts_question_objects_and_letters():
    @dataclass
    class Q:
        number: int
        question: str
        options: dict
        answer: str
        answer_text: str
        explanation: str
        source: dict

        def to_dict(self):
            return dict(self.__dict__)

    qs = [Q(**q) for q in QUESTIONS]
    assert score_quiz(qs, {1: "a", 2: "B"}).correct == 2
    assert option_labels(qs[0])[0] == "A) SYN, SYN-ACK, ACK"
    assert score_quiz([], {}).percent == 0


@pytest.mark.parametrize("grounding, text", [
    ({"status": "Grounded"}, ":green-background[✅ Grounded]"),
    ({"status": "Partially grounded"}, ":orange-background[⚠️ Partially grounded]"),
    ({"status": "Not grounded"}, ":red-background[❌ Not grounded]"),
    ({"grounded": True}, ":green-background[✅ Grounded]"),   # older checkers that only say True / False
    ({"grounded": False}, ":red-background[❌ Not grounded]"),
    (None, ":gray-background[ℹ️ Not checked]"),
])
def test_grounding_badges(grounding, text):
    assert badge_markdown(grounding) == text


def test_badge_accepts_result_objects():
    class Result:
        def to_dict(self):
            return {"status": "Partially grounded"}

    assert grounding_status(Result()) == "Partially grounded"


def test_citations_are_readable_and_not_repeated():
    cites = [{"document_name": DOC, "page_number": 3}, {"document_name": DOC, "page_number": 1},
             {"document_name": DOC, "page_number": 3}, {"document_name": "Data Structures.pdf", "page_number": 2}]
    assert citations_line(cites) == "Computer Networks.pdf p. 1, 3 · Data Structures.pdf p. 2"
    assert format_citation(cites[0]) == "📄 Computer Networks.pdf · page 3"


def test_demo_backend_works_without_key():
    demo = DemoBackend()
    assert demo.ask("What is the TCP handshake?")["grounding"]["status"] == "Grounded"
    assert demo.ask("best biryani?")["answer"] == "This information is not contained in the document."
    quiz = demo.make_quiz(demo.DOC, 3)
    assert quiz["status"] == "ok" and score_quiz(quiz["questions"], {1: "A", 2: "B", 3: "C"}).percent == 100
    assert demo.make_quiz(demo.DOC, 5)["status"] == "smaller"
