"""Subtask 3 - status, cited pages and warning shown with every answer (CLI text, Streamlit, orchestrator)."""

from types import SimpleNamespace

import pytest

from fakes_grounding import (
    CHUNKS,
    GROUNDED_ANSWER,
    NOT_GROUNDED_ANSWER,
    PARTIAL_ANSWER,
    FakeLibrary,
    ScriptedGemini,
    question,
    verdict,
)
from grounding_check import GroundingConfig, GroundingResult, HallucinationChecker, present_answer, status_line
from grounding_check.display import format_pages, render_grounding

PAGES = [{"document_name": "Computer Networks.pdf", "page_number": 3}, {"document_name": "Computer Networks.pdf", "page_number": 1},
         {"document_name": "Data Structures.pdf", "page_number": 2}]


def test_status_line_shows_status_score_and_pages():
    line = status_line(GroundingResult("Grounded", 1.0, PAGES))
    assert line == "✅ Grounded (score 1.00) | Sources: Computer Networks.pdf p.1, 3; Data Structures.pdf p.2"
    assert status_line({"status": "Not grounded", "score": 0.0, "cited_pages": []}).startswith("❌ Not grounded")
    assert status_line(GroundingResult("Not checked", method="disabled")) == "ℹ️ Not checked | Sources: none"
    assert status_line(GroundingResult("Not checked"), PAGES[:1]) == "ℹ️ Not checked | Retrieved pages: Computer Networks.pdf p.3"
    assert format_pages([]) == ""


def test_grounded_and_not_checked_answers_are_shown_as_they_are():
    assert present_answer("A.", {"status": "Grounded"}) == "A."
    assert present_answer("A.", {"status": "Not checked"}) == "A."


class FakeSt:
    def __init__(self):
        self.calls = []

    def __getattr__(self, name):
        return lambda text: self.calls.append((name, text))


@pytest.mark.parametrize("status, widget", [("Grounded", "success"), ("Partially grounded", "warning"),
                                            ("Not grounded", "error"), ("Not checked", "info")])
def test_streamlit_colour_per_status(status, widget):
    st = FakeSt()
    render_grounding(st, {"status": status, "score": 0.5, "cited_pages": PAGES[:1], "reason": "why"})
    assert st.calls[0][0] == widget and "Computer Networks.pdf p.3" in st.calls[0][1]
    assert st.calls[1] == ("caption", "why")
    assert render_grounding(FakeSt(), {"status": status}, show=False) is None


# --- with the orchestrator (included in this zip) ----------------------------------------------
orch_pkg = pytest.importorskip("orchestrator")


class Retriever:
    def retrieve(self, query, doc_filter=None):
        return SimpleNamespace(found=True, chunks=CHUNKS[:2])


def make_orch(answer, gemini_reply=None, **cfg):
    gemini = ScriptedGemini(*( [gemini_reply] if gemini_reply else []))
    checker = HallucinationChecker(gemini, GroundingConfig(**cfg))
    services = orch_pkg.Services(library=FakeLibrary(), retriever=Retriever(),
                                 answer_fn=lambda q, chunks: {"answer": answer, "found": True, "pages": [1]},
                                 summarizer=SimpleNamespace(summarize=lambda **kw: "s"), quiz=SimpleNamespace(),
                                 grounding=checker)
    return orch_pkg.orchestrator_from_services(services), gemini


def test_every_answer_carries_status_and_pages_through_the_orchestrator():
    orch, _ = make_orch(GROUNDED_ANSWER)
    turn = orch.handle("What is the TCP three-way handshake?")
    assert turn.grounding["status"] == "Grounded" and turn.grounding["cited_pages"][0]["page_number"] == 1
    from orchestrator.cli import format_turn

    assert "Grounding: ✅ Grounded (score 1.00) | Sources: Computer Networks.pdf p.1" in "\n".join(format_turn(turn))


def test_not_grounded_answer_is_shown_as_a_warning_not_a_fact():
    orch, _ = make_orch(NOT_GROUNDED_ANSWER)
    turn = orch.handle("What is the TCP three-way handshake?")
    assert turn.grounding["status"] == "Not grounded"
    assert turn.text.startswith("❌ Not grounded") and "> Quantum routers" in turn.text


def test_partial_answer_lists_what_is_not_supported():
    orch, gemini = make_orch(PARTIAL_ANSWER, verdict("partially_grounded", ["S1"], ["TCP was invented in 1974"]))
    turn = orch.handle("What is the TCP three-way handshake?")
    assert turn.grounding["status"] == "Partially grounded" and "TCP was invented in 1974" in turn.text
    assert len(gemini.calls) == 1


def test_turned_off_shows_not_checked_and_no_warning():
    orch, gemini = make_orch(NOT_GROUNDED_ANSWER, enabled=False)
    turn = orch.handle("What is the TCP three-way handshake?")
    assert turn.grounding["status"] == "Not checked" and turn.text == NOT_GROUNDED_ANSWER and gemini.calls == []
    from orchestrator.cli import format_turn

    assert "Not checked | Retrieved pages: Computer Networks.pdf" in "\n".join(format_turn(turn))


def test_streamlit_render_sources_uses_the_status_box():
    from orchestrator.ui import render_sources

    orch, _ = make_orch(GROUNDED_ANSWER)
    st = FakeSt()
    render_sources(st, orch.handle("What is the TCP three-way handshake?"))
    assert st.calls[0][0] == "success"


def test_question_helper_builds_quiz_questions():
    assert question(1, "a b c", CHUNKS[0]).source["page_number"] == 1
