"""Subtask 3 - status, cited pages and warning shown with every answer.

Works on its own: uses the agreed checker result dict, no Gemini calls.
"""

from types import SimpleNamespace

import pytest

from grounding_check.display import format_pages, present_answer, render_grounding, status_line

PAGES = [{"document_name": "Computer Networks.pdf", "page_number": 3},
         {"document_name": "Computer Networks.pdf", "page_number": 1},
         {"document_name": "Data Structures.pdf", "page_number": 2}]
CHUNKS = [{"chunk_id": "cn_p1_c0", "doc_id": "cn", "document_name": "Computer Networks.pdf", "page_number": 1,
           "text": "TCP opens a connection with a three-way handshake: SYN, SYN-ACK, ACK."}]
ANSWER = "TCP opens a connection with a three-way handshake [Page 1]."
MADE_UP = "Quantum routers teleport packets between galaxies."


def result(status, score=None, pages=(), unsupported=(), reason=""):
    return {"status": status, "score": score, "cited_pages": list(pages), "unsupported": list(unsupported),
            "reason": reason, "grounded": status == "Grounded"}


# --- status line -------------------------------------------------------------------------------
def test_status_line_shows_status_score_and_pages():
    assert status_line(result("Grounded", 1.0, PAGES)) == \
        "✅ Grounded (score 1.00) | Sources: Computer Networks.pdf p.1, 3; Data Structures.pdf p.2"
    assert status_line(result("Partially grounded", 0.5, PAGES[:1])).startswith("⚠️ Partially grounded (score 0.50)")
    assert status_line(result("Not grounded", 0.0)) == "❌ Not grounded (score 0.00) | Sources: none"


def test_not_checked_shows_the_retrieved_pages_instead():
    assert status_line(result("Not checked")) == "ℹ️ Not checked | Sources: none"
    assert status_line(result("Not checked"), PAGES[:1]) == "ℹ️ Not checked | Retrieved pages: Computer Networks.pdf p.3"
    assert format_pages([]) == ""


def test_object_with_to_dict_also_works():
    obj = SimpleNamespace(to_dict=lambda: result("Grounded", 1.0, PAGES[:1]))
    assert status_line(obj).startswith("✅ Grounded")


# --- the answer text ---------------------------------------------------------------------------
def test_grounded_and_not_checked_answers_are_shown_as_they_are():
    assert present_answer(ANSWER, result("Grounded", 1.0)) == ANSWER
    assert present_answer(ANSWER, result("Not checked")) == ANSWER


def test_not_grounded_answer_is_a_warning_not_a_fact():
    shown = present_answer(MADE_UP, result("Not grounded", 0.0))
    assert shown.startswith("❌ Not grounded: this answer is NOT supported by your documents.")
    assert "Unverified answer:\n> Quantum routers" in shown


def test_partial_answer_lists_what_is_not_supported():
    shown = present_answer(ANSWER, result("Partially grounded", 0.5, unsupported=["TCP was invented in 1974"]))
    assert shown.startswith(ANSWER) and "⚠️ Partially grounded" in shown and "  - TCP was invented in 1974" in shown


# --- Streamlit -----------------------------------------------------------------------------------
class FakeSt:
    def __init__(self):
        self.calls = []

    def __getattr__(self, name):
        return lambda text: self.calls.append((name, text))


@pytest.mark.parametrize("status, widget", [("Grounded", "success"), ("Partially grounded", "warning"),
                                            ("Not grounded", "error"), ("Not checked", "info")])
def test_streamlit_colour_per_status(status, widget):
    st = FakeSt()
    render_grounding(st, result(status, 0.5, PAGES[:1], reason="why"))
    assert st.calls[0][0] == widget and "Computer Networks.pdf p.3" in st.calls[0][1]
    assert st.calls[1] == ("caption", "why")
    assert render_grounding(FakeSt(), result(status), show=False) is None
