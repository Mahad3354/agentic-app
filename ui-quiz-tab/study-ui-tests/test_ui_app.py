"""SCRUM-88 / SCRUM-91 - the real Streamlit page, run headless with a fake backend."""

from pathlib import Path

import pytest

from fakes_ui import FakeBackend

testing = pytest.importorskip("streamlit.testing.v1")
APP = str(Path(__file__).resolve().parent.parent / "app.py")


def start(backend=None):
    at = testing.AppTest.from_file(APP, default_timeout=30)
    at.session_state["backend"] = backend or FakeBackend()
    return at.run()


def test_app_starts_with_three_tabs_and_instructions():
    at = start()
    assert not at.exception
    assert [t.label for t in at.tabs] == ["💬 Chat", "📝 Summary", "🧠 Quiz"]
    assert any("How to use" in m.value for m in at.sidebar.markdown)
    assert at.sidebar.selectbox[0].options == ["All documents", "Computer Networks.pdf", "Data Structures.pdf"]


def test_chat_answer_has_badge_and_citations():
    at = start()
    at.chat_input[0].set_value("What is the TCP handshake?").run()
    text = " ".join(m.value for m in at.markdown)
    assert "three-way handshake" in text and ":green-background[✅ Grounded]" in text
    assert any("Computer Networks.pdf p. 1" in c.value for c in at.caption)


def test_not_grounded_badge_shown():
    at = start(FakeBackend(grounding="Not grounded"))
    at.chat_input[0].set_value("Who invented TCP?").run()
    assert any(":red-background[❌ Not grounded]" in m.value for m in at.markdown)


def test_summary_tab():
    at = start()
    at.button(key="summarise").click().run()
    assert any("TCP is reliable" in m.value for m in at.markdown)


def test_quiz_generate_answer_submit_and_score():
    backend = FakeBackend()
    at = start(backend)
    at.number_input(key="quiz_count").set_value(2)
    at.button(key="generate_quiz").click().run()
    assert len(at.radio) == 2
    at.radio[0].set_value("A) SYN, SYN-ACK, ACK")
    at.radio[1].set_value("A) TCP")
    at.button[-1].click().run()  # Submit answers (form button)
    assert at.metric[0].value == "1 / 2 (50%)"
    text = " ".join(m.value for m in at.markdown)
    assert "Correct answer: **B) UDP**" in text and "Your answer: A TCP" in text
    assert any("📄 Computer Networks.pdf · page 2" in c.value for c in at.caption)


def test_one_failing_agent_does_not_crash_the_app():
    at = start(FakeBackend(fail={"make_quiz"}))
    at.button(key="generate_quiz").click().run()
    assert not at.exception and at.warning  # friendly message instead of a stack trace
    at.chat_input[0].set_value("What is TCP?").run()  # chat still works
    assert any("three-way handshake" in m.value for m in at.markdown)
