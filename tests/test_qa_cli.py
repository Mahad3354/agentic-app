"""Subtask 2 + 3 tests - REPL loop, clean exit, error boundary, one-shot mode."""

import pytest

from fakes_qa import rate_limit_error
from qa_cli import cli
from qa_cli.errors import GENERIC_MESSAGE, RATE_LIMIT_MESSAGE


def scripted_input(*lines):
    """input() replacement: returns lines in order; an exception in the list is raised."""
    queue = list(lines)

    def fake_input(prompt=""):
        item = queue.pop(0)
        if isinstance(item, BaseException) or (isinstance(item, type) and issubclass(item, BaseException)):
            raise item
        return item

    return fake_input


def run_repl(session, *lines):
    out = []
    code = cli.repl(session, scripted_input(*lines), out.append)
    return code, "\n".join(out)


# --- REPL -----------------------------------------------------------------------
def test_banner_shows_active_document(session):
    assert "document: course" in cli.banner(session) and "pages 1-20" in cli.banner(session)


def test_sequential_questions_without_restart(session, retriever):
    code, text = run_repl(session, "What pivot does quicksort partition around?",
                          "How are collisions handled in a hash table?", "exit")
    assert code == 0
    assert retriever.questions == ["What pivot does quicksort partition around?",
                                   "How are collisions handled in a hash table?"]
    assert text.count("Answer:") == 2 and "Sources: Page 11" in text and "Sources: Page 12" in text


@pytest.mark.parametrize("word", ["exit", "EXIT", "Quit", "  exit  "])
def test_exit_words_close_cleanly_with_code_0(session, word):
    code, text = run_repl(session, word)
    assert code == 0 and text.endswith("Goodbye.")


@pytest.mark.parametrize("signal", [KeyboardInterrupt, EOFError])
def test_ctrl_c_and_ctrl_d_close_cleanly(session, signal):
    code, text = run_repl(session, signal)
    assert code == 0 and "Goodbye." in text and "Traceback" not in text


def test_ctrl_c_while_answering_closes_cleanly(session, retriever):
    retriever.error = KeyboardInterrupt()
    code, text = run_repl(session, "What is a heap?")
    assert code == 0 and text.endswith("Goodbye.")


def test_blank_lines_are_ignored(session, retriever):
    code, _ = run_repl(session, "", "   ", "exit")
    assert code == 0 and retriever.questions == []


def test_rate_limit_shows_friendly_message_then_reprompts(session, retriever, gemini):
    calls = {"n": 0}
    original = session.generate

    def flaky(system, prompt):
        calls["n"] += 1
        if calls["n"] == 1:
            raise rate_limit_error()
        return original(system, prompt)

    session.generate = flaky
    code, text = run_repl(session, "What is a heap?", "What is a heap?", "exit")
    assert code == 0
    assert RATE_LIMIT_MESSAGE in text and text.count("Answer:") == 1  # second try worked
    assert "Traceback" not in text and "ClientError" not in text


def test_any_unexpected_error_keeps_the_session_alive(session, retriever):
    retriever.error = RuntimeError("boom")
    code, text = run_repl(session, "q1", "q2", "exit")
    assert code == 0 and text.count(GENERIC_MESSAGE) == 2


def test_answer_output_format(session):
    _, text = run_repl(session, "How does breadth-first search use a queue?", "exit")
    assert "\nAnswer:\n  " in text and "Sources: Page" in text and "(answered in" in text


# --- main() -----------------------------------------------------------------------
def factory_for(session):
    def factory(doc_id=None, pdf=None, index_root=None):
        factory.args = (doc_id, pdf, index_root)
        return session
    return factory


def test_main_interactive(session):
    out = []
    code = cli.main(["--doc-id", "course"], factory_for(session), scripted_input("What is a heap?", "quit"), out.append)
    assert code == 0 and any("Sources:" in line for line in out)


def test_main_one_shot_query(session):
    out = []
    code = cli.main(["--doc-id", "course", "--query", "What is quicksort pivot partition?"], factory_for(session),
                    scripted_input(), out.append)
    assert code == 0 and "Sources: Page 11" in "\n".join(out)


def test_main_one_shot_failure_exit_1(session, retriever):
    retriever.error = rate_limit_error()
    out = []
    assert cli.main(["--doc-id", "c", "--query", "q"], factory_for(session), scripted_input(), out.append) == 1
    assert out == [RATE_LIMIT_MESSAGE]


def test_main_startup_error_is_one_line(capsys):
    class ConfigError(Exception):
        pass

    def broken(**kwargs):
        raise ConfigError("GEMINI_API_KEY is not set. Copy .env.example to .env")

    assert cli.main(["--doc-id", "x"], broken, scripted_input(), print) == 1
    err = capsys.readouterr().err
    assert err.strip() == "ERROR: GEMINI_API_KEY is not set. Copy .env.example to .env"


def test_main_passes_pdf_and_index_root(session):
    factory = factory_for(session)
    cli.main(["--pdf", "Lecture 1.pdf", "--index-root", "idx"], factory, scripted_input("exit"), lambda s: None)
    assert factory.args == (None, "Lecture 1.pdf", "idx")
