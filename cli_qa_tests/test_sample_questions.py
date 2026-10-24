"""Subtask 5 - the 3 sample questions (mocked Gemini), plus the evaluate tool.

Test 1: direct factual question     -> answer + correct page
Test 2: multi-page synthesis        -> 2+ correct pages
Test 3: unrelated question          -> "not contained in the document", no sources
"""

from qa_cli import evaluate
from qa_cli.evaluate import Check, judge, run_checks
from qa_cli.prompt import NOT_FOUND_MESSAGE

FACTUAL = "How does a binary search tree keep its keys ordered?"
MULTI = "Compare breadth-first search and depth-first search."
UNRELATED = "What is a good recipe for chocolate chip cookies?"


def test_1_factual_question_cites_the_right_page(session):
    r = session.ask(FACTUAL)
    assert r["found"] and r["pages"] == [13]
    assert "[Page 13]" in r["answer"] and r["sources"] == "Sources: Page 13"


def test_2_multi_page_question_cites_both_pages(session):
    r = session.ask(MULTI)
    assert r["found"] and r["pages"] == [17, 18]
    assert r["sources"] == "Sources: Pages 17, 18"


def test_3_unrelated_question_does_not_guess(session, gemini):
    r = session.ask(UNRELATED)
    assert not r["found"] and r["answer"] == NOT_FOUND_MESSAGE
    assert r["pages"] == [] and "none" in r["sources"]
    assert len(gemini.calls) == 1  # Gemini was asked, and refused


# --- evaluate tool -----------------------------------------------------------------
def test_run_checks_passes_all_three(session):
    out = []
    ok = run_checks(session, [Check("factual", FACTUAL), Check("multi-page", MULTI), Check("unrelated", UNRELATED)],
                    out=out.append, pause=0)
    text = "\n".join(out)
    assert ok and text.count("Result: PASS") == 3 and text.endswith("PASS")


def test_judge_catches_problems():
    slow = {"total_ms": 16000, "found": True, "pages": [1]}
    assert "took 16.0 s" in judge("factual", slow)[0]
    assert judge("unrelated", {"total_ms": 1, "found": True, "pages": [1]})
    assert judge("multi-page", {"total_ms": 1, "found": True, "pages": [3]})
    assert judge("factual", {"total_ms": 1, "found": False, "pages": []})
    assert judge("unrelated", {"total_ms": 1, "found": False, "pages": []}) == []


def test_run_checks_reports_failures(session, retriever):
    out = []
    retriever.error = RuntimeError("down")
    assert not run_checks(session, [Check("factual", FACTUAL)], out=out.append, pause=0)
    assert out[-1] == "FAIL"


def test_evaluate_main(session, capsys, monkeypatch):
    monkeypatch.setattr(evaluate, "PAUSE_SECONDS", 0)
    code = evaluate.main(["--doc-id", "course", "--factual", FACTUAL, "--multi-page", MULTI],
                         session_factory=lambda **kw: session)
    out = capsys.readouterr().out
    assert code == 0 and "Test 3 (unrelated)" in out and out.strip().endswith("PASS")


def test_evaluate_needs_3_questions(capsys):
    assert evaluate.main(["--doc-id", "c"], session_factory=lambda **kw: None) == 1
    assert "at least 3 questions" in capsys.readouterr().err
