"""CLI tests (mocked Gemini)."""

import json

from fakes_quiz import FakeLibrary, ScriptedGemini, course_chunks
from quiz_agent import QuizAgent, cli


def test_prints_questions_then_answers_with_sources(quiz_agent, capsys):
    assert cli.main(["--doc", "Data Structures.pdf"], agent=quiz_agent) == 0
    out = capsys.readouterr().out
    questions, answers = out.split("Answers")
    assert questions.count("   A) ") == 5 and "Source:" not in questions  # answers hidden until the end
    assert answers.count("Source: Data Structures.pdf, page ") == 5 and answers.count("Why: ") == 5
    assert "Generated 5 question(s) in" in out and "using 1 Gemini call(s)" in out


def test_json_output(quiz_agent, capsys):
    assert cli.main(["--doc", "Computer Networks.pdf", "-n", "3", "--json"], agent=quiz_agent) == 0
    data = json.loads(capsys.readouterr().out)
    assert data["status"] == "ok" and len(data["questions"]) == 3
    assert data["questions"][0]["source"]["document_name"] == "Computer Networks.pdf"


def test_not_enough_content_exit_2(capsys):
    agent = QuizAgent(FakeLibrary(course_chunks({"Tiny.pdf": ["Title only."]}, realistic=False)), ScriptedGemini())
    assert cli.main(["--doc", "Tiny.pdf"], agent=agent) == 2
    assert "Not enough content" in capsys.readouterr().out


def test_malformed_twice_exit_1_with_message(quiz_library, capsys):
    agent = QuizAgent(quiz_library, ScriptedGemini("x", "y"))
    assert cli.main(["--doc", "Data Structures.pdf"], agent=agent) == 1
    assert "invalid quiz twice" in capsys.readouterr().out


def test_unknown_document_is_one_error_line(quiz_agent, capsys):
    assert cli.main(["--doc", "Nope.pdf"], agent=quiz_agent) == 1
    err = capsys.readouterr().err
    assert err.startswith("ERROR: Document 'Nope.pdf' is not in the library") and "Traceback" not in err
