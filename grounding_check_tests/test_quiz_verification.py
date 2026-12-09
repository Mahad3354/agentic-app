"""Subtask 2 - quiz questions are checked against their cited page (1 Gemini call per quiz at most)."""

import json

from fakes_grounding import CHUNKS, FakeLibrary, FakeQuizAgent, ScriptedGemini, question
from grounding_check import GroundingConfig, HallucinationChecker, VerifiedQuiz
from grounding_check.verifier import QUIZ_SCHEMA

TCP, UDP, STACK = CHUNKS
GOOD = [question(1, "TCP opens a connection with a three-way handshake", TCP),
        question(2, "UDP is connectionless and does not guarantee delivery", UDP)]
WRONG_PAGE = question(3, "A stack is a last-in first-out structure", UDP)  # cites the UDP page: unsupported


def verified(questions, gemini=None, **cfg):
    gemini = gemini or ScriptedGemini()
    agent = VerifiedQuiz(FakeQuizAgent(questions, FakeLibrary()), HallucinationChecker(gemini, GroundingConfig(**cfg)))
    return agent.generate_quiz(document="Computer Networks.pdf"), gemini


def results(*pairs):
    return json.dumps({"results": [{"number": n, "supported": ok, "reason": "checked"} for n, ok in pairs]})


def test_supported_quiz_is_unchanged_with_no_extra_call():
    quiz, gemini = verified(GOOD)
    assert [q.number for q in quiz.questions] == [1, 2] and quiz.status == "ok"
    assert gemini.calls == [] and quiz.gemini_calls == 1  # only the quiz agent's own call


def test_unsupported_question_is_dropped_and_the_rest_renumbered():
    quiz, gemini = verified([GOOD[0], WRONG_PAGE, GOOD[1]], ScriptedGemini(results((1, True), (3, False), (2, True))))  # numbers as in the questions
    assert [q.answer_text for q in quiz.questions] == [GOOD[0].answer_text, GOOD[1].answer_text]
    assert [q.number for q in quiz.questions] == [1, 2]
    assert quiz.status == "smaller" and "1 question(s) were removed" in quiz.message
    assert len(gemini.calls) == 1 and quiz.gemini_calls == 2 and gemini.calls[0]["schema"] == QUIZ_SCHEMA
    assert "Cited passage (Computer Networks.pdf, page 2)" in gemini.calls[0]["prompt"]


def test_flag_mode_keeps_the_question_with_a_warning():
    quiz, _ = verified([GOOD[0], WRONG_PAGE], ScriptedGemini(results((1, True), (2, False))), quiz_mode="flag")
    assert len(quiz.questions) == 2 and "Warning: not verified" in quiz.questions[1].explanation
    assert "are marked" in quiz.message and quiz.status == "ok"


def test_gemini_can_reject_a_question_the_word_check_accepted():
    quiz, gemini = verified(GOOD, ScriptedGemini(results((1, True), (2, False))), gemini_mode="always")
    assert len(gemini.calls) == 1 and [q.number for q in quiz.questions] == [1]


def test_gemini_failure_falls_back_to_the_word_check():
    quiz, gemini = verified([GOOD[0], WRONG_PAGE], ScriptedGemini("not json"))
    assert [q.answer_text for q in quiz.questions] == [GOOD[0].answer_text] and len(gemini.calls) == 1


def test_no_question_supported_gives_a_clear_message():
    quiz, _ = verified([WRONG_PAGE], ScriptedGemini(results((1, False))))
    assert quiz.status == "error" and "None of the questions could be verified" in quiz.message


def test_quiz_verification_can_be_turned_off():
    quiz, gemini = verified([WRONG_PAGE], quiz_mode="off")
    assert len(quiz.questions) == 1 and gemini.calls == []
    quiz, gemini = verified([WRONG_PAGE], enabled=False)
    assert len(quiz.questions) == 1 and gemini.calls == []
