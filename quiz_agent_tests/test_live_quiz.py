"""Optional live test: a real Gemini quiz from your saved library, <= 20 s, <= 2 calls.

Needs a library (python -m multi_ingest ingest ...), a key in .env, and an opt-in:
    RUN_LIVE_TESTS=1 python -m pytest quiz_agent_tests -m live -v
"""

import os

import pytest

pytestmark = [
    pytest.mark.live,
    pytest.mark.skipif(os.getenv("RUN_LIVE_TESTS") != "1", reason="set RUN_LIVE_TESTS=1 to call the real API"),
]


def test_live_document_quiz():
    pytest.importorskip("multi_ingest")
    from quiz_agent import QuizAgent

    agent = QuizAgent.from_library()
    first = next(iter(agent.library.documents.values()))["document_name"]
    quiz = agent.generate_quiz(document=first)
    print(f"\n{quiz.status}: {len(quiz.questions)} questions, {quiz.gemini_calls} calls, {quiz.total_ms / 1000:.1f} s")
    assert quiz.ok, quiz.message
    assert quiz.total_ms <= 20_000 and quiz.gemini_calls <= 2
    assert all(q.source["document_name"] == first for q in quiz.questions)
