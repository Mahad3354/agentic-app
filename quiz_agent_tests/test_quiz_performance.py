"""NFR: a quiz in <= 20 s using at most 2 Gemini calls (network simulated)."""

import time

import pytest

from fakes_quiz import KeywordRetriever, ScriptedGemini
from quiz_agent import QuizAgent

SIMULATED_EMBED_S, SIMULATED_GENERATE_S = 0.4, 3.0  # typical single calls; generation is the slow one


class SlowGemini(ScriptedGemini):
    def __call__(self, *args):
        time.sleep(SIMULATED_GENERATE_S)
        return super().__call__(*args)


class SlowRetriever(KeywordRetriever):
    def retrieve(self, query, doc_filter=None):
        time.sleep(SIMULATED_EMBED_S)
        return super().retrieve(query, doc_filter)


@pytest.mark.performance
def test_topic_quiz_within_20_seconds_and_2_calls(quiz_library):
    quiz = QuizAgent(quiz_library, SlowGemini(), retriever=SlowRetriever(quiz_library)).generate_quiz(topic="TCP handshake SYN")
    print(f"\n{quiz.total_ms / 1000:.1f} s, {quiz.gemini_calls} calls "
          f"(simulated {SIMULATED_EMBED_S + SIMULATED_GENERATE_S:.1f} s of API time)")
    assert quiz.ok and quiz.gemini_calls <= 2 and quiz.total_ms <= 20_000
    assert quiz.total_ms - (SIMULATED_EMBED_S + SIMULATED_GENERATE_S) * 1000 < 300  # our own overhead


@pytest.mark.performance
def test_document_quiz_uses_one_call(quiz_library):
    quiz = QuizAgent(quiz_library, SlowGemini()).generate_quiz(document="Data Structures.pdf")
    assert quiz.ok and quiz.gemini_calls == 1 and quiz.total_ms <= 20_000


def test_slow_quiz_logs_a_warning(quiz_agent, caplog, monkeypatch):
    monkeypatch.setattr("quiz_agent.agent.TIME_LIMIT_S", 0.0)
    with caplog.at_level("WARNING", logger="quiz_agent"):
        quiz_agent.generate_quiz(document="Data Structures.pdf")
    assert "target <= 0 s" in caplog.text
