"""Subtask 4 tests - question -> answer flow, timings, 15-second NFR."""

import time

import pytest

from fakes_qa import KeywordRetriever, RuleBasedGemini
from qa_cli.session import ANSWER_TIME_LIMIT_S, QASession

# Typical single-call latencies for the free tier, used to simulate the network.
SIMULATED_EMBED_S = 0.4
SIMULATED_GENERATE_S = 1.5


class SlowRetriever(KeywordRetriever):
    def retrieve(self, question, k=3):
        time.sleep(SIMULATED_EMBED_S)
        return super().retrieve(question, k)


class SlowGemini(RuleBasedGemini):
    def __call__(self, system_prompt, user_prompt):
        time.sleep(SIMULATED_GENERATE_S)
        return super().__call__(system_prompt, user_prompt)


def test_retrieves_top3_then_one_generation_call(session, retriever, gemini):
    r = session.ask("What pivot does quicksort partition around?")
    assert retriever.questions == ["What pivot does quicksort partition around?"]
    assert len(gemini.calls) == 1 and len(r["chunks"]) == 3
    assert r["pages"] == [11] and r["found"]


def test_timings_are_recorded(session):
    r = session.ask("What is a heap?")
    assert r["total_ms"] >= r["retrieve_ms"] >= 0 and r["generate_ms"] >= 0
    assert r["total_ms"] == pytest.approx(r["retrieve_ms"] + r["generate_ms"], abs=1.0)


def test_timings_are_logged(session, caplog):
    with caplog.at_level("INFO", logger="qa_cli"):
        session.ask("What is a heap?")
    assert "answered in" in caplog.text and "generate" in caplog.text


def test_slow_answer_logs_a_warning(session, caplog, monkeypatch):
    monkeypatch.setattr("qa_cli.session.ANSWER_TIME_LIMIT_S", 0.0)
    with caplog.at_level("WARNING", logger="qa_cli"):
        session.ask("What is a heap?")
    assert "target" in caplog.text


@pytest.mark.performance
def test_answer_within_15_seconds_with_simulated_network():
    session = QASession(SlowRetriever(), SlowGemini(), doc_id="course")
    r = session.ask("How does breadth-first search use a queue?")
    print(f"\nend-to-end {r['total_ms'] / 1000:.2f} s (simulated {SIMULATED_EMBED_S + SIMULATED_GENERATE_S} s of API time; limit {ANSWER_TIME_LIMIT_S:.0f} s)")
    assert r["total_ms"] < ANSWER_TIME_LIMIT_S * 1000
    assert r["total_ms"] - (SIMULATED_EMBED_S + SIMULATED_GENERATE_S) * 1000 < 500  # our own overhead
