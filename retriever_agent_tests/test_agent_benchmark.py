"""Subtask 4 tests - latency NFR (<= 3 s), one embedding call per query, benchmark tool.

The Gemini call is mocked with a simulated network delay, so this checks our side
of the budget. Real timings: `python -m retriever_agent.benchmark` with your key.
"""

import time

import pytest

from fakes_agent import KeywordEmbedder
from retriever_agent import RetrieverAgent, benchmark
from retriever_agent.benchmark import LIMIT_MS, BenchmarkReport, format_report, run_benchmark

QUESTIONS = ["tcp handshake", "hash table collisions", "nyquist aliasing"]
SIMULATED_API_S = 0.4  # a typical single Gemini embedding round trip


class SlowEmbedder(KeywordEmbedder):
    def __call__(self, question):
        time.sleep(SIMULATED_API_S)
        return super().__call__(question)


@pytest.mark.performance
def test_retrieval_within_3_seconds_with_simulated_api(agent_library):
    agent = RetrieverAgent(agent_library, SlowEmbedder(), min_score=0.2)
    report = run_benchmark(agent, QUESTIONS, rounds=1)
    print(f"\navg {report.avg_total_ms:.0f} ms incl. {SIMULATED_API_S * 1000:.0f} ms simulated API (limit {LIMIT_MS:.0f} ms)")
    assert report.passed and report.avg_total_ms <= LIMIT_MS
    assert report.avg_total_ms - SIMULATED_API_S * 1000 < 100  # our own overhead is tiny


def test_exactly_one_embedding_call_per_query(agent):
    report = run_benchmark(agent, QUESTIONS, rounds=2)
    assert len(report.rows) == 6 and all(r["embed_calls"] == 1 for r in report.rows)


def test_benchmark_restores_the_embedder(agent, query_embedder):
    run_benchmark(agent, QUESTIONS, rounds=1)
    assert agent.embed_query is query_embedder


def test_report_pass_and_fail():
    ok = BenchmarkReport(rows=[{"total_ms": 900, "embed_calls": 1}, {"total_ms": 1100, "embed_calls": 1}])
    assert ok.passed and ok.avg_total_ms == 1000
    assert not BenchmarkReport(rows=[{"total_ms": 3500, "embed_calls": 1}]).passed
    assert not BenchmarkReport(rows=[{"total_ms": 10, "embed_calls": 2}]).passed
    assert not BenchmarkReport().passed


def test_format_report(agent):
    lines = format_report(run_benchmark(agent, QUESTIONS, rounds=1), local_only=False)
    assert lines[-1] == "PASS" and "Computer Networks.pdf p.1" in "\n".join(lines)


def test_main_with_agent(agent, capsys):
    assert benchmark.main(["--question", "tcp handshake", "--rounds", "2"], agent=agent) == 0
    assert capsys.readouterr().out.strip().endswith("PASS")


def test_main_reports_startup_errors(capsys, tmp_path):
    code = benchmark.main(["--library", str(tmp_path / "none"), "--local-only"])
    assert code == 1 and capsys.readouterr().err.startswith("ERROR:")
