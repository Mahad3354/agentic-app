"""Subtask 3 tests - latency NFRs and the benchmark tool.

The query embedding is mocked here, with a simulated network delay standing in
for the one Gemini call, so the test checks our side of the 2-second budget.
Real-API timings: `python -m vector_retrieval.benchmark --doc-id <doc>`.
"""

import time

import pytest

from fakes_retrieval import KeywordEmbedder
from vector_retrieval import benchmark
from vector_retrieval.benchmark import (
    END_TO_END_LIMIT_MS,
    SEARCH_LIMIT_MS,
    BenchmarkReport,
    format_report,
    run_benchmark,
    stored_vector_embedder,
)
from vector_retrieval.retriever import Retriever

QUESTIONS = ["What is a heap?", "Explain merge sort.", "How does dijkstra work?"]
SIMULATED_API_MS = 400  # a typical single Gemini embedding round trip


class SlowEmbedder(KeywordEmbedder):
    def __call__(self, question):
        time.sleep(SIMULATED_API_MS / 1000)
        return super().__call__(question)


@pytest.mark.performance
def test_local_search_under_50ms_on_20_page_index(store, embedder):
    report = run_benchmark(Retriever(store, embedder), QUESTIONS, rounds=20)
    print(f"\navg search {report.avg_search_ms:.3f} ms over {len(report.rows)} queries (limit {SEARCH_LIMIT_MS} ms)")
    assert len(store) == 60
    assert report.avg_search_ms < SEARCH_LIMIT_MS


@pytest.mark.performance
def test_end_to_end_under_2s_with_one_simulated_api_call(store):
    report = run_benchmark(Retriever(store, SlowEmbedder()), QUESTIONS, rounds=1)
    print(f"\navg end-to-end {report.avg_total_ms:.0f} ms incl. {SIMULATED_API_MS} ms simulated API (limit {END_TO_END_LIMIT_MS:.0f} ms)")
    assert report.avg_total_ms < END_TO_END_LIMIT_MS
    assert report.passed


def test_report_averages_and_pass_flag():
    r = BenchmarkReport(rows=[
        {"question": "a", "embed_ms": 100, "search_ms": 1, "total_ms": 101},
        {"question": "b", "embed_ms": 300, "search_ms": 3, "total_ms": 303},
    ])
    assert r.avg_total_ms == 202 and r.max_total_ms == 303 and r.avg_search_ms == 2 and r.passed
    assert not BenchmarkReport().passed
    slow = BenchmarkReport(rows=[{"question": "a", "embed_ms": 2500, "search_ms": 1, "total_ms": 2501}])
    assert not slow.passed


def test_metrics_are_logged(store, embedder, caplog):
    with caplog.at_level("INFO", logger="vector_retrieval"):
        run_benchmark(Retriever(store, embedder), QUESTIONS, rounds=1)
    assert "benchmark: 3 queries avg_total=" in caplog.text


def test_stored_vector_embedder_needs_no_api(store):
    embed = stored_vector_embedder(store)
    assert len(embed("anything")) == store.dim


def test_format_report_ends_with_verdict(store, embedder):
    report = run_benchmark(Retriever(store, embedder), QUESTIONS, rounds=1)
    lines = format_report(report, len(store), local_only=True)
    assert lines[-1] == "PASS" and "Average search" in "\n".join(lines)


# --- CLI ----------------------------------------------------------------------
def test_cli_local_only(store, tmp_path, capsys):
    store.save(tmp_path / "course")
    code = benchmark.main(["--doc-id", "course", "--index-root", str(tmp_path), "--local-only", "--rounds", "2"])
    out = capsys.readouterr().out
    assert code == 0 and out.strip().endswith("PASS") and "60 chunks" in out


def test_cli_with_query_embedder(store, tmp_path, capsys):
    store.save(tmp_path / "course")
    code = benchmark.main(["--doc-id", "course", "--index-root", str(tmp_path), "--rounds", "1"],
                          query_embedder_factory=KeywordEmbedder)
    assert code == 0 and "Gemini query embedding + search" in capsys.readouterr().out


def test_cli_missing_index(tmp_path, capsys):
    assert benchmark.main(["--doc-id", "nope", "--index-root", str(tmp_path), "--local-only"]) == 1
    assert "ERROR: No saved index" in capsys.readouterr().err
