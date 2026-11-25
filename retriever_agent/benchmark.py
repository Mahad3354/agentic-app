"""SUBTASK 4 - Latency benchmark against the NFR (<= 3 s, one embedding call per query).

    python -m retriever_agent.benchmark                         # real Gemini query embeddings
    python -m retriever_agent.benchmark --local-only            # no API: reuse stored vectors
    python -m retriever_agent.benchmark --question "..." --doc "Computer Networks.pdf"

For each query it records embedding / search / total time and how many times the
embedding function was called. PASS when the average total is <= 3 s and every
query used exactly one embedding call.
"""

from __future__ import annotations

import argparse
import statistics
import sys
from dataclasses import dataclass, field
from typing import Callable, Optional, Sequence

from .agent import RetrieverAgent

LIMIT_MS = 3000.0
DEFAULT_QUESTIONS = (
    "What is this course about?",
    "Explain the main definition on the first pages.",
    "Which examples are given?",
)


class CountingEmbedder:
    """Wraps a query embedder and counts calls (one per query expected)."""

    def __init__(self, embed: Callable):
        self.embed, self.calls = embed, 0

    def __call__(self, question):
        self.calls += 1
        return self.embed(question)


@dataclass
class BenchmarkReport:
    rows: list[dict] = field(default_factory=list)

    @property
    def avg_total_ms(self) -> float:
        return statistics.fmean(r["total_ms"] for r in self.rows) if self.rows else 0.0

    @property
    def max_total_ms(self) -> float:
        return max((r["total_ms"] for r in self.rows), default=0.0)

    @property
    def one_call_each(self) -> bool:
        return all(r["embed_calls"] == 1 for r in self.rows)

    @property
    def passed(self) -> bool:
        return bool(self.rows) and self.avg_total_ms <= LIMIT_MS and self.one_call_each


def run_benchmark(agent: RetrieverAgent, questions: Sequence[str], rounds: int = 3, doc_filter=None) -> BenchmarkReport:
    counter = CountingEmbedder(agent.embed_query)
    agent.embed_query = counter
    report = BenchmarkReport()
    try:
        for _ in range(rounds):
            for q in questions:
                before = counter.calls
                r = agent.retrieve(q, doc_filter=doc_filter)
                report.rows.append({"question": q, "embed_ms": r.embed_ms, "search_ms": r.search_ms,
                                    "total_ms": r.total_ms, "embed_calls": counter.calls - before,
                                    "found": r.found, "top": r.pages[:1]})
    finally:
        agent.embed_query = counter.embed
    return report


def stored_vector_embedder(library) -> Callable:
    """--local-only: reuse vectors already in the index as queries (no API call)."""
    state = {"i": 0}

    def embed(_question):
        i = state["i"] % len(library)
        state["i"] += 1
        return library.index.reconstruct(i).tolist()

    return embed


def format_report(report: BenchmarkReport, local_only: bool) -> list[str]:
    lines = [f"Mode: {'local search only (stored vectors)' if local_only else 'Gemini query embedding + search'}", "",
             f"{'#':>3}  {'embed ms':>9}  {'search ms':>9}  {'total ms':>9}  {'calls':>5}  top result / question"]
    for n, r in enumerate(report.rows, start=1):
        top = f"{r['top'][0][0]} p.{r['top'][0][1]}" if r["top"] else "no relevant content found"
        lines.append(f"{n:>3}  {r['embed_ms']:>9.1f}  {r['search_ms']:>9.2f}  {r['total_ms']:>9.1f}  "
                     f"{r['embed_calls']:>5}  {top}  | {r['question'][:40]}")
    lines += ["", f"Average total: {report.avg_total_ms:8.1f} ms  (limit {LIMIT_MS:.0f} ms)",
              f"Slowest total: {report.max_total_ms:8.1f} ms",
              f"Embedding calls per query: {'1 (OK)' if report.one_call_each else 'NOT 1'}",
              "PASS" if report.passed else "FAIL"]
    return lines


def main(argv: Optional[Sequence[str]] = None, agent: Optional[RetrieverAgent] = None) -> int:
    parser = argparse.ArgumentParser(prog="retriever_agent.benchmark", description="Benchmark the retriever agent.")
    parser.add_argument("--library", help="library folder (default data/library)")
    parser.add_argument("--question", action="append", help="question to time (repeatable)")
    parser.add_argument("--doc", help="optional document filter")
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--local-only", action="store_true", help="no API: time the search with stored vectors")
    args = parser.parse_args(argv)
    try:
        if agent is None:
            if args.local_only:
                from multi_ingest import DEFAULT_LIBRARY_DIR, Library

                library = Library.load(args.library or DEFAULT_LIBRARY_DIR)
                agent = RetrieverAgent(library, stored_vector_embedder(library), min_score=-1.0)
            else:
                agent = RetrieverAgent.from_library(args.library)
        report = run_benchmark(agent, args.question or DEFAULT_QUESTIONS, args.rounds, args.doc)
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    print("\n".join(format_report(report, args.local_only)))
    return 0 if report.passed else 1


if __name__ == "__main__":
    sys.exit(main())
