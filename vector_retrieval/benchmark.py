"""SUBTASK 3 - Latency profiling against the NFR.

NFRs checked:
  - end-to-end retrieval (1 query embedding call + search) averages < 2 s
  - the local FAISS search alone averages < 50 ms

Usage (after `python -m vector_retrieval build <pdf>`):
    python -m vector_retrieval.benchmark --doc-id lecture1             # real Gemini query calls
    python -m vector_retrieval.benchmark --doc-id lecture1 --local-only  # no API: search time only

Every query's timings are logged and printed, so the output is the evidence.
"""

from __future__ import annotations

import argparse
import logging
import statistics
import sys
from dataclasses import dataclass, field
from typing import Callable, Optional, Sequence

from .retriever import Retriever
from .store import DEFAULT_INDEX_ROOT, VectorStore, index_dir

logger = logging.getLogger("vector_retrieval")

END_TO_END_LIMIT_MS = 2000.0
SEARCH_LIMIT_MS = 50.0
DEFAULT_QUESTIONS = (
    "What is this document about?",
    "Summarise the main idea of the first page.",
    "Which definitions are given?",
)


@dataclass
class BenchmarkReport:
    rows: list[dict] = field(default_factory=list)  # one per query: question, embed/search/total ms

    def _avg(self, key: str) -> float:
        return statistics.fmean(r[key] for r in self.rows) if self.rows else 0.0

    @property
    def avg_total_ms(self) -> float:
        return self._avg("total_ms")

    @property
    def avg_search_ms(self) -> float:
        return self._avg("search_ms")

    @property
    def max_total_ms(self) -> float:
        return max((r["total_ms"] for r in self.rows), default=0.0)

    @property
    def passed(self) -> bool:
        return bool(self.rows) and self.avg_total_ms < END_TO_END_LIMIT_MS and self.avg_search_ms < SEARCH_LIMIT_MS


def run_benchmark(retriever: Retriever, questions: Sequence[str], rounds: int = 3) -> BenchmarkReport:
    report = BenchmarkReport()
    for _ in range(rounds):
        for q in questions:
            r = retriever.retrieve(q)
            report.rows.append({"question": q, "embed_ms": r.embed_ms, "search_ms": r.search_ms, "total_ms": r.total_ms})
    logger.info(
        "benchmark: %d queries avg_total=%.1fms max_total=%.1fms avg_search=%.3fms",
        len(report.rows), report.avg_total_ms, report.max_total_ms, report.avg_search_ms,
    )
    return report


def stored_vector_embedder(store: VectorStore) -> Callable[[str], list[float]]:
    """--local-only: reuse vectors already in the index as queries (no API call)."""
    counter = {"i": 0}

    def embed(_question: str) -> list[float]:
        i = counter["i"] % len(store)
        counter["i"] += 1
        return store.index.reconstruct(i).tolist()

    return embed


def format_report(report: BenchmarkReport, store_size: int, local_only: bool) -> list[str]:
    lines = [f"Index: {store_size} chunks   mode: {'local search only' if local_only else 'Gemini query embedding + search'}", ""]
    lines.append(f"{'#':>3}  {'embed ms':>9}  {'search ms':>9}  {'total ms':>9}  question")
    for n, r in enumerate(report.rows, start=1):
        lines.append(f"{n:>3}  {r['embed_ms']:>9.1f}  {r['search_ms']:>9.3f}  {r['total_ms']:>9.1f}  {r['question'][:50]}")
    lines.append("")
    lines.append(f"Average total : {report.avg_total_ms:8.1f} ms  (limit {END_TO_END_LIMIT_MS:.0f} ms)")
    lines.append(f"Slowest total : {report.max_total_ms:8.1f} ms")
    lines.append(f"Average search: {report.avg_search_ms:8.3f} ms  (limit {SEARCH_LIMIT_MS:.0f} ms)")
    lines.append("PASS" if report.passed else "FAIL")
    return lines


def main(argv: Optional[Sequence[str]] = None, query_embedder_factory=None) -> int:
    parser = argparse.ArgumentParser(prog="vector_retrieval.benchmark", description=__doc__.splitlines()[0])
    parser.add_argument("--doc-id", required=True, help="document whose saved index to benchmark")
    parser.add_argument("--index-root", default=DEFAULT_INDEX_ROOT)
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--question", action="append", help="question to time (repeatable)")
    parser.add_argument("--local-only", action="store_true", help="skip the API; time the search only")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(message)s")

    try:
        store = VectorStore.load(index_dir(args.doc_id, args.index_root))
        if args.local_only:
            embed = stored_vector_embedder(store)
        else:
            from .retriever import gemini_query_embedder

            embed = (query_embedder_factory or gemini_query_embedder)()
        report = run_benchmark(Retriever(store, embed), args.question or DEFAULT_QUESTIONS, args.rounds)
    except Exception as exc:  # our errors and Story 3's (e.g. missing key) are all readable
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1

    for line in format_report(report, len(store), args.local_only):
        print(line)
    return 0 if report.passed else 1


if __name__ == "__main__":
    sys.exit(main())
