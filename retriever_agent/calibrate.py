"""SUBTASK 2 (helper) - Pick RETRIEVER_MIN_SCORE from your own documents.

    python -m retriever_agent.calibrate \\
        --related "What is a TCP handshake?" --related "How does quicksort pick a pivot?" \\
        --unrelated "Best pizza in Lahore?" --unrelated "Who won the World Cup?"

For every question it prints the best similarity score in the library. A good
threshold sits between the lowest related score and the highest unrelated one;
the tool suggests the midpoint and warns when the two groups overlap.
Put the value in .env as RETRIEVER_MIN_SCORE=0.62 (for example).
"""

from __future__ import annotations

import argparse
import sys
from typing import Optional, Sequence

from .agent import RetrieverAgent
from .filters import RetrieverError


def best_score(agent: RetrieverAgent, question: str) -> float:
    vector = agent.embed_query(question)
    hits = agent.library.search(vector, k=1)
    return hits[0][1] if hits else -1.0


def suggest_threshold(related: Sequence[float], unrelated: Sequence[float]) -> tuple[Optional[float], str]:
    if not related or not unrelated:
        return None, "Give at least one --related and one --unrelated question."
    low_related, high_unrelated = min(related), max(unrelated)
    if low_related <= high_unrelated:
        return None, (f"The groups overlap (lowest related {low_related:.4f} <= highest unrelated "
                      f"{high_unrelated:.4f}). Use more specific questions, or accept some misses.")
    return round((low_related + high_unrelated) / 2, 2), (
        f"Related questions scored >= {low_related:.4f}, unrelated <= {high_unrelated:.4f}.")


def main(argv: Optional[Sequence[str]] = None, agent: Optional[RetrieverAgent] = None) -> int:
    parser = argparse.ArgumentParser(prog="retriever_agent.calibrate", description="Suggest RETRIEVER_MIN_SCORE.")
    parser.add_argument("--related", action="append", default=[], help="question the documents DO answer")
    parser.add_argument("--unrelated", action="append", default=[], help="question they do NOT answer")
    parser.add_argument("--library", help="library folder (default data/library)")
    args = parser.parse_args(argv)
    try:
        agent = agent or RetrieverAgent.from_library(args.library, min_score=-1.0)
        if len(agent.library) == 0:
            raise RetrieverError("The library is empty. Ingest some PDFs first (python -m multi_ingest ingest ...)")
        related = [(q, best_score(agent, q)) for q in args.related]
        unrelated = [(q, best_score(agent, q)) for q in args.unrelated]
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1

    for label, rows in (("related", related), ("unrelated", unrelated)):
        for q, s in rows:
            print(f"  {label:<9} {s:7.4f}  {q}")
    value, note = suggest_threshold([s for _, s in related], [s for _, s in unrelated])
    print(f"\n{note}")
    if value is None:
        return 1
    print(f"Suggested: RETRIEVER_MIN_SCORE={value}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
