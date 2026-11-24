"""Command line, for trying the agent and for DoD screenshots:

    python -m retriever_agent "What is a TCP handshake?"
    python -m retriever_agent "What is a TCP handshake?" --doc "Computer Networks.pdf"
    python -m retriever_agent "Best pizza in Lahore?"          # -> no relevant content found

Exit code 0 when relevant content was found, 2 when not, 1 on an error.
"""

from __future__ import annotations

import argparse
import logging
import sys
import textwrap
from typing import Optional, Sequence

from .agent import RetrievalResult, RetrieverAgent


def format_result(result: RetrievalResult) -> list[str]:
    scope = ", ".join(result.doc_filter) if result.doc_filter else "all documents"
    lines = [f"Question: {result.query}", f"Searched: {scope}   (min score {result.min_score:.2f})", ""]
    if not result.found:
        best = f" (best score {result.best_score:.4f})" if result.best_score is not None else ""
        lines.append(f"{result.message}{best}")
    for c in result.chunks:
        snippet = textwrap.shorten(c["text"].replace("\n", " "), width=86, placeholder=" ...")
        lines.append(f"{c['rank']}. {c['document_name']}  page {c['page_number']}  score {c['similarity_score']:.4f}")
        lines.append(f"   {snippet}")
    lines += ["", f"Retrieved in {result.total_ms:.0f} ms (embedding {result.embed_ms:.0f} ms, search {result.search_ms:.2f} ms)"]
    return lines


def main(argv: Optional[Sequence[str]] = None, agent: Optional[RetrieverAgent] = None) -> int:
    parser = argparse.ArgumentParser(prog="retriever_agent", description="Top-3 passages across your documents.")
    parser.add_argument("question")
    parser.add_argument("--doc", action="append", help="only search this document (repeatable)")
    parser.add_argument("--library", help="library folder (default data/library)")
    parser.add_argument("--min-score", type=float, help="override RETRIEVER_MIN_SCORE")
    parser.add_argument("--top-k", type=int, default=3)
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.WARNING, format="  note: %(message)s", stream=sys.stderr)
    try:
        agent = agent or RetrieverAgent.from_library(args.library, top_k=args.top_k, min_score=args.min_score)
        result = agent.retrieve(args.question, doc_filter=args.doc)
    except Exception as exc:  # RetrieverError, Story 3 ConfigError / EmbeddingError: all readable
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    print("\n".join(format_result(result)))
    return 0 if result.found else 2


if __name__ == "__main__":
    sys.exit(main())
