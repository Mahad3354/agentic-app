"""Command line:

    python -m quiz_agent --doc "Lecture 1.pdf"                 # 5 questions from one document
    python -m quiz_agent --topic "TCP handshake"               # topic, across all documents
    python -m quiz_agent --doc "Lecture 1.pdf" -n 3 --json     # JSON for the UI / orchestrator

Prints the questions first and the answers (with explanation and source) after,
so you can test yourself. Exit code 0 = quiz made, 2 = not enough content, 1 = error.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import textwrap
from typing import Optional, Sequence

from .agent import NOT_ENOUGH, QuizAgent, QuizResult


def format_quiz(result: QuizResult) -> list[str]:
    what = " / ".join(x for x in (result.document, f"topic: {result.topic}" if result.topic else None) if x)
    lines = [f"Quiz: {what}", ""]
    if not result.ok:
        return lines + [result.message, "", f"({result.gemini_calls} Gemini call(s), {result.total_ms / 1000:.1f} s)"]
    if result.message:
        lines += [f"Note: {result.message}", ""]
    for q in result.questions:
        lines += textwrap.wrap(f"{q.number}. {q.question}", width=88, subsequent_indent="   ")
        lines += [f"   {letter}) {text}" for letter, text in q.options.items()] + [""]
    lines += ["-" * 40, "Answers", "-" * 40]
    for q in result.questions:
        lines.append(f"{q.number}. {q.answer}) {q.answer_text}")
        lines += textwrap.wrap(f"Why: {q.explanation}", width=88, initial_indent="   ", subsequent_indent="   ")
        lines.append(f"   Source: {q.source['document_name']}, page {q.source['page_number']}")
    lines += ["", f"Generated {len(result.questions)} question(s) in {result.total_ms / 1000:.1f} s "
                  f"using {result.gemini_calls} Gemini call(s)."]
    return lines


def main(argv: Optional[Sequence[str]] = None, agent: Optional[QuizAgent] = None) -> int:
    parser = argparse.ArgumentParser(prog="quiz_agent", description="Make a cited multiple-choice quiz from your documents.")
    parser.add_argument("--doc", help="document to quiz on (file name or doc_id)")
    parser.add_argument("--topic", help="topic to quiz on (searched with the retriever agent)")
    parser.add_argument("-n", "--questions", type=int, default=5)
    parser.add_argument("--library", help="library folder (default data/library)")
    parser.add_argument("--json", action="store_true", help="print the quiz as JSON")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.WARNING, format="  note: %(message)s", stream=sys.stderr)

    try:
        agent = agent or QuizAgent.from_library(args.library)
        result = agent.generate_quiz(document=args.doc, topic=args.topic, num_questions=args.questions)
    except Exception as exc:  # QuizError, missing key, damaged library: one readable line
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    print(json.dumps(result.to_dict(), indent=2, ensure_ascii=False) if args.json else "\n".join(format_quiz(result)))
    if result.ok:
        return 0
    return 2 if result.status == NOT_ENOUGH else 1


if __name__ == "__main__":
    sys.exit(main())
