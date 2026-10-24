"""SUBTASKS 4 + 5 - Latency check and the 3 sample questions, as saved evidence.

    python -m qa_cli.evaluate --doc-id lecture1 \\
        --factual "What is a binary search tree?" \\
        --multi-page "Compare breadth-first and depth-first search."
    (an unrelated question is added automatically; change it with --unrelated)

Checks, per question:
  factual     -> answered (not "not found"), at least 1 source page
  multi-page  -> answered, at least 2 source pages
  unrelated   -> "This information is not contained in the document."
  every one   -> answered in <= 15 s
Prints each answer with its sources and time, then PASS or FAIL (exit 0 / 1).
"""

from __future__ import annotations

import argparse
import sys
import time
from dataclasses import dataclass
from typing import Callable, Optional, Sequence

from .cli import format_answer
from .errors import friendly_error
from .session import ANSWER_TIME_LIMIT_S, QASession, open_session

DEFAULT_UNRELATED = "What is a good recipe for chocolate chip cookies?"
PAUSE_SECONDS = 2.0  # spacing between questions, gentle on free-tier per-minute limits


@dataclass
class Check:
    kind: str  # factual | multi-page | unrelated
    question: str


def judge(kind: str, result: dict) -> list[str]:
    """Problems with one result (empty list = OK)."""
    problems = []
    if result["total_ms"] > ANSWER_TIME_LIMIT_S * 1000:
        problems.append(f"took {result['total_ms'] / 1000:.1f} s (limit {ANSWER_TIME_LIMIT_S:.0f} s)")
    if kind == "unrelated":
        if result["found"]:
            problems.append("should have said the answer is not in the document")
    else:
        if not result["found"]:
            problems.append("said 'not in the document'")
        need = 2 if kind == "multi-page" else 1
        if len(result["pages"]) < need:
            problems.append(f"cited {len(result['pages'])} page(s), expected at least {need}")
    return problems


def run_checks(session: QASession, checks: Sequence[Check], out: Callable[[str], None] = print,
               pause: float = PAUSE_SECONDS, sleep: Callable[[float], None] = time.sleep) -> bool:
    all_ok = True
    times = []
    for n, check in enumerate(checks, start=1):
        if n > 1 and pause:
            sleep(pause)
        out(f"\n--- Test {n} ({check.kind}) ---\nQuestion: {check.question}")
        try:
            result = session.ask(check.question)
        except Exception as exc:
            out(friendly_error(exc))
            out("Result: FAIL (no answer)")
            all_ok = False
            continue
        out(format_answer(result))
        times.append(result["total_ms"])
        problems = judge(check.kind, result)
        out("Result: PASS" if not problems else "Result: FAIL - " + "; ".join(problems))
        all_ok = all_ok and not problems

    if times:
        out(f"\nAnswer time: average {sum(times) / len(times) / 1000:.1f} s, slowest {max(times) / 1000:.1f} s "
            f"(limit {ANSWER_TIME_LIMIT_S:.0f} s)")
    out("PASS" if all_ok and len(times) == len(checks) else "FAIL")
    return all_ok and len(times) == len(checks)


def main(argv: Optional[Sequence[str]] = None, session_factory=open_session) -> int:
    parser = argparse.ArgumentParser(prog="qa_cli.evaluate", description="Run the sample questions.")
    parser.add_argument("--doc-id", required=True)
    parser.add_argument("--index-root")
    parser.add_argument("--factual", action="append", default=[], help="direct factual question (repeatable)")
    parser.add_argument("--multi-page", action="append", default=[], help="question needing 2+ pages (repeatable)")
    parser.add_argument("--unrelated", default=DEFAULT_UNRELATED, help="off-topic question")
    args = parser.parse_args(argv)

    checks = [Check("factual", q) for q in args.factual] + [Check("multi-page", q) for q in args.multi_page]
    checks.append(Check("unrelated", args.unrelated))
    if len(checks) < 3:
        print("ERROR: give at least 3 questions in total (e.g. one --factual and one --multi-page)", file=sys.stderr)
        return 1
    try:
        session = session_factory(doc_id=args.doc_id, index_root=args.index_root)
    except Exception as exc:
        print(f"ERROR: {friendly_error(exc).removeprefix('Error: ')}", file=sys.stderr)
        return 1
    print(f"Document: {session.doc_id}   questions: {len(checks)}")
    return 0 if run_checks(session, checks) else 1


if __name__ == "__main__":
    sys.exit(main())
