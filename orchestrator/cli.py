"""Command line, for trying the orchestrator and for DoD screenshots:

    python -m orchestrator "What is a TCP handshake?"
    python -m orchestrator "Summarize Data Structures.pdf"
    python -m orchestrator "Quiz me on Computer Networks"
    python -m orchestrator --chat                       # several messages; 'exit' to quit
    python -m orchestrator "..." --json                 # TurnResult as JSON

Exit code: 0 answered, 2 asked a clarifying question, 1 error.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from typing import Callable, Optional, Sequence

from .orchestrator import Orchestrator, TurnResult
from .ui import badge_text


def format_turn(result: TurnResult, show_agent: bool = True) -> list[str]:
    lines = []
    badge = badge_text(result)
    if show_agent and badge:
        lines.append(f"[{badge}]  (route: {result.route})")
    lines.append(result.text)
    if result.sources:
        lines.append("Sources: " + ", ".join(f"{s['document_name']} p.{s['page_number']}" for s in result.sources))
    if result.grounding is not None:
        g = result.grounding
        lines.append(f"Grounding check: {'grounded' if g.get('grounded') else 'NOT fully grounded'}"
                     + (f" (score {g['score']})" if "score" in g else ""))
    lines.append(f"({result.gemini_calls} Gemini call(s), {result.total_ms / 1000:.1f} s)")
    return lines


def main(argv: Optional[Sequence[str]] = None, orchestrator: Optional[Orchestrator] = None,
         input_fn: Callable[[str], str] = input) -> int:
    parser = argparse.ArgumentParser(prog="orchestrator", description="Ask anything: the right agent is picked for you.")
    parser.add_argument("message", nargs="?")
    parser.add_argument("--doc", help="selected document (like the UI's document picker)")
    parser.add_argument("--intent", help="force an intent: question, summarize or quiz")
    parser.add_argument("--chat", action="store_true", help="keep asking; type 'exit' to quit")
    parser.add_argument("--hide-agent", action="store_true", help="do not show which agent was used")
    parser.add_argument("--library", help="library folder (default data/library)")
    parser.add_argument("--json", action="store_true")
    parser.add_argument("-v", "--verbose", action="store_true", help="show the routing log")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.WARNING, format="  log: %(message)s", stream=sys.stderr)
    if args.verbose:  # only the agents' own logs, not third-party libraries
        for name in ("orchestrator", "retriever_agent", "quiz_agent", "multi_ingest"):
            logging.getLogger(name).setLevel(logging.INFO)
    if not args.message and not args.chat:
        parser.error("give a message, or use --chat")

    try:
        if orchestrator is None:
            from .wiring import build_orchestrator

            orchestrator = build_orchestrator(args.library)
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1

    def one(message: str) -> TurnResult:
        result = orchestrator.handle(message, document=args.doc, intent=args.intent)
        out = json.dumps(result.to_dict(), indent=2, default=str) if args.json else "\n".join(
            format_turn(result, show_agent=not args.hide_agent))
        print(out)
        return result

    if not args.chat:
        try:
            result = one(args.message)
        except Exception as exc:
            print(f"ERROR: {exc}", file=sys.stderr)
            return 1
        return 2 if result.needs_input else (0 if result.ok else 1)

    print("Ask a question, ask for a summary or a quiz. Type 'exit' to quit.")
    while True:
        try:
            message = input_fn("\nYou> ").strip()
        except (KeyboardInterrupt, EOFError):
            print("\nGoodbye.")
            return 0
        if message.lower() in ("exit", "quit"):
            print("Goodbye.")
            return 0
        if message:
            try:
                one(message)
            except Exception as exc:
                print(f"Sorry, something went wrong: {exc}")


if __name__ == "__main__":
    sys.exit(main())
