"""SUBTASK 2 - Interactive command-line Q&A (REPL) with clean exit.

    python -m qa_cli --doc-id lecture1                    # ask questions about an indexed PDF
    python -m qa_cli --pdf "Lecture 1.pdf"                # index it first if needed, then ask
    python -m qa_cli --doc-id lecture1 --query "What is recursion?"   # one question, then exit

Type `exit` or `quit` (any case), press Ctrl+C or Ctrl+D to leave: exit code 0,
no stack trace. API failures print one friendly line and the prompt comes back.
"""

from __future__ import annotations

import argparse
import logging
import sys
import textwrap
from typing import Callable, Optional, Sequence

from .errors import friendly_error
from .session import QASession, open_session

EXIT_WORDS = {"exit", "quit"}
PROMPT = "\nQuestion> "
WIDTH = 78


def banner(session: QASession) -> str:
    pages = session.pages
    span = f"pages {pages[0]}-{pages[-1]}" if pages else "no pages"
    line = "=" * WIDTH
    return (
        f"{line}\n"
        f" PDF Q&A  |  document: {session.doc_id}  |  {span}\n"
        f" Ask a question about this document. Type 'exit' to quit.\n"
        f"{line}"
    )


def format_answer(result: dict) -> str:
    body = "\n".join(
        textwrap.fill(paragraph, width=WIDTH, initial_indent="  ", subsequent_indent="  ")
        for paragraph in result["answer"].splitlines() if paragraph.strip()
    )
    return f"\nAnswer:\n{body}\n{result['sources']}\n(answered in {result['total_ms'] / 1000:.1f} s)"


def ask_once(session: QASession, question: str, out: Callable[[str], None]) -> bool:
    """Answer one question. Returns False (after a friendly message) on any failure."""
    try:
        result = session.ask(question)
    except Exception as exc:  # error boundary: never crash the CLI
        out(friendly_error(exc))
        return False
    out(format_answer(result))
    return True


def repl(session: QASession, input_fn: Callable[[str], str] = input, out: Callable[[str], None] = print) -> int:
    out(banner(session))
    while True:
        try:
            question = input_fn(PROMPT).strip()
            if not question:
                continue
            if question.lower() in EXIT_WORDS:
                out("Goodbye.")
                return 0
            ask_once(session, question, out)
        except (KeyboardInterrupt, EOFError):  # Ctrl+C / Ctrl+D, also mid-answer
            out("\nGoodbye.")
            return 0


def _setup_logging(verbose: bool) -> None:
    # Story 3 retry notices ("rate limit ... retrying in 2s") are shown as short notes.
    logging.basicConfig(level=logging.WARNING, format="  note: %(message)s", stream=sys.stderr)
    if verbose:
        logging.getLogger("qa_cli").setLevel(logging.INFO)


def main(
    argv: Optional[Sequence[str]] = None,
    session_factory: Callable[..., QASession] = open_session,
    input_fn: Callable[[str], str] = input,
    out: Callable[[str], None] = print,
) -> int:
    parser = argparse.ArgumentParser(prog="qa_cli", description="Ask questions about an indexed PDF.")
    parser.add_argument("--doc-id", help="name of an indexed document (see Story 4 'build')")
    parser.add_argument("--pdf", help="PDF to index first (if not indexed yet)")
    parser.add_argument("--index-root", help="index folder (default data/vector_store)")
    parser.add_argument("--query", help="ask one question and exit")
    parser.add_argument("-v", "--verbose", action="store_true", help="log timings")
    args = parser.parse_args(argv)
    _setup_logging(args.verbose)

    try:
        session = session_factory(doc_id=args.doc_id, pdf=args.pdf, index_root=args.index_root)
    except KeyboardInterrupt:
        out("\nGoodbye.")
        return 0
    except Exception as exc:  # missing key / index / story: one readable line
        print(f"ERROR: {friendly_error(exc).removeprefix('Error: ')}", file=sys.stderr)
        return 1

    if args.query:
        try:
            return 0 if ask_once(session, args.query, out) else 1
        except KeyboardInterrupt:
            out("\nGoodbye.")
            return 0
    if input_fn is input and not sys.stdin.isatty():
        input_fn = _echoing_input  # questions piped from a file show up in saved logs
    return repl(session, input_fn, out)


def _echoing_input(prompt: str) -> str:
    line = input(prompt)
    print(line)
    return line


if __name__ == "__main__":
    sys.exit(main())
