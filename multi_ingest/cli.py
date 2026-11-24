"""Command line (needs the Sprint 1 stories in the same repository):

    python -m multi_ingest ingest "Lecture 1.pdf" "Lecture 2.pdf" notes.pdf
    python -m multi_ingest list

`ingest` processes up to 3 files, prints one line per file (ingested / updated /
skipped / rejected / failed) and saves the library after every document.
Exit code 0 when every file was ingested or skipped, 1 otherwise.
"""

from __future__ import annotations

import argparse
import logging
import sys
from typing import Optional, Sequence

from .batch import BatchReport, ingest_batch
from .library import DEFAULT_LIBRARY_DIR, Library
from .sprint1 import Pipeline


def format_report(report: BatchReport, library: Library) -> list[str]:
    lines = [f"Library: {library.directory}   ({len(library.documents)} documents, {len(library)} chunks)", ""]
    lines.append(f"  {'STATUS':<9}  {'FILE':<26} {'PAGES':>5} {'CHUNKS':>6} {'API':>4} {'TIME':>6}  DETAILS")
    for r in report.results:
        pages = str(r.pages) if r.pages else "-"
        chunks = str(r.chunks) if r.chunks else "-"
        lines.append(f"  {r.status:<9}  {r.document_name[:26]:<26} {pages:>5} {chunks:>6} {r.api_calls:>4} "
                     f"{r.seconds:>5.1f}s  {r.message}")
        for w in r.warnings:
            lines.append(f"  {'':<9}  {'':<26} warning: {w}")
    lines += ["", f"Summary: {report.summary()}"]
    return lines


def format_library(library: Library) -> list[str]:
    if not library.documents:
        return [f"Library {library.directory} is empty."]
    lines = [f"Library: {library.directory}   ({len(library.documents)} documents, {len(library)} chunks)", ""]
    for doc_id, info in sorted(library.documents.items(), key=lambda kv: kv[1]["document_name"]):
        lines.append(f"  {info['document_name']:<28} {info['pages']:>3} pages {info['chunks']:>4} chunks   "
                     f"{doc_id}   ingested {info['ingested_at']}")
    return lines


def main(argv: Optional[Sequence[str]] = None, pipeline: Optional[Pipeline] = None) -> int:
    parser = argparse.ArgumentParser(prog="multi_ingest", description="Ingest several PDFs into one searchable library.")
    sub = parser.add_subparsers(dest="command", required=True)
    ing = sub.add_parser("ingest", help="extract, chunk, embed and index up to 3 PDFs")
    ing.add_argument("files", nargs="+")
    ing.add_argument("--replace", action="store_true",
                     help="replace a document with the same file name instead of keeping both")
    lst = sub.add_parser("list", help="show the documents in the library")
    for p in (ing, lst):
        p.add_argument("--library", default=DEFAULT_LIBRARY_DIR, help=f"library folder (default {DEFAULT_LIBRARY_DIR})")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.WARNING, format="  note: %(message)s", stream=sys.stderr)

    try:
        library = Library.open(args.library)  # restart: loads from disk, no embedding calls
        if args.command == "list":
            print("\n".join(format_library(library)))
            return 0
        report = ingest_batch(args.files, library, pipeline or Pipeline(), replace=args.replace)
    except Exception as exc:  # damaged library, missing story: one readable line
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    print("\n".join(format_report(report, library)))
    return 0 if report.all_ok else 1


if __name__ == "__main__":
    sys.exit(main())
