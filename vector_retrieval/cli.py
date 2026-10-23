"""Command line (needs Stories 1-3 in the same repository):

    python -m vector_retrieval build lecture1.pdf            # PDF -> chunks -> embeddings -> saved index
    python -m vector_retrieval ask "What is recursion?" --doc-id lecture1

`build` reuses a saved index if one exists (0 embedding calls); --rebuild forces a new one.
`ask` loads the saved index and makes exactly one embedding call for the question.
Errors are printed as one readable line on stderr; exit code 1.
"""

from __future__ import annotations

import argparse
import re
import sys
import textwrap
from pathlib import Path
from typing import Optional, Sequence

from .retriever import RetrievalError, Retriever, gemini_query_embedder
from .store import DEFAULT_INDEX_ROOT, VectorStore, index_dir, load_or_build


def slug(name: str) -> str:
    """'Lecture 1 (Intro).pdf' -> 'lecture-1-intro'."""
    return re.sub(r"[^a-z0-9]+", "-", Path(name).stem.lower()).strip("-") or "doc"


def embed_pdf(pdf_path: str, doc_id: str) -> list[dict]:
    """Story 1 -> Story 2 -> Story 3. Returns chunks with embeddings."""
    try:
        from gemini_embeddings import embed_document
        from pdf_ingest import ingest_pdf
        from text_chunking import chunk_pages
    except ImportError as exc:
        raise RetrievalError(f"Missing earlier story package ({exc.name}). Combine Stories 1-3 first.") from None

    ingested = ingest_pdf(pdf_path)
    if not ingested.ok:
        raise RetrievalError(ingested.error)
    chunks = chunk_pages(ingested.pages, doc_id=doc_id)
    result = embed_document(chunks)
    print(f"Embedded {len(result.chunks)} chunks ({result.from_cache} cached, {result.api_calls} API requests)")
    return result.chunks


def cmd_build(args) -> int:
    doc_id = args.doc_id or slug(args.pdf)
    directory = index_dir(doc_id, args.index_root)
    if args.rebuild and VectorStore.exists(directory):
        for f in directory.iterdir():
            f.unlink()
    store, built = load_or_build(directory, lambda: embed_pdf(args.pdf, doc_id))
    verb = "Built and saved" if built else "Loaded existing"
    print(f"{verb} index '{doc_id}': {len(store)} chunks, {store.dim} dims -> {directory}")
    return 0


def cmd_ask(args) -> int:
    store = VectorStore.load(index_dir(args.doc_id, args.index_root))
    result = Retriever(store, gemini_query_embedder()).retrieve(args.question, k=args.k)
    print(f'Question: {result.question}\n')
    for c in result.chunks:
        snippet = textwrap.shorten(c["text"].replace("\n", " "), width=90, placeholder=" ...")
        print(f"{c['rank']}. page {c['page_number']:<3} score {c['similarity_score']:.4f}  {c['chunk_id']}")
        print(f"   {snippet}")
    print(f"\nRetrieved in {result.total_ms:.0f} ms (embedding {result.embed_ms:.0f} ms, search {result.search_ms:.2f} ms)")
    return 0


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(prog="vector_retrieval", description="Build and search a local vector index.")
    sub = parser.add_subparsers(dest="command", required=True)

    b = sub.add_parser("build", help="index a PDF (Stories 1-3) and save it to disk")
    b.add_argument("pdf")
    b.add_argument("--doc-id", help="index name (default: from the file name)")
    b.add_argument("--index-root", default=DEFAULT_INDEX_ROOT)
    b.add_argument("--rebuild", action="store_true", help="ignore the saved index and build again")
    b.set_defaults(run=cmd_build)

    a = sub.add_parser("ask", help="top-3 chunks for a question")
    a.add_argument("question")
    a.add_argument("--doc-id", required=True)
    a.add_argument("--index-root", default=DEFAULT_INDEX_ROOT)
    a.add_argument("-k", type=int, default=3)
    a.set_defaults(run=cmd_ask)

    args = parser.parse_args(argv)
    try:
        return args.run(args)
    except Exception as exc:  # VectorStoreError, RetrievalError, Story 3's ConfigError/EmbeddingError
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
