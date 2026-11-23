"""SUBTASK 4 - Ingestion benchmark: 3 PDFs x 20 pages, re-run, cold restart.

    python -m multi_ingest.benchmark a.pdf b.pdf c.pdf          # real Gemini embeddings (uses quota once)
    python -m multi_ingest.benchmark --generate                 # make 3 sample 20-page PDFs and use them
    python -m multi_ingest.benchmark --generate --offline       # no API: local hash vectors, timing only

Runs in a fresh temporary library (your data/library is not touched) and measures:
  1. cold ingest     per file: extract / chunk / embed / index seconds, API requests
  2. re-ingest       the same files again: all must be skipped with 0 API requests
  3. cold reload     a new Library.load() from disk: time, chunks, 0 embedding calls
Prints a table and PASS / FAIL (exit code 0 / 1).
"""

from __future__ import annotations

import argparse
import hashlib
import math
import shutil
import sys
import tempfile
import time
from pathlib import Path
from typing import Optional, Sequence

from .batch import INGESTED, SKIPPED, BatchReport, ingest_batch
from .library import Library
from .sprint1 import Pipeline

SAMPLE_TOPICS = (
    ("Data Structures", "array linked list stack queue tree heap hash table graph"),
    ("Computer Networks", "tcp udp socket ip routing packet congestion handshake"),
    ("Signals and Systems", "fourier laplace convolution sampling filter frequency impulse"),
)


class OfflineEmbedder:
    """--offline only: deterministic hash vectors so timings exclude the network. NOT for real use."""

    def __init__(self, dim: int = 768, batch_size: int = 16):
        self.dim, self.batch_size, self.texts = dim, batch_size, 0

    def vector(self, text: str) -> list[float]:
        v = [0.0] * self.dim
        for word in text.lower().split():
            v[int(hashlib.sha256(word.encode()).hexdigest(), 16) % self.dim] += 1.0
        norm = math.sqrt(sum(x * x for x in v)) or 1.0
        return [x / norm for x in v] if any(v) else [1.0] + [0.0] * (self.dim - 1)

    def __call__(self, chunks):
        self.texts += len(chunks)
        return [{**c, "embedding": self.vector(c["text"])} for c in chunks], math.ceil(len(chunks) / self.batch_size)


def generate_sample_pdfs(folder, pages: int = 20) -> list[Path]:
    """Three text PDFs of `pages` pages each (needs PyMuPDF, installed with Story 1)."""
    import pymupdf

    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    paths = []
    for title, words in SAMPLE_TOPICS:
        terms = words.split()
        doc = pymupdf.open()
        for n in range(1, pages + 1):
            page = doc.new_page()
            body = " ".join(f"{title} lecture {n}: the {terms[(n + i) % len(terms)]} topic is explained with examples "
                            f"and exam questions." for i in range(14))
            page.insert_textbox(pymupdf.Rect(60, 60, 540, 790), body, fontsize=10)
        path = folder / f"{title}.pdf"
        doc.save(str(path))
        doc.close()
        paths.append(path)
    return paths


def run_benchmark(files: Sequence, pipeline: Pipeline, library_dir) -> dict:
    cold = ingest_batch(files, Library.open(library_dir), pipeline)
    rerun = ingest_batch(files, Library.open(library_dir), pipeline)
    start = time.perf_counter()
    reloaded = Library.load(library_dir)
    reload_s = time.perf_counter() - start
    return {"cold": cold, "rerun": rerun, "reload_s": reload_s, "reloaded": reloaded}


def verdict(stats: dict, files: Sequence) -> list[str]:
    cold: BatchReport = stats["cold"]
    rerun: BatchReport = stats["rerun"]
    problems = []
    if cold.count(INGESTED) != len(files):
        problems.append(f"only {cold.count(INGESTED)} of {len(files)} files were ingested")
    if rerun.count(SKIPPED) != len(files) or rerun.api_calls:
        problems.append("re-ingest was not a full cache hit")
    if len(stats["reloaded"]) != sum(r.chunks for r in cold.results):
        problems.append("reloaded library has a different number of chunks")
    return problems


def format_stats(stats: dict, files: Sequence, offline: bool) -> list[str]:
    cold, rerun = stats["cold"], stats["rerun"]
    lines = [f"Embeddings: {'offline hash vectors (timing only)' if offline else 'Gemini (Story 3)'}", "",
             "1. Cold ingest",
             f"  {'FILE':<26} {'PAGES':>5} {'CHUNKS':>6} {'API':>4} {'EXTRACT':>8} {'CHUNK':>7} {'EMBED':>7} {'INDEX':>7} {'TOTAL':>7}"]
    for r in cold.results:
        s = r.stages
        lines.append(f"  {r.document_name[:26]:<26} {r.pages:>5} {r.chunks:>6} {r.api_calls:>4} "
                     f"{s.get('extract', 0):>7.2f}s {s.get('chunk', 0):>6.2f}s {s.get('embed', 0):>6.2f}s "
                     f"{s.get('index', 0):>6.2f}s {r.seconds:>6.2f}s  {r.status}")
    lines += [f"  batch: {cold.summary()}", "",
              "2. Re-ingest the same files",
              f"  {rerun.summary()}", "",
              "3. Cold reload from disk",
              f"  {len(stats['reloaded'].documents)} documents, {len(stats['reloaded'])} chunks loaded in "
              f"{stats['reload_s'] * 1000:.1f} ms, 0 embedding calls", ""]
    problems = verdict(stats, files)
    lines.append("PASS" if not problems else "FAIL - " + "; ".join(problems))
    return lines


def main(argv: Optional[Sequence[str]] = None, pipeline: Optional[Pipeline] = None) -> int:
    parser = argparse.ArgumentParser(prog="multi_ingest.benchmark", description="Benchmark multi-document ingestion.")
    parser.add_argument("files", nargs="*", help="up to 3 PDFs")
    parser.add_argument("--generate", action="store_true", help="create 3 sample 20-page PDFs and use them")
    parser.add_argument("--offline", action="store_true", help="no API: local hash vectors (timing only)")
    parser.add_argument("--keep", action="store_true", help="keep the temporary library folder")
    args = parser.parse_args(argv)

    work = Path(tempfile.mkdtemp(prefix="multi-ingest-bench-"))
    try:
        files = list(args.files) or (generate_sample_pdfs(work / "pdfs") if args.generate else [])
        if not files:
            print("ERROR: give up to 3 PDFs, or --generate", file=sys.stderr)
            return 1
        if pipeline is None:
            pipeline = Pipeline(embed=OfflineEmbedder()) if args.offline else Pipeline()
        stats = run_benchmark(files, pipeline, work / "library")
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    finally:
        if not args.keep:
            shutil.rmtree(work, ignore_errors=True)
    lines = format_stats(stats, files, args.offline)
    print("\n".join(lines))
    return 0 if lines[-1] == "PASS" else 1


if __name__ == "__main__":
    sys.exit(main())
