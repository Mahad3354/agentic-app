"""SUBTASK 1 - Multi-PDF batch ingestion with per-file validation and metadata.

ingest_batch(paths, library, pipeline) handles up to 3 PDFs. For each file, alone:

    1. checks       exists, is a file, not already in the library (SHA-256 cache hit -> skipped)
    2. Story 1      extract + validate  -> corrupted / non-PDF / empty / locked -> rejected
    3. Story 2      chunk               -> no selectable text (scanned)         -> rejected
    4. metadata     every chunk gets document_name and doc_id (page_number, chunk_id from Story 2)
    5. Story 3      embed               -> API failure                          -> failed
    6. library      add (with replace=True: drop an older version with the same file name), save

A problem with one file never stops the others. Nothing raises: every file ends
up in the BatchReport with a status and a readable message.
"""

from __future__ import annotations

import logging
import re
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional, Sequence

from .library import Library
from .manifest import file_sha256, make_doc_id
from .sprint1 import DocumentRejected, Pipeline

logger = logging.getLogger("multi_ingest")

MAX_FILES = 3  # story: up to 3 PDFs per batch
MAX_PAGES = 20  # story: up to 20 pages each (Story 1 extracts the first 20 and warns)
INGESTED, UPDATED, SKIPPED, REJECTED, FAILED = "ingested", "updated", "skipped", "rejected", "failed"


@dataclass
class FileResult:
    path: str
    document_name: str
    status: str = FAILED
    message: str = ""
    doc_id: Optional[str] = None
    pages: int = 0
    chunks: int = 0
    api_calls: int = 0
    seconds: float = 0.0
    stages: dict = field(default_factory=dict)  # extract / chunk / embed / index seconds
    warnings: list = field(default_factory=list)


@dataclass
class BatchReport:
    results: list[FileResult] = field(default_factory=list)
    seconds: float = 0.0

    def count(self, status: str) -> int:
        return sum(r.status == status for r in self.results)

    @property
    def api_calls(self) -> int:
        return sum(r.api_calls for r in self.results)

    @property
    def all_ok(self) -> bool:
        return all(r.status in (INGESTED, UPDATED, SKIPPED) for r in self.results)

    def summary(self) -> str:
        parts = [f"{self.count(s)} {s}" for s in (INGESTED, UPDATED, SKIPPED, REJECTED, FAILED) if self.count(s)]
        return f"{', '.join(parts) or 'nothing to do'} | {self.api_calls} API requests | {self.seconds:.1f} s"


_KEY = re.compile(r"AIza[0-9A-Za-z_\-]{20,}")


def _friendly(exc: Exception) -> str:
    """The exception's own message (ours and Story 3's are readable), never an API key."""
    return _KEY.sub("****", str(exc) or type(exc).__name__)


def ingest_file(path, library: Library, pipeline: Pipeline, replace: bool = False) -> FileResult:
    path = Path(path)
    result = FileResult(path=str(path), document_name=path.name)
    start = time.perf_counter()
    try:
        _ingest(path, library, pipeline, result, replace)
    except Exception as exc:  # last-resort boundary: one file must never stop the batch
        logger.exception("Unexpected error while ingesting %s", path.name)
        result.status, result.message = FAILED, f"Unexpected error while ingesting this file: {_friendly(exc)}"
    result.seconds = time.perf_counter() - start
    logger.info("%s: %s %s", path.name, result.status, result.message)
    return result


def _ingest(path: Path, library: Library, pipeline: Pipeline, result: FileResult, replace: bool) -> None:
    def rejected(reason: str) -> None:
        result.status, result.message = REJECTED, reason

    # 1. checks + duplicate detection (before any extraction or API call)
    if not path.exists():
        return rejected("File not found")
    if not path.is_file():
        return rejected("Not a file")
    sha = file_sha256(path)
    existing = library.manifest.find_by_hash(sha)
    if existing:
        info = library.documents[existing]
        result.status, result.doc_id = SKIPPED, existing
        result.pages, result.chunks = info["pages"], info["chunks"]
        result.message = f"Already ingested as '{info['document_name']}' (cache hit, no API quota used)"
        return
    doc_id = make_doc_id(path.name, sha)
    result.doc_id = doc_id

    # 2. Story 1: extract + validate
    t = time.perf_counter()
    try:
        pages, warnings = pipeline.extract(path)
    except DocumentRejected as exc:
        return rejected(str(exc))
    result.stages["extract"] = time.perf_counter() - t
    result.warnings, result.pages = list(warnings), len(pages)

    # 3. Story 2: chunk
    t = time.perf_counter()
    chunks = pipeline.chunk(pages, doc_id)
    result.stages["chunk"] = time.perf_counter() - t
    if not chunks:
        return rejected("No selectable text found (scanned or empty PDF); nothing to index")

    # 4. metadata enrichment
    chunks = [{**c, "document_name": path.name, "doc_id": doc_id} for c in chunks]

    # 5. Story 3: embed (batched, retried, cached)
    t = time.perf_counter()
    try:
        embedded, api_calls = pipeline.embedder()(chunks)
    except Exception as exc:  # EmbeddingError / ConfigError messages are readable
        result.status, result.message = FAILED, f"Embedding failed: {_friendly(exc)}"
        return
    result.stages["embed"] = time.perf_counter() - t
    result.api_calls = api_calls

    # 6. library: add (optionally replacing an older version with the same name), save
    t = time.perf_counter()
    same_name = library.manifest.find_by_name(path.name)
    older = same_name if replace else None
    if older:
        library.remove_document(older)
    elif same_name:  # e.g. "Lecture 1.pdf" from two courses: keep both, never delete silently
        result.warnings.append(f"Another document named '{path.name}' is already in the library ({same_name}); "
                               "both are kept. Use --replace to replace it instead.")
    result.chunks = library.add_document(doc_id, path.name, sha, embedded, pages=len(pages))
    library.save()
    result.stages["index"] = time.perf_counter() - t
    result.status = UPDATED if older else INGESTED
    result.message = f"Replaced the older version ({older})" if older else f"doc_id {doc_id}"


def ingest_batch(paths: Sequence, library: Library, pipeline: Optional[Pipeline] = None,
                 max_files: int = MAX_FILES, replace: bool = False) -> BatchReport:
    pipeline = pipeline or Pipeline()
    report = BatchReport()
    start = time.perf_counter()
    for n, path in enumerate(paths):
        if n >= max_files:
            report.results.append(FileResult(
                path=str(path), document_name=Path(path).name, status=REJECTED,
                message=f"Only {max_files} PDFs can be ingested at once; ingest this file in another batch",
            ))
            continue
        report.results.append(ingest_file(path, library, pipeline, replace))
    report.seconds = time.perf_counter() - start
    return report
