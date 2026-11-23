"""Ingest several course PDFs into one searchable, persistent library."""

import logging

from .batch import BatchReport, FileResult, ingest_batch, ingest_file
from .library import DEFAULT_LIBRARY_DIR, Library, LibraryError
from .manifest import Manifest, file_sha256, make_doc_id
from .sprint1 import DocumentRejected, Pipeline, gemini_embedder

logging.getLogger("multi_ingest").addHandler(logging.NullHandler())

__all__ = [
    "ingest_batch",
    "ingest_file",
    "BatchReport",
    "FileResult",
    "Library",
    "LibraryError",
    "DEFAULT_LIBRARY_DIR",
    "Manifest",
    "file_sha256",
    "make_doc_id",
    "Pipeline",
    "DocumentRejected",
    "gemini_embedder",
]
