"""SUBTASK 2 - Input validation (defend against bad files)."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Union

import pymupdf

from .models import (
    MAGIC_SEARCH_WINDOW,
    CorruptedPdfError,
    EmptyFileError,
    InputFileError,
    NotAPdfError,
    PasswordProtectedError,
)

PathLike = Union[str, "os.PathLike[str]"]


def check_path(path: PathLike) -> Path:
    """File exists, is a regular file and is readable."""
    if path is None or str(path).strip() == "":
        raise InputFileError("No file path was provided")
    p = Path(path)
    if not p.exists():
        raise InputFileError(f"File not found: {p}")
    if not p.is_file():
        raise InputFileError(f"Not a file: {p}")
    if not os.access(p, os.R_OK):
        raise InputFileError(f"No permission to read: {p}")
    return p


def check_not_empty(p: Path) -> None:
    if p.stat().st_size == 0:
        raise EmptyFileError()


def check_magic_bytes(p: Path) -> None:
    """A real PDF has '%PDF-' near the start (spec allows up to 1 KB of junk)."""
    try:
        with p.open("rb") as fh:
            head = fh.read(MAGIC_SEARCH_WINDOW)
    except OSError as exc:
        raise InputFileError(f"Could not read file: {p}") from exc
    if b"%PDF-" not in head:
        raise NotAPdfError()


def check_openable(p: Path) -> None:
    """Corrupted or password-protected PDFs are rejected here."""
    try:
        doc = pymupdf.open(p)
    except Exception as exc:
        raise CorruptedPdfError() from exc
    try:
        if doc.needs_pass:
            raise PasswordProtectedError()
        if doc.page_count > 0:
            try:
                doc.load_page(0)  # smoke-test the page tree
            except Exception as exc:
                raise CorruptedPdfError() from exc
    finally:
        doc.close()


def validate_pdf(path: PathLike) -> Path:
    """Run every check in order (cheapest first). Returns the resolved Path."""
    p = check_path(path)
    check_not_empty(p)
    check_magic_bytes(p)
    check_openable(p)
    return p
