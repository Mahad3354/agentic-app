"""SUBTASK 1 - Local PDF text extractor with page tagging.

Fully offline: PyMuPDF only, zero network / API calls.
Returns one PageText per page, 1-indexed, in page order.
"""

from __future__ import annotations

import os
from typing import Union

import pymupdf

from .models import (
    MAX_PAGES,
    CorruptedPdfError,
    PageText,
    PasswordProtectedError,
)

# Keep MuPDF's own warnings off the user's terminal; we report errors ourselves.
pymupdf.TOOLS.mupdf_display_errors(False)

PathLike = Union[str, "os.PathLike[str]"]


def _open(path: PathLike) -> "pymupdf.Document":
    try:
        doc = pymupdf.open(path)
    except Exception as exc:  # MuPDF raises several different types
        raise CorruptedPdfError() from exc
    if doc.needs_pass:
        doc.close()
        raise PasswordProtectedError()
    return doc


def page_count(path: PathLike) -> int:
    """Total number of pages in the PDF (used to warn when we truncate)."""
    doc = _open(path)
    with doc:
        return doc.page_count


def extract_pages(path: PathLike, max_pages: int = MAX_PAGES) -> list[PageText]:
    """Extract text from up to `max_pages` pages.

    Returns: [PageText(page=1, text=...), PageText(page=2, text=...), ...]
    Raises:  CorruptedPdfError, PasswordProtectedError
    """
    doc = _open(path)
    pages: list[PageText] = []
    with doc:
        limit = min(doc.page_count, max_pages)
        try:
            for index in range(limit):
                text = doc.load_page(index).get_text("text")
                pages.append(PageText(page=index + 1, text=text))
        except Exception as exc:
            raise CorruptedPdfError() from exc
    return pages
