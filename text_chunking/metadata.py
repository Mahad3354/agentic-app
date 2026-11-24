"""SUBTASK 2 - Chunk IDs, page metadata and empty-page filtering.

Input: Story 1 pages - PageText objects (`.page`, `.text`) or their dicts
       ({"page": 1, "text": "..."}), which is what `ingest_pdf()` returns.
Output schema per chunk: {"chunk_id": str, "page_number": int, "text": str}

  - every chunk keeps its source page_number
  - chunk_id = "<doc_id>_p<page>_c<index>", index restarts on each page
  - blank / whitespace-only pages produce no chunks at all
"""

from __future__ import annotations

from typing import Any, Iterable

from .chunker import split_text

DEFAULT_DOC_ID = "doc"


def make_chunk_id(doc_id: str, page_number: int, index: int) -> str:
    return f"{doc_id}_p{page_number}_c{index}"


def _page_and_text(page: Any) -> tuple[int, str]:
    """Read a Story 1 PageText or its dict form."""
    if isinstance(page, dict):
        return int(page["page"]), page.get("text") or ""
    return int(page.page), page.text or ""


def chunk_page(page_number: int, text: str, doc_id: str = DEFAULT_DOC_ID, **split_kwargs) -> list[dict]:
    """Chunks for one page; [] for a blank page."""
    if not (text or "").strip():
        return []
    return [
        {"chunk_id": make_chunk_id(doc_id, page_number, i), "page_number": page_number, "text": piece}
        for i, piece in enumerate(split_text(text, **split_kwargs))
    ]


def chunk_pages(pages: Iterable[Any], doc_id: str = DEFAULT_DOC_ID, **split_kwargs) -> list[dict]:
    """Chunks for a whole document, in page order. Blank pages are skipped."""
    chunks: list[dict] = []
    for page in pages:
        number, text = _page_and_text(page)
        chunks.extend(chunk_page(number, text, doc_id=doc_id, **split_kwargs))
    return chunks
