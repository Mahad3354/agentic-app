"""SUBTASK 1 - Chunking logic with windowing and overlap.

Pure string-in, strings-out: no pages, no IDs, no file access.

Rules:
  - text up to MAX_CHARS -> exactly one piece (no padding, no overlap)
  - longer text -> sliding window, each piece MIN_CHARS..MAX_CHARS
  - cut at the last whitespace before the limit; hard cut only when a run of
    text has no whitespace at all
  - the next piece starts ~OVERLAP chars before the previous one ended,
    moved back to the start of a word so the overlap never begins mid-word
  - if a full-size cut would leave a tiny final sliver, the rest is split
    evenly so the last piece also stays >= MIN_CHARS
  - blank / whitespace-only text -> []
"""

from __future__ import annotations

from typing import Optional

MIN_CHARS = 500  # target lower bound for a chunk
MAX_CHARS = 1000  # hard upper bound for a chunk
OVERLAP = 100  # characters shared by adjacent chunks
OVERLAP_SLACK = 20  # overlap may grow by this much to start on a whole word


def _last_space(text: str, lo: int, hi: int) -> int:
    """Index of the last whitespace char in text[lo:hi], or -1."""
    for i in range(min(hi, len(text)) - 1, max(lo, 0) - 1, -1):
        if text[i].isspace():
            return i
    return -1


def find_cut(text: str, start: int, target: int, min_end: int) -> int:
    """End index <= target, pulled back to whitespace if one exists after min_end."""
    space = _last_space(text, min_end, target + 1)
    return space if space > start else target


def find_next_start(text: str, end: int, overlap: int) -> int:
    """Start ~overlap chars before `end`, snapped back to the start of a word."""
    raw = max(end - overlap, 0)
    space = _last_space(text, raw - OVERLAP_SLACK, raw)
    return space + 1 if space != -1 else raw


def split_text(
    text: Optional[str],
    min_chars: int = MIN_CHARS,
    max_chars: int = MAX_CHARS,
    overlap: int = OVERLAP,
) -> list[str]:
    """Split one page of text into overlapping pieces.

    Returns: ["first ~1000 chars ...", "...last ~100 chars again + next ...", ...]
    Raises:  ValueError if the size settings are inconsistent.
    """
    if not 0 <= overlap < min_chars <= max_chars:
        raise ValueError("Chunk settings must satisfy 0 <= overlap < min_chars <= max_chars")

    text = (text or "").strip()
    if not text:
        return []
    if len(text) <= max_chars:
        return [text]

    pieces: list[str] = []
    n = len(text)
    start = 0
    while start < n:
        remaining = n - start
        if remaining <= max_chars:
            pieces.append(text[start:].strip())
            break

        target = start + max_chars
        if n - (target - overlap) < min_chars:  # would leave a tiny tail
            target = start + (remaining + overlap) // 2

        end = find_cut(text, start, target, start + min_chars)
        pieces.append(text[start:end].strip())

        nxt = find_next_start(text, end, overlap)
        start = nxt if nxt > start else end  # always make progress

    return [p for p in pieces if p]
