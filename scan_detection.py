from __future__ import annotations

import logging
from typing import Iterable, Optional

from .models import MIN_TEXT_CHARS, NO_TEXT_WARNING, PageText

logger = logging.getLogger("pdf_ingest")


def count_text_chars(pages: Iterable[PageText]) -> int:
    """Total non-whitespace characters across all pages."""
    return sum(len("".join(p.text.split())) for p in pages)


def has_text_layer(pages: Iterable[PageText], min_chars: int = MIN_TEXT_CHARS) -> bool:
    return count_text_chars(pages) >= min_chars


def check_text_layer(
    pages: Iterable[PageText], min_chars: int = MIN_TEXT_CHARS
) -> Optional[str]:
    """Return the warning message if there is no usable text, else None.

    Non-fatal: logs the warning and lets the caller decide how to show it.
    """
    pages = list(pages)
    if has_text_layer(pages, min_chars):
        return None
    logger.warning(NO_TEXT_WARNING)
    return NO_TEXT_WARNING
