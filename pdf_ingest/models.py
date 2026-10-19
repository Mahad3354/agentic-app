"""Shared contract used by EVERY module.

Agree on this file first as a team. Once it is merged, the four subtasks can
be developed in parallel because they only talk to each other through the
types, constants and exceptions defined here.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

# --------------------------------------------------------------------------
# Constants (single source of truth - do not hard-code these elsewhere)
# --------------------------------------------------------------------------
MAX_PAGES = 20  # story limit: "text-based PDF of up to 20 pages"
MIN_TEXT_CHARS = 10  # fewer non-whitespace chars than this = "no text layer"
MAGIC_SEARCH_WINDOW = 1024  # PDF spec lets the "%PDF-" header sit in first 1 KB
NO_TEXT_WARNING = "No selectable text layer found in document"


# --------------------------------------------------------------------------
# Data structures
# --------------------------------------------------------------------------
@dataclass(frozen=True)
class PageText:
    """Text of one page. `page` is 1-indexed."""

    page: int
    text: str

    def to_dict(self) -> dict:
        return {"page": self.page, "text": self.text}


@dataclass
class IngestionResult:
    """What the app receives. Ingestion never raises; it returns this."""

    pages: list[PageText] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    error: Optional[str] = None  # human-readable message, None on success

    @property
    def ok(self) -> bool:
        return self.error is None

    def to_dict(self) -> dict:
        return {
            "ok": self.ok,
            "error": self.error,
            "warnings": list(self.warnings),
            "pages": [p.to_dict() for p in self.pages],
        }


# --------------------------------------------------------------------------
# Exceptions - each carries a clean, human-readable message
# --------------------------------------------------------------------------
class PdfIngestError(Exception):
    """Base class. `str(exc)` is always safe to show to the user."""

    default_message = "Could not read the PDF file"

    def __init__(self, message: Optional[str] = None):
        super().__init__(message or self.default_message)


class InputFileError(PdfIngestError):
    default_message = "The file could not be found or opened"


class EmptyFileError(PdfIngestError):
    default_message = "The file is empty (0 bytes)"


class NotAPdfError(PdfIngestError):
    default_message = "The file is not a PDF"


class CorruptedPdfError(PdfIngestError):
    default_message = "Invalid or corrupted PDF file"


class PasswordProtectedError(PdfIngestError):
    default_message = "The PDF is password-protected and cannot be read"
