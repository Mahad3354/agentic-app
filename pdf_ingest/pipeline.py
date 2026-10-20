"""Glue: validate -> extract -> detect scanned. The only public entry point.

`ingest_pdf()` NEVER raises. Every failure becomes `IngestionResult.error`
(a readable message); non-fatal issues become entries in `.warnings`.
"""

from __future__ import annotations

import logging

from . import extractor, scan_detection, validation
from .models import MAX_PAGES, IngestionResult, PdfIngestError

logger = logging.getLogger("pdf_ingest")


def ingest_pdf(path, max_pages: int = MAX_PAGES) -> IngestionResult:
    result = IngestionResult()
    try:
        valid_path = validation.validate_pdf(path)

        total = extractor.page_count(valid_path)
        result.pages = extractor.extract_pages(valid_path, max_pages=max_pages)
        if total > max_pages:
            result.warnings.append(
                f"PDF has {total} pages; only the first {max_pages} were extracted"
            )

        warning = scan_detection.check_text_layer(result.pages)
        if warning:
            result.warnings.append(warning)

    except PdfIngestError as exc:
        result.pages = []
        result.error = str(exc)
    except Exception:  # last-resort safety net: the app must not crash
        logger.exception("Unexpected error during PDF ingestion")
        result.pages = []
        result.error = "Unexpected error while reading the PDF file"
    return result
