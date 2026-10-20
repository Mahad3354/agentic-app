import logging

from .models import IngestionResult, PageText, PdfIngestError
from .pipeline import ingest_pdf

logging.getLogger("pdf_ingest").addHandler(logging.NullHandler())