"""Shared fixtures (helpers live in fakes_multi.py). No fixture calls the Gemini API."""

from types import SimpleNamespace

import pytest

from fakes_multi import FakeEmbedder, FakeExtractor, course_pages, fake_chunk, write_fake_pdf
from multi_ingest.sprint1 import Pipeline


@pytest.fixture
def fake_pipeline():
    return Pipeline(extract=FakeExtractor(), chunk=fake_chunk, embed=FakeEmbedder())


@pytest.fixture
def library_dir(tmp_path):
    return tmp_path / "data" / "library"


@pytest.fixture
def course_pdfs(tmp_path):
    """Three valid 20-page course PDFs (fake format)."""
    folder = tmp_path / "uploads"
    folder.mkdir()
    return SimpleNamespace(**{
        name.removesuffix(".pdf"): write_fake_pdf(folder / name, course_pages(name))
        for name in ("algorithms.pdf", "networks.pdf", "signals.pdf")
    })


@pytest.fixture
def bad_files(tmp_path):
    folder = tmp_path / "bad"
    folder.mkdir()
    (folder / "notes.txt").write_text("just my notes, not a PDF")
    (folder / "corrupted.pdf").write_bytes(b"%PDF-1.4\nCORRUPT garbage \x00\xff")
    (folder / "empty.pdf").write_bytes(b"")
    write_fake_pdf(folder / "scanned.pdf", ["", "   ", ""])
    return folder
