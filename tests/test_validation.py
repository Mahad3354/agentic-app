"""Subtask 2 tests - input validation."""

import pytest

from pdf_ingest.models import (
    CorruptedPdfError,
    EmptyFileError,
    InputFileError,
    NotAPdfError,
    PasswordProtectedError,
)
from pdf_ingest.validation import validate_pdf


def test_valid_pdf_passes(text_pdf_3):
    assert validate_pdf(text_pdf_3) == text_pdf_3


def test_empty_file(empty_file):
    with pytest.raises(EmptyFileError, match="empty"):
        validate_pdf(empty_file)


def test_non_pdf_file(non_pdf_file):
    with pytest.raises(NotAPdfError, match="not a PDF"):
        validate_pdf(non_pdf_file)


def test_corrupted_pdf(corrupted_pdf):
    with pytest.raises(CorruptedPdfError, match="Invalid or corrupted PDF file"):
        validate_pdf(corrupted_pdf)


def test_password_protected_pdf(password_pdf):
    with pytest.raises(PasswordProtectedError, match="password"):
        validate_pdf(password_pdf)


def test_missing_file(tmp_path):
    with pytest.raises(InputFileError, match="not found"):
        validate_pdf(tmp_path / "nope.pdf")


def test_directory_is_rejected(tmp_path):
    with pytest.raises(InputFileError):
        validate_pdf(tmp_path)


@pytest.mark.parametrize("bad", [None, "", "   "])
def test_missing_path_argument(bad):
    with pytest.raises(InputFileError, match="No file path"):
        validate_pdf(bad)


def test_pdf_header_after_small_junk_prefix_is_accepted(text_pdf_3, tmp_path):
    p = tmp_path / "prefixed.pdf"
    p.write_bytes(b"junk\n" + text_pdf_3.read_bytes())
    validate_pdf(p)  # spec allows junk before %PDF- (within first 1 KB)
