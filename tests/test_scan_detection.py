"""Subtask 3 tests - scanned / no-text-layer detection (pure unit tests)."""

import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from pdf_ingest.models import MIN_TEXT_CHARS, NO_TEXT_WARNING, PageText
from pdf_ingest.scan_detection import check_text_layer, count_text_chars, has_text_layer


def pages(*texts):
    return [PageText(page=i, text=t) for i, t in enumerate(texts, start=1)]


def test_no_pages_means_no_text():
    assert check_text_layer([]) == NO_TEXT_WARNING


def test_empty_strings_warn():
    assert check_text_layer(pages("", "", "")) == NO_TEXT_WARNING


def test_whitespace_only_warns():
    assert check_text_layer(pages("  \n\t ", "\n\n", " ")) == NO_TEXT_WARNING


def test_negligible_text_warns():
    assert check_text_layer(pages("1", "2")) == NO_TEXT_WARNING  # just page numbers


def test_real_text_does_not_warn():
    assert check_text_layer(pages("Hello world, this is course content.")) is None


def test_text_is_counted_across_all_pages():
    half = "x" * (MIN_TEXT_CHARS // 2)
    assert has_text_layer(pages(half, half))
    assert count_text_chars(pages(" a b ", "c\nd")) == 4


def test_warning_is_logged_not_raised(caplog):
    with caplog.at_level(logging.WARNING, logger="pdf_ingest"):
        check_text_layer(pages(""))
    assert NO_TEXT_WARNING in caplog.text
