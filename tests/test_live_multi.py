"""Optional live test: real Gemini embeddings for two small real PDFs, then a re-run.

Needs the Sprint 1 stories combined, a key in .env, and an opt-in:
    RUN_LIVE_TESTS=1 python -m pytest -m live -v
"""

import os

import pytest

pytestmark = [
    pytest.mark.live,
    pytest.mark.skipif(os.getenv("RUN_LIVE_TESTS") != "1", reason="set RUN_LIVE_TESTS=1 to call the real API"),
]


def test_real_ingest_then_cache_hit(tmp_path):
    pytest.importorskip("pdf_ingest")
    from fakes_multi import write_real_pdf
    from multi_ingest import Library, Pipeline, ingest_batch

    a = write_real_pdf(tmp_path / "trees.pdf", ["A binary search tree keeps smaller keys on the left. " * 10])
    b = write_real_pdf(tmp_path / "tcp.pdf", ["TCP opens a connection with a three-way handshake. " * 10])
    lib_dir = tmp_path / "library"
    first = ingest_batch([a, b], Library.open(lib_dir), Pipeline())
    assert [r.status for r in first.results] == ["ingested", "ingested"] and first.api_calls >= 1

    again = ingest_batch([a, b], Library.open(lib_dir), Pipeline())
    assert [r.status for r in again.results] == ["skipped", "skipped"] and again.api_calls == 0
