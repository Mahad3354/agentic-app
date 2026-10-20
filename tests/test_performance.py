import time

from pdf_ingest import ingest_pdf


def test_20_page_pdf_extracts_within_10_seconds(text_pdf_20):
    start = time.perf_counter()
    result = ingest_pdf(text_pdf_20)
    elapsed = time.perf_counter() - start

    print(f"\n20-page extraction took {elapsed:.3f}s")
    assert result.ok and len(result.pages) == 20
    assert elapsed <= 10