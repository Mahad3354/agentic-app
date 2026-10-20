import pytest

from pdf_ingest import ingest_pdf
from pdf_ingest.models import NO_TEXT_WARNING


def test_golden_path_20_pages(text_pdf_20):
    result = ingest_pdf(text_pdf_20)
    assert result.ok
    assert [p.page for p in result.pages] == list(range(1, 21))
    for p in result.pages:
        assert f"MARKER-{p.page:02d}-END" in p.text


@pytest.mark.parametrize("fixture", ["empty_file", "non_pdf_file", "corrupted_pdf"])
def test_bad_files_return_error_not_crash(request, fixture):
    path = request.getfixturevalue(fixture)
    result = ingest_pdf(path)  # must not raise
    assert not result.ok
    assert result.pages == []
    assert result.error  # a readable message


def test_scanned_pdf_warns(scanned_pdf):
    result = ingest_pdf(scanned_pdf)
    assert result.ok
    assert NO_TEXT_WARNING in result.warnings