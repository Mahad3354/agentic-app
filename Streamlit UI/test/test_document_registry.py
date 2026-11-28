from io import BytesIO
from unittest.mock import Mock, patch
import pytest
from pypdf import PdfWriter
from document_registry import validate_uploads, DemoIndex, Document


def upload(name='notes.pdf', pages=1):
    writer = PdfWriter()
    for _ in range(pages):
        writer.add_blank_page(width=100, height=100)
    stream = BytesIO()
    writer.write(stream)
    file = Mock(name='upload')
    file.name = name
    file.getvalue.return_value = stream.getvalue()
    return file


def test_max_files():
    with pytest.raises(ValueError, match='maximum of 3'):
        validate_uploads([upload()]*4)


def test_non_pdf():
    with pytest.raises(ValueError, match='only PDF'):
        validate_uploads([upload('notes.txt')])


def test_fake_pdf():
    file = upload()
    file.getvalue.return_value = b'not a PDF'
    with pytest.raises(ValueError, match='only PDF'):
        validate_uploads([file])


def test_page_limit():
    with pytest.raises(ValueError, match='20-page'):
        validate_uploads([upload(pages=21)])


def test_valid_pdf():
    with patch('pypdf._page.PageObject.extract_text', return_value='Study notes'):
        docs = validate_uploads([upload(pages=20)])
    assert docs[0].pages == 20
    assert len(docs[0].chunks) == 20


def test_remove_updates_manifest_and_index():
    backend = DemoIndex()
    backend.ingest(Document('a', 'notes.pdf', 2, ('first', 'second')))
    backend.ingest(Document('b', 'other.pdf', 1, ('other',)))
    backend.remove('a')
    assert 'a' not in backend.list_documents()
    assert 'a' not in backend.index
    assert 'b' in backend.index


def test_duplicate_upload_is_idempotent():
    backend = DemoIndex()
    doc = Document('a', 'notes.pdf', 1, ('text',))
    backend.ingest(doc)
    backend.ingest(doc)
    assert len(backend.list_documents()) == 1
