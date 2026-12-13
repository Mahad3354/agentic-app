"""SCRUM-92 - upload and document edge cases. Real PDF files, real extraction, mocked Gemini.

Each test checks: a clear message, no crash, and no embedding (API) call for a rejected file.
"""

import pytest

from edge_helpers import NETWORKS_PAGES, make_pdf, make_scanned_pdf

multi_ingest = pytest.importorskip("multi_ingest")
from multi_ingest import ingest_batch  # noqa: E402

OK_STATUSES = ("ingested", "updated")


def one(report):
    assert len(report.results) == 1
    return report.results[0]


def test_01_empty_pdf(tmp_path, edge_library, edge_pipeline, edge_embedder):
    empty = tmp_path / "empty.pdf"
    empty.write_bytes(b"")
    r = one(ingest_batch([empty], edge_library, edge_pipeline))
    assert r.status not in OK_STATUSES and "empty" in r.message.lower()
    assert edge_embedder.calls == 0 and len(edge_library) == 0


def test_02_scanned_pdf_without_text(tmp_path, edge_library, edge_pipeline, edge_embedder):
    r = one(ingest_batch([make_scanned_pdf(tmp_path / "scanned.pdf")], edge_library, edge_pipeline))
    assert r.status not in OK_STATUSES
    assert "text" in r.message.lower()  # e.g. "No selectable text layer found in document"
    assert edge_embedder.calls == 0 and len(edge_library) == 0


def test_03_corrupted_pdf(tmp_path, edge_library, edge_pipeline, edge_embedder):
    bad = tmp_path / "corrupted.pdf"
    bad.write_bytes(b"%PDF-1.4\n1 0 obj << /Type /Catalog >> garbage \x00\xff\x00 no xref")
    r = one(ingest_batch([bad], edge_library, edge_pipeline))
    assert r.status not in OK_STATUSES and r.message and "Traceback" not in r.message
    assert edge_embedder.calls == 0


@pytest.mark.parametrize("name, data", [("notes.txt", b"just my notes"),
                                        ("slides.pdf", b"PK\x03\x04 this is really a .pptx/.docx zip")])
def test_04_non_pdf_upload(tmp_path, edge_library, edge_pipeline, edge_embedder, name, data):
    path = tmp_path / name
    path.write_bytes(data)
    r = one(ingest_batch([path], edge_library, edge_pipeline))
    assert r.status not in OK_STATUSES and "pdf" in r.message.lower()
    assert edge_embedder.calls == 0


def test_05_more_than_3_files(tmp_path, edge_library, edge_pipeline):
    files = [make_pdf(tmp_path / f"notes{i}.pdf", [f"Topic {i}: " + NETWORKS_PAGES[i % 3]]) for i in range(4)]
    report = ingest_batch(files, edge_library, edge_pipeline)
    statuses = [r.status for r in report.results]
    assert statuses[:3] == ["ingested"] * 3 and statuses[3] == "rejected"
    assert "Only 3 PDFs" in report.results[3].message
    assert len(edge_library.documents) == 3


def test_06_duplicate_upload(edge_library, edge_pipeline, edge_embedder, edge_networks_pdf, tmp_path):
    assert one(ingest_batch([edge_networks_pdf], edge_library, edge_pipeline)).status == "ingested"
    calls = edge_embedder.calls
    copy = tmp_path / "copy of networks.pdf"
    copy.write_bytes(edge_networks_pdf.read_bytes())  # same bytes, different name
    for path in (edge_networks_pdf, copy):
        r = one(ingest_batch([path], edge_library, edge_pipeline))
        assert r.status == "skipped" and r.api_calls == 0
    assert edge_embedder.calls == calls and len(edge_library.documents) == 1


def test_07_document_too_short_for_a_quiz(tmp_path, edge_library, edge_pipeline):
    quiz_agent = pytest.importorskip("quiz_agent")
    from edge_helpers import ScriptedGemini

    short = make_pdf(tmp_path / "short.pdf", ["TCP is reliable and uses a handshake."])  # one sentence
    assert one(ingest_batch([short], edge_library, edge_pipeline)).status == "ingested"
    gemini = ScriptedGemini()
    result = quiz_agent.QuizAgent(edge_library, gemini).generate_quiz(document="short.pdf", num_questions=5)
    assert result.status == "not_enough_content" and result.questions == []
    assert "not enough" in result.message.lower() or "too short" in result.message.lower()
    assert gemini.calls == 0  # no API call wasted
