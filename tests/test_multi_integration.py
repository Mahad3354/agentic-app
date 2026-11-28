"""Combined-repo integration: real Stories 1-3 (+4) with real PDFs; only Gemini is faked.

Skipped in the standalone project; runs once the Sprint 1 stories are in the same repo.
"""

import shutil

import pytest

pytest.importorskip("pymupdf")
pytest.importorskip("pdf_ingest")
pytest.importorskip("text_chunking")
gemini = pytest.importorskip("gemini_embeddings")

from fakes_multi import course_pages, keyword_vector, write_real_pdf  # noqa: E402
from multi_ingest import Library, Pipeline, gemini_embedder, ingest_batch  # noqa: E402
from multi_ingest.batch import INGESTED, REJECTED, SKIPPED  # noqa: E402

KEY = "AIzaSyTESTONLY0000000000000000000abcd"


class KeywordClient:
    """Stands in for Story 3's GeminiClient (same .embed signature); counts requests."""

    def __init__(self):
        self.requests = 0

    def embed(self, texts, task_type="RETRIEVAL_DOCUMENT"):
        self.requests += 1
        return [keyword_vector(t, 768) for t in texts]


@pytest.fixture
def real(tmp_path):
    folder = tmp_path / "uploads"
    folder.mkdir()
    pdfs = {name: write_real_pdf(folder / name, course_pages(name)) for name in ("algorithms.pdf", "networks.pdf", "signals.pdf")}
    (folder / "notes.txt").write_text("not a pdf")
    (folder / "corrupted.pdf").write_bytes(b"%PDF-1.4\n" + b"\x00\xff\x13garbage not a real pdf body" * 50)
    (folder / "empty.pdf").write_bytes(b"")
    write_real_pdf(folder / "scanned.pdf", ["", ""])

    import pymupdf
    with pymupdf.open(str(pdfs["networks.pdf"])) as doc:
        doc.save(str(folder / "locked.pdf"), encryption=pymupdf.PDF_ENCRYPT_AES_256, user_pw="s", owner_pw="o")

    client = KeywordClient()
    settings = gemini.Settings(api_key=KEY, cache_path=str(tmp_path / ".cache" / "embeddings.json"))
    pipeline = Pipeline(embed=gemini_embedder(settings, client=client))  # real Story 1 + 2, real Story 3 batching/cache
    return folder, pipeline, client, settings, tmp_path / "data" / "library"


def test_three_real_20_page_pdfs(real):
    folder, pipeline, client, _, lib_dir = real
    library = Library.open(lib_dir)
    report = ingest_batch([folder / "algorithms.pdf", folder / "networks.pdf", folder / "signals.pdf"], library, pipeline)
    assert [r.status for r in report.results] == [INGESTED] * 3
    assert all(r.pages == 20 for r in report.results)
    assert client.requests == report.api_calls > 0
    assert all(len(c["text"]) <= 1000 for c in library.chunks)  # Story 2 chunk size
    assert {c["document_name"] for c in library.chunks} == {"algorithms.pdf", "networks.pdf", "signals.pdf"}


@pytest.mark.parametrize("bad, message", [
    ("notes.txt", "The file is not a PDF"),
    ("corrupted.pdf", "Invalid or corrupted PDF file"),
    ("empty.pdf", "The file is empty (0 bytes)"),
    ("locked.pdf", "password-protected"),
    ("scanned.pdf", "No selectable text found"),
])
def test_real_bad_files_rejected_with_story1_messages(real, bad, message):
    folder, pipeline, _, _, lib_dir = real
    report = ingest_batch([folder / bad, folder / "algorithms.pdf"], Library.open(lib_dir), pipeline)
    assert report.results[0].status == REJECTED and message in report.results[0].message
    assert report.results[1].status == INGESTED


def test_duplicate_real_pdf_uses_no_quota(real, tmp_path):
    folder, pipeline, client, _, lib_dir = real
    ingest_batch([folder / "algorithms.pdf"], Library.open(lib_dir), pipeline)
    before = client.requests
    copy = shutil.copy(folder / "algorithms.pdf", tmp_path / "renamed.pdf")
    report = ingest_batch([copy], Library.open(lib_dir), pipeline)
    assert report.results[0].status == SKIPPED and client.requests == before


def test_story3_cache_saves_quota_even_if_the_library_is_deleted(real):
    folder, pipeline, client, settings, lib_dir = real
    ingest_batch([folder / "signals.pdf"], Library.open(lib_dir), pipeline)
    before = client.requests
    shutil.rmtree(lib_dir)  # library gone, Story 3 embedding cache still on disk

    fresh = Pipeline(embed=gemini_embedder(settings, client=client))
    report = ingest_batch([folder / "signals.pdf"], Library.open(lib_dir), fresh)
    assert report.results[0].status == INGESTED and client.requests == before and report.api_calls == 0


def test_restart_and_story4_search_over_the_library(real):
    vr = pytest.importorskip("vector_retrieval")
    folder, pipeline, client, _, lib_dir = real
    ingest_batch([folder / "algorithms.pdf", folder / "networks.pdf"], Library.open(lib_dir), pipeline)
    before = client.requests

    library = Library.open(lib_dir)  # restart
    result = vr.Retriever(library, lambda q: keyword_vector(q, 768)).retrieve("tcp handshake socket routing")
    assert client.requests == before  # no re-embedding
    hit = result.chunks[0]["chunk_id"]
    assert next(c for c in library.chunks if c["chunk_id"] == hit)["document_name"] == "networks.pdf"
