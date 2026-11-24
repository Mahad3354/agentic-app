"""Subtask 1 tests - multi-PDF batches, metadata enrichment, per-file validation."""

import pytest

from fakes_multi import course_pages, write_fake_pdf
from multi_ingest.batch import FAILED, INGESTED, REJECTED, ingest_batch
from multi_ingest.library import Library


def run(paths, library_dir, pipeline):
    library = Library.open(library_dir)
    return ingest_batch(paths, library, pipeline), library


def test_three_pdfs_of_20_pages_into_one_index(course_pdfs, library_dir, fake_pipeline):
    report, library = run([course_pdfs.algorithms, course_pdfs.networks, course_pdfs.signals], library_dir, fake_pipeline)
    assert [r.status for r in report.results] == [INGESTED] * 3
    assert all(r.pages == 20 for r in report.results)
    assert len(library.documents) == 3 and len(library) == sum(r.chunks for r in report.results)
    assert report.all_ok


def test_every_chunk_stores_document_name_page_number_and_chunk_id(course_pdfs, library_dir, fake_pipeline):
    _, library = run([course_pdfs.algorithms, course_pdfs.networks], library_dir, fake_pipeline)
    for c in library.chunks:
        assert set(c) == {"chunk_id", "doc_id", "document_name", "page_number", "text"}
        assert c["document_name"] in ("algorithms.pdf", "networks.pdf")
        assert 1 <= c["page_number"] <= 20
        assert c["chunk_id"].startswith(c["doc_id"] + "_p")
    assert {c["document_name"] for c in library.chunks} == {"algorithms.pdf", "networks.pdf"}


def test_chunk_ids_are_unique_across_documents(course_pdfs, library_dir, fake_pipeline):
    _, library = run([course_pdfs.algorithms, course_pdfs.networks], library_dir, fake_pipeline)
    ids = [c["chunk_id"] for c in library.chunks]
    assert len(ids) == len(set(ids))
    assert {c["doc_id"].rsplit("-", 1)[0] for c in library.chunks} == {"algorithms", "networks"}


def test_two_different_files_with_the_same_name_are_both_kept(course_pdfs, library_dir, fake_pipeline, tmp_path):
    other = tmp_path / "course-b"
    other.mkdir()
    same_name = write_fake_pdf(other / "algorithms.pdf", ["another course's lecture about graphs and heaps"])
    report, library = run([course_pdfs.algorithms, same_name], library_dir, fake_pipeline)
    assert [r.status for r in report.results] == [INGESTED, INGESTED]
    assert "both are kept" in report.results[1].warnings[0]
    assert len(library.documents) == 2 and len({c["doc_id"] for c in library.chunks}) == 2
    ids = [c["chunk_id"] for c in library.chunks]
    assert len(ids) == len(set(ids))  # same file name, still unique chunk IDs


def test_embedder_receives_document_metadata(course_pdfs, library_dir, fake_pipeline):
    seen = []
    real = fake_pipeline.embed
    fake_pipeline.embed = lambda chunks: (seen.extend(chunks), real(chunks))[1]
    run([course_pdfs.algorithms], library_dir, fake_pipeline)
    assert all(c["document_name"] == "algorithms.pdf" and "doc_id" in c for c in seen)


@pytest.mark.parametrize("bad, reason", [
    ("notes.txt", "The file is not a PDF"),
    ("corrupted.pdf", "Invalid or corrupted PDF file"),
    ("empty.pdf", "The file is empty (0 bytes)"),
    ("scanned.pdf", "No selectable text found"),
])
@pytest.mark.parametrize("position", [0, 1, 2])
def test_bad_file_is_rejected_and_the_others_are_processed(course_pdfs, bad_files, library_dir, fake_pipeline,
                                                          bad, reason, position):
    files = [course_pdfs.algorithms, course_pdfs.networks]
    files.insert(position, bad_files / bad)
    report, library = run(files, library_dir, fake_pipeline)
    statuses = {r.document_name: r for r in report.results}
    assert statuses[bad].status == REJECTED and statuses[bad].message.startswith(reason)
    assert statuses["algorithms.pdf"].status == INGESTED and statuses["networks.pdf"].status == INGESTED
    assert set(info["document_name"] for info in library.documents.values()) == {"algorithms.pdf", "networks.pdf"}
    assert statuses[bad].api_calls == 0


def test_missing_file_and_directory_are_rejected(tmp_path, library_dir, fake_pipeline):
    report, _ = run([tmp_path / "nope.pdf", tmp_path], library_dir, fake_pipeline)
    assert [(r.status, r.message) for r in report.results] == [(REJECTED, "File not found"), (REJECTED, "Not a file")]


def test_more_than_3_files_only_first_3_processed(course_pdfs, tmp_path, library_dir, fake_pipeline):
    fourth = write_fake_pdf(tmp_path / "extra.pdf", ["extra page text"])
    report, library = run([course_pdfs.algorithms, course_pdfs.networks, course_pdfs.signals, fourth],
                          library_dir, fake_pipeline)
    assert [r.status for r in report.results] == [INGESTED, INGESTED, INGESTED, REJECTED]
    assert "Only 3 PDFs" in report.results[3].message and len(library.documents) == 3


def test_over_20_pages_keeps_first_20_with_warning(tmp_path, library_dir, fake_pipeline):
    long_pdf = write_fake_pdf(tmp_path / "long.pdf", [f"page {n} text about trees" for n in range(1, 23)])
    report, library = run([long_pdf], library_dir, fake_pipeline)
    r = report.results[0]
    assert r.status == INGESTED and r.pages == 20
    assert r.warnings == ["PDF has 22 pages; only the first 20 were extracted"]
    assert max(c["page_number"] for c in library.chunks) == 20


def test_embedding_failure_fails_one_file_only(course_pdfs, library_dir, fake_pipeline):
    class EmbeddingError(Exception):
        pass

    fake_pipeline.embed.error = EmbeddingError("Gemini API rate limit reached (429). Still failing after 3 retries.")
    report, library = run([course_pdfs.algorithms, course_pdfs.networks], library_dir, fake_pipeline)
    first, second = report.results
    assert first.status == FAILED and "rate limit" in first.message
    assert second.status == INGESTED
    assert {c["document_name"] for c in library.chunks} == {"networks.pdf"}  # nothing half-added
    assert not report.all_ok


def test_unexpected_error_in_one_file_does_not_stop_the_batch(course_pdfs, library_dir, fake_pipeline):
    real_chunk = fake_pipeline.chunk

    def flaky(pages, doc_id):
        if doc_id.startswith("algorithms"):
            raise RuntimeError("bug")
        return real_chunk(pages, doc_id)

    fake_pipeline.chunk = flaky
    report, _ = run([course_pdfs.algorithms, course_pdfs.networks], library_dir, fake_pipeline)
    assert report.results[0].status == FAILED and "Unexpected error" in report.results[0].message
    assert report.results[1].status == INGESTED


def test_api_key_is_never_in_a_message(course_pdfs, library_dir, fake_pipeline):
    fake_pipeline.embed.error = Exception("bad key AIzaSyTESTONLY0000000000000000000abcd")
    report, _ = run([course_pdfs.algorithms], library_dir, fake_pipeline)
    assert "AIza" not in report.results[0].message and "****" in report.results[0].message


def test_library_is_saved_after_each_document(course_pdfs, library_dir, fake_pipeline):
    calls = {"n": 0}
    real = fake_pipeline.embed

    def second_one_crashes(chunks):
        calls["n"] += 1
        if calls["n"] == 2:
            raise KeyboardInterrupt  # e.g. the user stops the program mid-batch
        return real(chunks)

    fake_pipeline.embed = second_one_crashes
    with pytest.raises(KeyboardInterrupt):
        run([course_pdfs.algorithms, course_pdfs.networks], library_dir, fake_pipeline)
    assert [i["document_name"] for i in Library.load(library_dir).documents.values()] == ["algorithms.pdf"]


def test_stage_timings_recorded(course_pdfs, library_dir, fake_pipeline):
    r = run([course_pdfs.algorithms], library_dir, fake_pipeline)[0].results[0]
    assert set(r.stages) == {"extract", "chunk", "embed", "index"} and r.seconds >= sum(r.stages.values()) * 0.9


def test_report_summary(course_pdfs, bad_files, library_dir, fake_pipeline):
    report, _ = run([course_pdfs.algorithms, bad_files / "notes.txt"], library_dir, fake_pipeline)
    assert report.summary().startswith("1 ingested, 1 rejected | ")
    assert course_pages("algorithms.pdf")  # fixture data sanity
