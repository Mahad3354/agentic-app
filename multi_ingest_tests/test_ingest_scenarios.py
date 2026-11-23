"""Subtask 3 - the acceptance-criteria scenarios, with mocked embeddings.

1. two documents ingested into one index
2. duplicate document skipped (cache hit, no API quota)
3. bad file rejected while the rest of the batch completes
plus: restart reload without re-embedding, and (with replace=True) an updated PDF replacing its old version.
"""

import shutil

from fakes_multi import write_fake_pdf
from multi_ingest import Library, ingest_batch
from multi_ingest.batch import INGESTED, REJECTED, SKIPPED, UPDATED


def test_1_two_documents_ingested_into_one_index(course_pdfs, library_dir, fake_pipeline):
    library = Library.open(library_dir)
    report = ingest_batch([course_pdfs.algorithms, course_pdfs.networks], library, fake_pipeline)

    assert [r.status for r in report.results] == [INGESTED, INGESTED]
    assert {i["document_name"] for i in library.documents.values()} == {"algorithms.pdf", "networks.pdf"}
    assert len(library) == sum(r.chunks for r in report.results) > 0
    assert fake_pipeline.embed.requests == report.api_calls > 0
    for c in library.chunks:  # metadata on every chunk
        assert c["document_name"] and c["page_number"] and c["chunk_id"]


def test_2_duplicate_document_is_skipped_with_no_api_calls(course_pdfs, library_dir, fake_pipeline, tmp_path):
    ingest_batch([course_pdfs.algorithms], Library.open(library_dir), fake_pipeline)
    requests_after_first = fake_pipeline.embed.requests
    extractions_after_first = list(fake_pipeline.extract.calls)

    renamed = tmp_path / "algorithms (copy).pdf"
    shutil.copy(course_pdfs.algorithms, renamed)
    library = Library.open(library_dir)  # restart in between
    report = ingest_batch([course_pdfs.algorithms, renamed], library, fake_pipeline)

    assert [r.status for r in report.results] == [SKIPPED, SKIPPED]
    assert all("cache hit, no API quota used" in r.message for r in report.results)
    assert "Already ingested as 'algorithms.pdf'" in report.results[1].message
    assert fake_pipeline.embed.requests == requests_after_first  # no new quota
    assert fake_pipeline.extract.calls == extractions_after_first  # not even re-extracted
    assert report.api_calls == 0 and len(library.documents) == 1


def test_2b_same_file_twice_in_one_batch(course_pdfs, library_dir, fake_pipeline):
    report = ingest_batch([course_pdfs.networks, course_pdfs.networks], Library.open(library_dir), fake_pipeline)
    assert [r.status for r in report.results] == [INGESTED, SKIPPED]


def test_3_bad_file_rejected_and_rest_of_batch_processed(course_pdfs, bad_files, library_dir, fake_pipeline):
    library = Library.open(library_dir)
    report = ingest_batch([course_pdfs.algorithms, bad_files / "corrupted.pdf", course_pdfs.signals],
                          library, fake_pipeline)

    algorithms, corrupted, signals = report.results
    assert corrupted.status == REJECTED and corrupted.message == "Invalid or corrupted PDF file"
    assert algorithms.status == INGESTED and signals.status == INGESTED
    assert {i["document_name"] for i in library.documents.values()} == {"algorithms.pdf", "signals.pdf"}


def test_4_saved_index_reloads_on_restart_without_re_embedding(course_pdfs, library_dir, fake_pipeline):
    first = Library.open(library_dir)
    ingest_batch([course_pdfs.algorithms, course_pdfs.networks, course_pdfs.signals], first, fake_pipeline)
    requests = fake_pipeline.embed.requests

    restarted = Library.open(library_dir)
    assert restarted.chunks == first.chunks and restarted.documents == first.documents
    assert fake_pipeline.embed.requests == requests
    hits = restarted.search(restarted.index.reconstruct(0).tolist(), k=3)
    assert hits[0][0] == first.chunks[0]


def test_5_updated_pdf_replaces_old_version_with_replace(course_pdfs, library_dir, fake_pipeline):
    library = Library.open(library_dir)
    ingest_batch([course_pdfs.algorithms], library, fake_pipeline)
    old_doc = next(iter(library.documents))

    write_fake_pdf(course_pdfs.algorithms, ["new edition page one about graphs", "page two about heaps"])
    report = ingest_batch([course_pdfs.algorithms], library, fake_pipeline, replace=True)

    assert report.results[0].status == UPDATED and old_doc in report.results[0].message
    assert len(library.documents) == 1 and old_doc not in library.documents
    assert {c["page_number"] for c in library.chunks} == {1, 2}
    assert len(Library.load(library_dir)) == len(library)  # replacement was saved
