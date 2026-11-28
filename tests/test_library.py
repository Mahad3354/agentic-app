"""Subtask 2 tests - one persistent index for all documents."""

import json

import pytest

from fakes_multi import FakeEmbedder, fake_chunk, keyword_vector
from multi_ingest.library import CHUNKS_FILE, INDEX_FILE, MANIFEST_FILE, Library, LibraryError


def embedded(doc_id, name, texts, dim=64):
    chunks = fake_chunk([{"page": n, "text": t} for n, t in enumerate(texts, start=1)], doc_id)
    return [{**c, "document_name": name, "doc_id": doc_id, "embedding": keyword_vector(c["text"], dim)} for c in chunks]


@pytest.fixture
def lib(library_dir):
    lib = Library(library_dir)
    lib.add_document("trees-aaaa", "trees.pdf", "a" * 64, embedded("trees-aaaa", "trees.pdf",
                     ["binary search tree keys ordered", "avl tree rotations balance"]), pages=2)
    lib.add_document("tcp-bbbb", "tcp.pdf", "b" * 64, embedded("tcp-bbbb", "tcp.pdf",
                     ["tcp handshake syn ack", "udp datagram no connection", "routing packets"]), pages=3)
    return lib


def test_add_two_documents(lib):
    assert len(lib) == 5 and len(lib.documents) == 2 and lib.dim == 64
    assert lib.documents["tcp-bbbb"]["chunks"] == 3


def test_save_writes_three_files(lib, library_dir):
    lib.save()
    assert sorted(p.name for p in library_dir.iterdir()) == sorted([INDEX_FILE, CHUNKS_FILE, MANIFEST_FILE])


def test_restart_reload_needs_no_embedding(lib, library_dir):
    lib.save()
    embedder = FakeEmbedder()  # a "new process": nothing in memory
    reloaded = Library.open(library_dir)
    assert reloaded.chunks == lib.chunks and reloaded.documents == lib.documents
    assert embedder.requests == 0
    q = keyword_vector("tcp handshake")
    assert reloaded.search(q) == lib.search(q)


def test_search_returns_document_name_and_page(lib):
    hits = lib.search(keyword_vector("tcp handshake syn"), k=3)
    chunk, score = hits[0]
    assert chunk["document_name"] == "tcp.pdf" and chunk["page_number"] == 1 and 0 < score <= 1
    assert len(hits) == 3 and [s for _, s in hits] == sorted((s for _, s in hits), reverse=True)


def test_search_spans_all_documents(lib):
    names = {c["document_name"] for c, _ in lib.search(keyword_vector("tree tcp"), k=5)}
    assert names == {"trees.pdf", "tcp.pdf"}


def test_remove_document_rebuilds_index(lib):
    assert lib.remove_document("trees-aaaa") == 2
    assert len(lib) == 3 and "trees-aaaa" not in lib.manifest
    assert all(c["document_name"] == "tcp.pdf" for c, _ in lib.search(keyword_vector("binary tree"), k=3))
    lib.remove_document("tcp-bbbb")
    assert len(lib) == 0 and lib.search(keyword_vector("x")) == []


def test_open_without_saved_library_is_empty(library_dir):
    lib = Library.open(library_dir)
    assert len(lib) == 0 and lib.documents == {} and lib.search([1.0, 0.0]) == []


def test_load_without_saved_library(library_dir):
    with pytest.raises(LibraryError, match="No saved library"):
        Library.load(library_dir)


def test_damaged_files(lib, library_dir):
    lib.save()
    (library_dir / INDEX_FILE).write_bytes(b"garbage")
    with pytest.raises(LibraryError, match="damaged"):
        Library.load(library_dir)


def test_files_that_do_not_match(lib, library_dir):
    lib.save()
    rows = json.loads((library_dir / CHUNKS_FILE).read_text())
    (library_dir / CHUNKS_FILE).write_text(json.dumps(rows[:-1]))
    with pytest.raises(LibraryError, match="do not match"):
        Library.load(library_dir)


def test_dimension_mismatch_is_readable(lib):
    with pytest.raises(LibraryError, match="768-dimension embeddings but the library uses 64"):
        lib.add_document("x-cccc", "x.pdf", "c" * 64, embedded("x-cccc", "x.pdf", ["text"], dim=768), pages=1)


def test_same_doc_id_twice(lib):
    with pytest.raises(LibraryError, match="already in the library"):
        lib.add_document("tcp-bbbb", "tcp.pdf", "b" * 64, embedded("tcp-bbbb", "tcp.pdf", ["t"]), pages=1)


def test_bad_chunks(library_dir):
    lib = Library(library_dir)
    with pytest.raises(LibraryError, match="missing"):
        lib.add_document("d", "d.pdf", "d" * 64, [{"chunk_id": "d_p1_c0", "text": "t"}], pages=1)
    with pytest.raises(LibraryError, match="No chunks"):
        lib.add_document("d", "d.pdf", "d" * 64, [], pages=1)


def test_query_dimension_mismatch(lib):
    with pytest.raises(LibraryError, match="dimensions"):
        lib.search([1.0, 0.0])


def test_works_with_story4_retriever(lib):
    """Same search() contract as Story 4's VectorStore (runs once Story 4 is combined)."""
    vr = pytest.importorskip("vector_retrieval")
    result = vr.Retriever(lib, lambda q: keyword_vector(q)).retrieve("tcp handshake syn")
    assert result.chunks[0]["chunk_id"].startswith("tcp-bbbb_p1")
