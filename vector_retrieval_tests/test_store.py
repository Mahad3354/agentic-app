"""Subtask 1 tests - FAISS index build, save, load (no re-embedding), search."""

import json

import pytest

from fakes_retrieval import DIM, KeywordEmbedder, story2_chunks, story3_chunks
from vector_retrieval.store import (
    CHUNKS_FILE,
    INDEX_FILE,
    META_FILE,
    VectorStore,
    VectorStoreError,
    index_dir,
    load_or_build,
)


# --- build ------------------------------------------------------------------
def test_build_from_story3_output(store):
    assert len(store) == 60 and store.dim == DIM
    assert set(store.chunks[0]) == {"chunk_id", "page_number", "text"}  # vectors live in FAISS only
    assert store.meta == {"version": 1, "dim": DIM, "count": 60, "model": "mock-keyword-embedder"}


@pytest.mark.parametrize("chunks, msg", [
    ([], "No chunks to index"),
    ([{"chunk_id": "a", "page_number": 1, "text": "x"}], "missing 'embedding'"),
    ([{"chunk_id": "a", "page_number": 1, "text": "x", "embedding": [1.0, 0.0]},
      {"chunk_id": "a", "page_number": 1, "text": "y", "embedding": [0.0, 1.0]}], "Duplicate chunk_id"),
    ([{"chunk_id": "a", "page_number": 1, "text": "x", "embedding": [1.0, 0.0]},
      {"chunk_id": "b", "page_number": 1, "text": "y", "embedding": [1.0]}], "same size"),
    ([{"chunk_id": "a", "page_number": 1, "text": "x", "embedding": [float("nan"), 1.0]}], "NaN"),
    ([{"chunk_id": "a", "page_number": 1, "text": "x", "embedding": [0.0, 0.0]}], "all zeros"),
])
def test_bad_input_gives_readable_error(chunks, msg):
    with pytest.raises(VectorStoreError, match=msg):
        VectorStore.build(chunks)


# --- save / load ------------------------------------------------------------
def test_save_writes_three_files(store, index_path):
    store.save(index_path)
    assert sorted(p.name for p in index_path.iterdir()) == sorted([INDEX_FILE, CHUNKS_FILE, META_FILE])
    assert VectorStore.exists(index_path)


def test_load_restores_identical_index(store, index_path, embedder):
    store.save(index_path)
    loaded = VectorStore.load(index_path)
    assert len(loaded) == 60 and loaded.chunks == store.chunks and loaded.meta == store.meta
    q = embedder.vector("quicksort pivot")
    assert loaded.search(q) == store.search(q)


def test_restart_loads_from_disk_with_zero_embedding_calls(index_path):
    embedder = KeywordEmbedder()
    builds = []

    def build():
        builds.append(1)
        return story3_chunks(embedder)

    first, built_first = load_or_build(index_path, build)
    calls_after_build = len(embedder.calls)

    # "restart": brand-new embedder, nothing in memory
    embedder2 = KeywordEmbedder()
    second, built_second = load_or_build(index_path, lambda: story3_chunks(embedder2))

    assert built_first and not built_second
    assert builds == [1] and calls_after_build == 60
    assert embedder2.calls == []  # zero embedding calls for the indexed document
    assert len(second) == len(first) == 60


def test_load_missing_index(tmp_path):
    with pytest.raises(VectorStoreError, match="No saved index"):
        VectorStore.load(tmp_path / "nothing")


def test_load_damaged_index(store, index_path):
    store.save(index_path)
    (index_path / INDEX_FILE).write_bytes(b"garbage")
    with pytest.raises(VectorStoreError, match="damaged"):
        VectorStore.load(index_path)


def test_load_inconsistent_files(store, index_path):
    store.save(index_path)
    chunks = json.loads((index_path / CHUNKS_FILE).read_text())
    (index_path / CHUNKS_FILE).write_text(json.dumps(chunks[:-1]))
    with pytest.raises(VectorStoreError, match="do not match"):
        VectorStore.load(index_path)


def test_save_overwrites_cleanly(store, index_path):
    store.save(index_path)
    store.save(index_path)
    assert len(list(index_path.iterdir())) == 3  # no temp files left behind


def test_index_dir_per_document(tmp_path):
    assert index_dir("lecture1", tmp_path) == tmp_path / "lecture1"


# --- search -----------------------------------------------------------------
def test_search_best_first_with_cosine_scores(store, embedder):
    hits = store.search(embedder.vector("heap priority queue heapify"), k=3)
    scores = [s for _, s in hits]
    assert len(hits) == 3 and scores == sorted(scores, reverse=True)
    assert all(-1.0 <= s <= 1.0 for s in scores)
    assert hits[0][0]["page_number"] == 15


def test_small_index_returns_fewer_results():
    tiny = VectorStore.build([{"chunk_id": "only", "page_number": 1, "text": "x", "embedding": [1.0, 0.0]}])
    assert [c["chunk_id"] for c, _ in tiny.search([1.0, 0.0], k=3)] == ["only"]


def test_ties_are_broken_by_index_order():
    same = [1.0, 0.0, 0.0]
    tie = VectorStore.build([
        {"chunk_id": f"c{i}", "page_number": i, "text": "t", "embedding": same} for i in range(5)
    ])
    for _ in range(3):  # deterministic every time
        assert [c["chunk_id"] for c, _ in tie.search(same, k=3)] == ["c0", "c1", "c2"]


def test_wrong_query_dimension(store):
    with pytest.raises(VectorStoreError, match="768"):
        store.search([1.0, 0.0, 0.0])


def test_invalid_k(store, embedder):
    with pytest.raises(VectorStoreError):
        store.search(embedder.vector("x"), k=0)


def test_build_accepts_plain_story2_plus_vectors():
    chunks = story2_chunks()[:2]
    for c, v in zip(chunks, ([1.0, 0.0], [0.0, 1.0])):
        c["embedding"] = v
    assert len(VectorStore.build(chunks)) == 2
