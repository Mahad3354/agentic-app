"""Subtask 4 - known questions return the expected page (mocked embeddings).

No test here calls the Gemini API: questions and chunks are embedded with the
deterministic KeywordEmbedder from fakes_retrieval.py.
"""

import pytest

from fakes_retrieval import KeywordEmbedder, story3_chunks
from vector_retrieval import Retriever, load_or_build

KNOWN = [
    ("How does a binary search tree keep its keys ordered?", 13),
    ("What pivot does quicksort partition around?", 11),
    ("How are collisions handled in a hash table?", 12),
    ("What is the base case of a recursive call?", 7),
    ("Which shortest path algorithm uses weighted edges and relaxation?", 19),
    ("How does breadth-first search use a queue?", 17),
]


@pytest.mark.parametrize("question, page", KNOWN)
def test_known_question_returns_expected_page_first(store, embedder, question, page):
    result = Retriever(store, embedder).retrieve(question)
    assert result.chunks[0]["page_number"] == page
    assert len(result.chunks) == 3


def test_top3_all_come_from_the_expected_page(store, embedder):
    result = Retriever(store, embedder).retrieve("How does a binary search tree keep its keys ordered?")
    assert result.pages == [13, 13, 13]


def test_known_questions_after_restart_from_disk(index_path):
    """Build + save, then 'restart': load from disk and get the same pages."""
    builder = KeywordEmbedder()
    load_or_build(index_path, lambda: story3_chunks(builder))

    fresh = KeywordEmbedder()  # new process, nothing cached in memory
    store, built = load_or_build(index_path, lambda: story3_chunks(fresh))
    retriever = Retriever(store, fresh)
    pages = [retriever.retrieve(q).chunks[0]["page_number"] for q, _ in KNOWN]

    assert not built
    assert pages == [p for _, p in KNOWN]
    assert fresh.calls == [q for q, _ in KNOWN]  # only the questions were embedded


def test_unrelated_question_still_returns_3_low_scores(store, embedder):
    result = Retriever(store, embedder).retrieve("favourite pizza topping")
    assert len(result.chunks) == 3
    assert all(c["similarity_score"] < 0.3 for c in result.chunks)
