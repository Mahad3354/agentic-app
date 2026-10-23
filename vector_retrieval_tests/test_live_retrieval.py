"""Optional live test: real Gemini query embedding + search under 2 seconds.

Needs Story 3 combined, a key in .env, and an opt-in:
    RUN_LIVE_TESTS=1 python -m pytest -m live -v
"""

import os

import pytest

pytestmark = [
    pytest.mark.live,
    pytest.mark.skipif(os.getenv("RUN_LIVE_TESTS") != "1", reason="set RUN_LIVE_TESTS=1 to call the real API"),
]


def test_real_end_to_end_retrieval_under_2_seconds():
    gemini = pytest.importorskip("gemini_embeddings")
    from vector_retrieval import Retriever, VectorStore, gemini_query_embedder

    settings = gemini.load_settings()
    client = gemini.GeminiClient(settings)
    texts = ["A binary search tree keeps smaller keys in the left subtree.",
             "Quicksort partitions the array around a pivot.",
             "A hash table resolves collisions with chaining."]
    vectors = client.embed(texts)
    store = VectorStore.build([
        {"chunk_id": f"live_p{i}_c0", "page_number": i, "text": t, "embedding": v}
        for i, (t, v) in enumerate(zip(texts, vectors), start=1)
    ])
    result = Retriever(store, gemini_query_embedder(settings)).retrieve("How does quicksort split the array?")
    print(f"\nlive retrieval: {result.total_ms:.0f} ms (embed {result.embed_ms:.0f} ms)")
    assert result.chunks[0]["page_number"] == 2
    assert result.total_ms < 2000
