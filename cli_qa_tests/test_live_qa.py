"""Optional live test: real Gemini answers, grounded, within 15 seconds.

Needs Stories 3-4 combined, a key in .env, and an opt-in:
    RUN_LIVE_TESTS=1 python -m pytest -m live -v
"""

import os

import pytest

pytestmark = [
    pytest.mark.live,
    pytest.mark.skipif(os.getenv("RUN_LIVE_TESTS") != "1", reason="set RUN_LIVE_TESTS=1 to call the real API"),
]


def test_real_grounded_answers():
    gemini = pytest.importorskip("gemini_embeddings")
    vr = pytest.importorskip("vector_retrieval")
    from qa_cli import QASession, gemini_generator

    settings = gemini.load_settings()
    texts = ["A binary search tree keeps smaller keys in the left subtree and larger keys in the right subtree.",
             "Quicksort partitions the array around a pivot element.",
             "A hash table resolves collisions with chaining or open addressing."]
    vectors = gemini.GeminiClient(settings).embed(texts)
    store = vr.VectorStore.build([{"chunk_id": f"live_p{i}_c0", "page_number": i, "text": t, "embedding": v}
                                  for i, (t, v) in enumerate(zip(texts, vectors), start=1)])
    session = QASession(vr.Retriever(store, vr.gemini_query_embedder(settings)), gemini_generator(settings))

    answer = session.ask("Where does a binary search tree put smaller keys?")
    print(f"\n{answer['answer']}\n{answer['sources']} ({answer['total_ms'] / 1000:.1f} s)")
    assert answer["found"] and 1 in answer["pages"] and answer["total_ms"] < 15000

    off_topic = session.ask("Who won the 2018 football World Cup?")
    print(f"{off_topic['answer']} ({off_topic['total_ms'] / 1000:.1f} s)")
    assert not off_topic["found"]
