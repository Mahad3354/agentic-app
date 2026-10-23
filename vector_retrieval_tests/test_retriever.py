"""Subtask 2 tests - query embedding + top-3 retrieval, result format, edge cases."""

import pytest

from vector_retrieval.retriever import RetrievalError, Retriever, gemini_query_embedder
from vector_retrieval.store import VectorStore


def test_returns_exactly_top_3_with_required_fields(store, embedder):
    result = Retriever(store, embedder).retrieve("What does a stack push and pop?")
    assert len(result.chunks) == 3
    for rank, c in enumerate(result.chunks, start=1):
        assert set(c) == {"rank", "chunk_id", "page_number", "text", "similarity_score"}
        assert c["rank"] == rank and isinstance(c["page_number"], int)
        assert 0.0 <= c["similarity_score"] <= 1.0
    scores = [c["similarity_score"] for c in result.chunks]
    assert scores == sorted(scores, reverse=True)


def test_exactly_one_embedding_call_per_question(store, embedder):
    Retriever(store, embedder).retrieve("What is dynamic programming?")
    assert embedder.calls == ["What is dynamic programming?"]


def test_scores_are_rounded_to_4_decimals(store, embedder):
    for c in Retriever(store, embedder).retrieve("graph edges").chunks:
        assert c["similarity_score"] == round(c["similarity_score"], 4)


def test_timings_are_measured(store, embedder):
    r = Retriever(store, embedder).retrieve("merge sort")
    assert r.total_ms >= r.embed_ms >= 0 and r.search_ms >= 0
    assert r.total_ms == pytest.approx(r.embed_ms + r.search_ms, abs=1.0)


def test_timings_are_logged(store, embedder, caplog):
    with caplog.at_level("INFO", logger="vector_retrieval"):
        Retriever(store, embedder).retrieve("merge sort")
    assert "search=" in caplog.text and "total=" in caplog.text


def test_custom_k(store, embedder):
    assert len(Retriever(store, embedder).retrieve("queue", k=5).chunks) == 5


def test_index_smaller_than_k_does_not_crash(embedder):
    tiny = VectorStore.build([{"chunk_id": "a", "page_number": 1, "text": "t", "embedding": embedder.vector("stack push")}])
    assert [c["chunk_id"] for c in Retriever(tiny, embedder).retrieve("stack").chunks] == ["a"]


@pytest.mark.parametrize("question", ["", "   ", None])
def test_empty_question(store, embedder, question):
    with pytest.raises(RetrievalError, match="type a question"):
        Retriever(store, embedder).retrieve(question)
    assert embedder.calls == []  # no wasted API call


def test_embedding_size_mismatch_is_readable(store):
    with pytest.raises(RetrievalError, match="dimensions"):
        Retriever(store, lambda q: [1.0, 0.0]).retrieve("anything")


def test_invalid_k():
    with pytest.raises(ValueError):
        Retriever(None, None, k=0)


def test_gemini_query_embedder_uses_story3_with_query_task(monkeypatch):
    """Runs once Story 3 is combined; uses Story 3's client with a fake SDK."""
    pytest.importorskip("gemini_embeddings")
    import gemini_embeddings
    from gemini_embeddings.config import Settings

    calls = []

    class FakeClient:
        def __init__(self, settings):
            pass

        def embed(self, texts, task_type="RETRIEVAL_DOCUMENT"):
            calls.append((list(texts), task_type))
            return [[1.0, 0.0]]

    monkeypatch.setattr(gemini_embeddings, "GeminiClient", FakeClient)
    embed = gemini_query_embedder(Settings(api_key="AIzaSyTESTONLY0000000000000000000abcd"))
    assert embed("What is a heap?") == [1.0, 0.0]
    assert calls == [(["What is a heap?"], "RETRIEVAL_QUERY")]
