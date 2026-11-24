"""Subtask 1 tests - RetrieverAgent: top-3 across all documents, result format, one API call.updated"""

import inspect

import pytest

from fakes_agent import FakeLibrary, KeywordEmbedder, course_chunks
from retriever_agent import RetrievalResult, RetrieverAgent, RetrieverError

FIELDS = {"rank", "chunk_id", "document_name", "doc_id", "page_number", "text", "similarity_score"}


def test_single_retrieve_entry_point_for_the_orchestrator():
    params = list(inspect.signature(RetrieverAgent.retrieve).parameters)
    assert params == ["self", "query", "doc_filter"]
    assert inspect.signature(RetrieverAgent.retrieve).parameters["doc_filter"].default is None


def test_returns_top_3_with_document_page_and_score(agent_library, query_embedder):
    agent = RetrieverAgent(agent_library, query_embedder, min_score=0.0)  # threshold tested separately
    result = agent.retrieve("How does the TCP three-way handshake work?")
    assert isinstance(result, RetrievalResult) and result.found and result.message == ""
    assert len(result.chunks) == 3
    for rank, c in enumerate(result.chunks, start=1):
        assert set(c) == FIELDS and c["rank"] == rank
        assert isinstance(c["page_number"], int) and c["document_name"].endswith(".pdf")
        assert c["similarity_score"] == round(c["similarity_score"], 4)
    scores = [c["similarity_score"] for c in result.chunks]
    assert scores == sorted(scores, reverse=True)


def test_searches_across_all_documents(agent):
    result = agent.retrieve("sliding window")
    assert set(result.documents) == {"Data Structures.pdf", "Computer Networks.pdf"}


def test_exactly_one_embedding_call_per_query(agent, query_embedder):
    agent.retrieve("What is a hash table?")
    agent.retrieve("What is aliasing?")
    assert query_embedder.calls == ["What is a hash table?", "What is aliasing?"]


def test_fewer_than_3_when_only_some_pass_the_threshold(agent):
    result = agent.retrieve("nyquist sampling aliasing")
    assert result.found and 1 <= len(result.chunks) < 3  # only the strong match survives


def test_top_k_setting(agent_library, query_embedder):
    agent = RetrieverAgent(agent_library, query_embedder, top_k=5, min_score=-1.0)
    assert len(agent.retrieve("tcp").chunks) == 5


def test_result_to_dict_for_the_orchestrator(agent):
    d = agent.retrieve("binary search tree keys").to_dict()
    assert d["found"] and d["chunks"][0]["page_number"] == 3
    assert {"query", "found", "chunks", "message", "doc_filter", "min_score", "best_score", "total_ms"} <= set(d)


def test_timings_recorded_and_logged(agent, caplog):
    with caplog.at_level("INFO", logger="retriever_agent"):
        r = agent.retrieve("dns resolution")
    assert r.total_ms >= r.embed_ms >= 0 and r.search_ms >= 0
    assert "retrieve: found=True" in caplog.text


@pytest.mark.parametrize("query", ["", "   ", None])
def test_empty_question_spends_no_api_call(agent, query_embedder, query):
    with pytest.raises(RetrieverError, match="type a question"):
        agent.retrieve(query)
    assert query_embedder.calls == []


def test_empty_library_spends_no_api_call():
    embedder = KeywordEmbedder()
    with pytest.raises(RetrieverError, match="library is empty"):
        RetrieverAgent(FakeLibrary([]), embedder, min_score=0.2).retrieve("anything")
    assert embedder.calls == []


def test_vector_size_mismatch_is_readable(agent_library):
    agent = RetrieverAgent(agent_library, lambda q: [1.0, 0.0], min_score=0.2)
    with pytest.raises(RetrieverError, match="Search failed: Query has 2 dimensions"):
        agent.retrieve("tcp")


def test_invalid_top_k():
    with pytest.raises(ValueError):
        RetrieverAgent(FakeLibrary(course_chunks()), KeywordEmbedder(), top_k=0, min_score=0.2)
