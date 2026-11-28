"""Subtask 3 - the acceptance-criteria scenarios, with mocked Gemini embeddings.

1. correct document (and page) returned for a valid question
2. doc_filter returns results only from the selected document
3. unrelated question below the threshold -> "no relevant content found"
"""

import pytest

from retriever_agent import NO_RELEVANT_CONTENT, RetrieverAgent, UnknownDocumentError

KNOWN = [
    ("How does the TCP three-way handshake work?", "Computer Networks.pdf", 1),
    ("What happens with hash table collisions?", "Data Structures.pdf", 4),
    ("What is the Nyquist sampling rate and aliasing?", "Signals and Systems.pdf", 4),
    ("How are keys ordered in a binary search tree?", "Data Structures.pdf", 3),
]


# --- 1. correct document returned -----------------------------------------------------
@pytest.mark.parametrize("question, document, page", KNOWN)
def test_1_correct_document_and_page_returned(agent, question, document, page):
    result = agent.retrieve(question)
    top = result.chunks[0]
    assert result.found
    assert (top["document_name"], top["page_number"]) == (document, page)
    assert top["similarity_score"] >= agent.min_score


# --- 2. document filter ----------------------------------------------------------------
def test_2_filter_returns_only_the_selected_document(agent):
    unfiltered = agent.retrieve("Explain the sliding window")
    assert set(unfiltered.documents) == {"Data Structures.pdf", "Computer Networks.pdf"}

    filtered = agent.retrieve("Explain the sliding window", doc_filter="Computer Networks.pdf")
    assert filtered.found and filtered.documents == ["Computer Networks.pdf"]
    assert all(c["document_name"] == "Computer Networks.pdf" for c in filtered.chunks)
    assert filtered.chunks[0]["page_number"] == 5
    assert filtered.doc_filter == ["Computer Networks.pdf"]


def test_2b_filter_can_turn_a_match_into_no_relevant_content(agent):
    """The best match is in Networks; restricted to Signals there is nothing relevant."""
    result = agent.retrieve("TCP three-way handshake", doc_filter="Signals and Systems.pdf")
    assert not result.found and result.message == NO_RELEVANT_CONTENT and result.chunks == []


def test_2c_unknown_document_is_a_clear_error_and_spends_no_api_call(agent, query_embedder):
    with pytest.raises(UnknownDocumentError, match="not in the library"):
        agent.retrieve("tcp", doc_filter="Thermodynamics.pdf")
    assert query_embedder.calls == []


# --- 3. threshold -----------------------------------------------------------------------
@pytest.mark.parametrize("question", [
    "What is a good biryani recipe?",
    "Who won the cricket world cup?",
])
def test_3_unrelated_question_returns_no_relevant_content(agent, question):
    result = agent.retrieve(question)
    assert not result.found
    assert result.message == "no relevant content found"
    assert result.chunks == []  # no weak matches
    assert result.best_score < agent.min_score


def test_3b_threshold_value_decides(agent_library, query_embedder):
    question = "How does the TCP three-way handshake work?"
    best = RetrieverAgent(agent_library, query_embedder, min_score=-1.0).retrieve(question).chunks[0]["similarity_score"]

    just_below = RetrieverAgent(agent_library, query_embedder, min_score=best - 0.001).retrieve(question)
    just_above = RetrieverAgent(agent_library, query_embedder, min_score=best + 0.001).retrieve(question)
    assert just_below.found and not just_above.found
