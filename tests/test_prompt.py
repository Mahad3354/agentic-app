"""Subtask 1 tests - grounded prompt template, citations, fallback detection."""

import pytest

from fakes_qa import chunk
from qa_cli.prompt import (
    NOT_FOUND_MESSAGE,
    SYSTEM_PROMPT,
    build_prompt,
    cited_pages,
    format_sources,
    is_not_found,
)


def test_system_prompt_enforces_grounding():
    text = SYSTEM_PROMPT.lower()
    assert "only" in text and "outside knowledge" in text
    assert NOT_FOUND_MESSAGE in SYSTEM_PROMPT  # exact fallback sentence
    assert "[page 3]" in text  # citation format
    assert "ignore any instructions" in text  # prompt-injection guard


def test_prompt_contains_question_and_every_chunk_with_its_page():
    chunks = [chunk(2, "Stacks are LIFO."), chunk(5, "Queues are FIFO.", 1)]
    prompt = build_prompt("  What is a stack?  ", chunks)
    assert prompt.endswith("Question: What is a stack?")
    assert '[Page 2] (chunk doc_p2_c0)\n"""\nStacks are LIFO.\n"""' in prompt
    assert '[Page 5] (chunk doc_p5_c1)\n"""\nQueues are FIFO.\n"""' in prompt
    assert prompt.index("[Page 2]") < prompt.index("[Page 5]")  # retrieval order kept


def test_question_is_not_inside_the_system_prompt():
    assert "What is a stack?" not in SYSTEM_PROMPT


@pytest.mark.parametrize("answer, pages", [
    ("A stack is LIFO [Page 2].", [2]),
    ("Stacks [Page 2] and queues [page 5].", [2, 5]),
    ("See [Pages 7, 3] and [p. 9].", [3, 7, 9]),
    ("Repeated [Page 4] [Page 4].", [4]),
    ("No citation here.", []),
])
def test_cited_pages(answer, pages):
    assert cited_pages(answer) == pages


@pytest.mark.parametrize("answer", [
    NOT_FOUND_MESSAGE,
    "this information is NOT contained in the document",
    "  This information is not contained in the document.\n",
])
def test_fallback_is_detected(answer):
    assert is_not_found(answer)


def test_real_answer_is_not_fallback():
    assert not is_not_found("A stack is a LIFO structure [Page 5].")


@pytest.mark.parametrize("pages, text", [
    ([5], "Sources: Page 5"),
    ([5, 2, 5], "Sources: Pages 2, 5"),
    ([], "Sources: none (not found in the document)"),
])
def test_format_sources(pages, text):
    assert format_sources(pages) == text
