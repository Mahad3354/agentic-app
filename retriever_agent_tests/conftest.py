"""Shared fixtures (helpers live in fakes_agent.py). No fixture calls the Gemini API."""

import pytest

from fakes_agent import FakeLibrary, KeywordEmbedder, course_chunks
from retriever_agent import RetrieverAgent

# Mocked keyword vectors have their own score scale: related questions score ~0.3-0.6,
# unrelated ones 0. Real Gemini scores differ: calibrate with `python -m retriever_agent.calibrate`.
MOCK_MIN_SCORE = 0.2


@pytest.fixture
def query_embedder():
    return KeywordEmbedder()


@pytest.fixture
def agent_library():
    return FakeLibrary(course_chunks())


@pytest.fixture
def agent(agent_library, query_embedder):
    return RetrieverAgent(agent_library, query_embedder, min_score=MOCK_MIN_SCORE)
