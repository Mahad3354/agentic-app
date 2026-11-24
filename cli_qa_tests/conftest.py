"""Shared fixtures (helpers live in fakes_qa.py). No fixture calls the Gemini API."""

import pytest

from fakes_qa import KeywordRetriever, RuleBasedGemini
from qa_cli.session import QASession


@pytest.fixture
def gemini():
    return RuleBasedGemini()


@pytest.fixture
def retriever():
    return KeywordRetriever()


@pytest.fixture
def session(retriever, gemini):
    return QASession(retriever, gemini, doc_id="course", pages=list(range(1, 21)))
