"""Shared fixtures (helpers live in fakes_quiz.py). No fixture calls the Gemini API."""

import pytest

from fakes_quiz import FakeLibrary, KeywordRetriever, ScriptedGemini, course_chunks
from quiz_agent import QuizAgent


@pytest.fixture
def quiz_library():
    return FakeLibrary(course_chunks())


@pytest.fixture
def quiz_retriever(quiz_library):
    return KeywordRetriever(quiz_library)


@pytest.fixture
def gemini():
    return ScriptedGemini()  # no script: answers every prompt with a valid grounded quiz


@pytest.fixture
def quiz_agent(quiz_library, gemini, quiz_retriever):
    return QuizAgent(quiz_library, gemini, retriever=quiz_retriever)
