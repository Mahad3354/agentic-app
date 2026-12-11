"""Shared fixtures (helpers live in fakes_orch.py). No fixture calls the Gemini API."""

from types import SimpleNamespace

import pytest

from fakes_orch import FakeAnswer, FakeChecker, FakeLibrary, FakeQuiz, FakeRetriever, FakeSummarizer, ScriptedClassifier
from orchestrator import Services, orchestrator_from_services


@pytest.fixture
def fakes():
    library = FakeLibrary()
    return SimpleNamespace(library=library, retriever=FakeRetriever(library), answer=FakeAnswer(),
                           summarizer=FakeSummarizer(library), quiz=FakeQuiz(), checker=FakeChecker(),
                           classifier=ScriptedClassifier())


@pytest.fixture
def services(fakes):
    return Services(library=fakes.library, retriever=fakes.retriever, answer_fn=fakes.answer,
                    summarizer=fakes.summarizer, quiz=fakes.quiz, grounding=fakes.checker,
                    classifier=fakes.classifier)


@pytest.fixture
def orch(services):
    return orchestrator_from_services(services)
