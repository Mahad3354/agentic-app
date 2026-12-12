"""Subtask 1 - one interface, one registration entry per agent."""

import pytest

from fakes_orch import ScriptedClassifier
from orchestrator import (
    AGENTS,
    Agent,
    AgentRegistry,
    AgentRequest,
    AgentResponse,
    AgentSpec,
    RegistryError,
    orchestrator_from_services,
)


def test_all_four_agents_registered_behind_one_interface(services):
    registry = AgentRegistry.from_specs(services)
    assert registry.names() == ["retriever", "summarizer", "quiz", "grounding_check"]
    assert registry.intents == ["question", "summarize", "quiz"]
    assert registry.checker.name == "grounding_check"
    for name in registry.names():
        agent = registry.get(name)
        assert isinstance(agent, Agent) and callable(agent.run) and agent.label


def test_every_agent_returns_an_agent_response(services):
    registry = AgentRegistry.from_specs(services)
    requests = {
        "retriever": AgentRequest("What is the TCP three-way handshake?", "question"),
        "summarizer": AgentRequest("summarize", "summarize", document="Data Structures.pdf"),
        "quiz": AgentRequest("quiz", "quiz", document="Data Structures.pdf"),
        "grounding_check": AgentRequest("x", "grounding_check", options={"answer": "a", "chunks": []}),
    }
    for name, request in requests.items():
        response = registry.get(name).run(request)
        assert isinstance(response, AgentResponse) and response.agent == name


class FlashcardAgent(Agent):
    name, label, intents = "flashcards", "Flashcard agent", ("flashcards",)
    keywords = {"flashcard": 3, "flashcards": 3}
    action, example, description = "make flashcards", "Flashcards for Lecture 1", "the student wants flashcards"

    def run(self, request):
        return AgentResponse(self.name, ok=True, text=f"3 flashcards about {request.topic}")


def test_a_new_agent_needs_only_one_registration_entry(services):
    specs = AGENTS + (AgentSpec("flashcards", lambda s: FlashcardAgent()),)  # <- the only change
    orch = orchestrator_from_services(services, specs=specs)
    turn = orch.handle("Make flashcards on recursion")
    assert (turn.agent, turn.badge, turn.route) == ("flashcards", "Using: Flashcard agent", "keywords")
    assert turn.text == "3 flashcards about recursion"
    assert "make flashcards" in orch.router.clarifying_question()  # the clarifying question knows it too


def test_new_agent_is_offered_to_the_gemini_fallback(services):
    services.classifier = ScriptedClassifier("flashcards")
    orch = orchestrator_from_services(services, specs=AGENTS + (AgentSpec("flashcards", lambda s: FlashcardAgent()),))
    turn = orch.handle("recursion cards")
    assert turn.agent == "flashcards" and "flashcards" in services.classifier.calls[0][1]


def test_duplicate_name_or_intent_is_rejected(services):
    registry = AgentRegistry.from_specs(services)
    with pytest.raises(RegistryError, match="already registered"):
        registry.register(FlashcardAgent()) and registry.register(FlashcardAgent())
    clash = FlashcardAgent()
    clash.name, clash.intents = "quiz2", ("quiz",)
    with pytest.raises(RegistryError, match="already handled by 'quiz'"):
        registry.register(clash)


def test_spec_name_must_match_the_agent(services):
    with pytest.raises(RegistryError, match="built an agent named"):
        AgentRegistry.from_specs(services, (AgentSpec("cards", lambda s: FlashcardAgent()),))
