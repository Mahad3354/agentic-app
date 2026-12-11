"""SUBTASK 1 - Agent registry: ONE entry per agent.

To add an agent, write its class (see base.Agent) and add one AgentSpec line to
AGENTS below. The router reads intents and keywords from the registry and the
clarifying question lists every agent, so nothing else needs to change.

    AgentSpec("flashcards", lambda s: FlashcardAgent(s.library)),   # <- the whole change
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Iterable, Optional

from .agents import GroundingCheckAgent, QuizAgentAdapter, RetrieverQAAgent, SummarizerAgent
from .base import Agent


@dataclass
class Services:
    """The real objects the agents wrap (built in wiring.py, or fakes in tests)."""

    library: Any = None
    retriever: Any = None
    answer_fn: Optional[Callable] = None
    summarizer: Any = None
    quiz: Any = None
    grounding: Any = None
    classifier: Optional[Callable] = None
    extra: dict = field(default_factory=dict)  # for new agents' own services


@dataclass(frozen=True)
class AgentSpec:
    name: str
    build: Callable[[Services], Agent]


# ---- THE REGISTRATION LIST: one line per agent -------------------------------------------
AGENTS: tuple[AgentSpec, ...] = (
    AgentSpec("retriever", lambda s: RetrieverQAAgent(s.retriever, s.answer_fn)),
    AgentSpec("summarizer", lambda s: SummarizerAgent(s.summarizer)),
    AgentSpec("quiz", lambda s: QuizAgentAdapter(s.quiz)),
    AgentSpec("grounding_check", lambda s: GroundingCheckAgent(s.grounding)),
)


class RegistryError(Exception):
    pass


class AgentRegistry:
    def __init__(self):
        self._agents: dict[str, Agent] = {}

    def register(self, agent: Agent) -> Agent:
        if not agent.name:
            raise RegistryError(f"{type(agent).__name__} has no name")
        if agent.name in self._agents:
            raise RegistryError(f"An agent named '{agent.name}' is already registered")
        for intent in agent.intents:
            other = self.for_intent(intent)
            if other is not None:
                raise RegistryError(f"Intent '{intent}' is already handled by '{other.name}'")
        if agent.is_checker and self.checker is not None:
            raise RegistryError("Only one grounding-check agent can be registered")
        self._agents[agent.name] = agent
        return agent

    @classmethod
    def from_specs(cls, services: Services, specs: Iterable[AgentSpec] = AGENTS) -> "AgentRegistry":
        registry = cls()
        for spec in specs:
            agent = spec.build(services)
            if agent.name != spec.name:
                raise RegistryError(f"Spec '{spec.name}' built an agent named '{agent.name}'")
            registry.register(agent)
        return registry

    # ---- lookups -------------------------------------------------------------------------
    def get(self, name: str) -> Optional[Agent]:
        return self._agents.get(name)

    def for_intent(self, intent: str) -> Optional[Agent]:
        return next((a for a in self._agents.values() if intent in a.intents), None)

    @property
    def checker(self) -> Optional[Agent]:
        return next((a for a in self._agents.values() if a.is_checker), None)

    @property
    def intents(self) -> list[str]:
        return [i for a in self._agents.values() for i in a.intents]

    @property
    def routable(self) -> list[Agent]:
        return [a for a in self._agents.values() if a.intents]

    def names(self) -> list[str]:
        return list(self._agents)

    def __len__(self) -> int:
        return len(self._agents)
