"""SUBTASK 1 - The one interface every agent is called through.

    request  = AgentRequest(message, intent, document=None, topic=None, options={})
    response = agent.run(request)          # always an AgentResponse, whatever the agent

An agent class also describes how the router finds it (intents, keywords, an
example and an action phrase for the clarifying question), so a new agent brings
its own routing rules with it.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import asdict, dataclass, field
from typing import Optional


@dataclass
class AgentRequest:
    message: str  # what the student typed
    intent: str  # question | summarize | quiz | ... (or the checker's own name)
    document: Optional[str] = None  # selected / mentioned document name
    topic: Optional[str] = None  # topic words left after removing the command words
    options: dict = field(default_factory=dict)  # e.g. num_questions, available_documents, answer + chunks


@dataclass
class AgentResponse:
    agent: str  # registry name of the agent that answered
    ok: bool
    text: str = ""  # what the UI shows
    data: dict = field(default_factory=dict)  # agent-specific payload (quiz JSON, retrieved chunks, ...)
    sources: list[dict] = field(default_factory=list)  # [{"document_name": ..., "page_number": ...}]
    needs_input: Optional[str] = None  # the agent needs more information: a short question for the student
    gemini_calls: int = 0

    def to_dict(self) -> dict:
        return asdict(self)


class Agent(ABC):
    name: str = ""  # unique registry name, e.g. "quiz"
    label: str = ""  # shown in the UI: "Using: Quiz agent"
    intents: tuple[str, ...] = ()  # user intents this agent serves; () = not chosen by the router
    keywords: dict[str, int] = {}  # keyword or phrase -> weight, used by the keyword router
    action: str = ""  # for the clarifying question, e.g. "make a quiz"
    example: str = ""  # e.g. "Quiz me on Lecture 2.pdf"
    description: str = ""  # one line, given to Gemini when the keywords are not enough
    grounding_checked: bool = False  # run the grounding-check agent on this agent's answer
    is_checker: bool = False  # True for the grounding-check agent (chained, never routed to)

    @abstractmethod
    def run(self, request: AgentRequest) -> AgentResponse:
        """Do the work. Should not raise for expected problems: return ok=False with a message."""
