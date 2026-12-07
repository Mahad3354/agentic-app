"""SUBTASK 3 - The orchestration pipeline.

handle(message, document=None, intent=None):
  1. route the message (keywords, Gemini fallback, or a clarifying question)
  2. find the document it mentions (or use the one selected in the UI); keep the
     remaining words as the topic; with a single document in the library, use it
  3. call the chosen agent through the one interface: agent.run(AgentRequest)
  4. chain the grounding-check agent after agents whose answer is free text
  5. log the chosen agent and return a TurnResult with a UI badge ("Using: Quiz agent")
Nothing raises for a normal problem: the student always gets one readable reply.
"""

from __future__ import annotations

import logging
import re
import time
from dataclasses import dataclass, field
from typing import Callable, Optional

from .base import AgentRequest, AgentResponse
from .registry import AgentRegistry
from .router import IntentRouter

logger = logging.getLogger("orchestrator")

UNGROUNDED_NOTE = "Note: parts of this answer may not be supported by your documents. Check the cited pages."
FILLER = set("""a an the me my please can could would you i want to for on about of from in and or with
make create give generate do some this that it document pdf file lecture notes chapter""".split())


@dataclass
class TurnResult:
    message: str
    intent: Optional[str]
    route: str  # keywords | gemini | explicit | clarify
    agent: Optional[str] = None
    agent_label: Optional[str] = None
    ok: bool = True
    text: str = ""
    sources: list = field(default_factory=list)
    grounding: Optional[dict] = None
    needs_input: bool = False  # True: text is a clarifying question
    document: Optional[str] = None
    topic: Optional[str] = None
    data: dict = field(default_factory=dict)
    gemini_calls: int = 0
    total_ms: float = 0.0

    @property
    def badge(self) -> Optional[str]:
        return f"Using: {self.agent_label}" if self.agent_label else None

    def to_dict(self) -> dict:
        d = {k: v for k, v in self.__dict__.items()}
        d["badge"] = self.badge
        return d


def _norm(name: str) -> str:
    name = name.strip().lower()
    return name[:-4] if name.endswith(".pdf") else name


def _friendly(exc: Exception) -> str:
    text = re.sub(r"AIza[0-9A-Za-z_\-]{20,}", "****", str(exc) or type(exc).__name__)
    if getattr(exc, "code", None) == 429 or re.search(r"429|rate limit|resource.?exhausted|quota", text, re.I):
        return "Rate limit reached, please wait and try again."
    if re.search(r"timed out|timeout", text, re.I):
        return "The request timed out. Please check your connection and try again."
    return f"Sorry, something went wrong: {text}"


class Orchestrator:
    def __init__(self, registry: AgentRegistry, router: IntentRouter,
                 documents: Callable[[], list[str]] = lambda: []):
        """documents: returns the document names in the library (for mentions and defaults)."""
        self.registry, self.router, self.documents = registry, router, documents

    # ---- 2. document and topic -----------------------------------------------------------------
    def find_document(self, message: str) -> Optional[str]:
        text = message.lower()
        for name in sorted(self.documents(), key=len, reverse=True):  # longest name first
            if re.search(r"(?<!\w)" + re.escape(_norm(name)) + r"(?:\.pdf)?(?!\w)", text):
                return name
        return None

    @staticmethod
    def extract_topic(message: str, keywords: dict, document: Optional[str]) -> Optional[str]:
        text = message.lower()
        if document:
            text = re.sub(re.escape(_norm(document)) + r"(\.pdf)?", " ", text)
        for kw in sorted(keywords, key=len, reverse=True):
            if re.search(r"\w", kw):
                text = re.sub(r"(?<!\w)" + re.escape(kw) + r"(?!\w)", " ", text)
        words = [w for w in re.findall(r"[a-z0-9][a-z0-9\-']*", text) if w not in FILLER]
        return " ".join(words) if words else None

    # ---- the entry point ------------------------------------------------------------------------
    def handle(self, message: str, document: Optional[str] = None, intent: Optional[str] = None,
               options: Optional[dict] = None) -> TurnResult:
        start = time.perf_counter()
        decision = self.router.route(message, intent)
        result = TurnResult(message=message, intent=decision.intent, route=decision.method,
                            gemini_calls=decision.gemini_calls)

        if decision.intent is None:  # unclear: ask, don't guess
            result.needs_input, result.text = True, decision.clarifying_question
            return self._finish(result, start)

        agent = self.registry.for_intent(decision.intent)
        docs = list(self.documents())
        result.agent, result.agent_label = agent.name, agent.label
        result.document = document or self.find_document(message)
        result.topic = self.extract_topic(message, agent.keywords, result.document)
        if not result.document and not result.topic and len(docs) == 1:
            result.document = docs[0]

        request = AgentRequest(message=message, intent=decision.intent, document=result.document,
                               topic=result.topic, options={**(options or {}), "available_documents": docs})
        try:
            response = agent.run(request)
        except Exception as exc:  # one agent failing must never crash the app
            logger.warning("%s failed: %s", agent.name, type(exc).__name__)
            response = AgentResponse(agent.name, ok=False, text=_friendly(exc))
        result.gemini_calls += response.gemini_calls

        if response.needs_input:
            result.needs_input, result.text = True, response.needs_input
            return self._finish(result, start)

        result.ok, result.text, result.sources, result.data = response.ok, response.text, response.sources, response.data
        checker = self.registry.checker
        chunks = response.data.get("chunks") or []
        if response.ok and agent.grounding_checked and checker is not None and chunks:
            try:
                check = checker.run(AgentRequest(message, checker.name, options={"answer": response.text, "chunks": chunks}))
                result.grounding = check.data
                result.gemini_calls += check.gemini_calls
                if "status" in check.data:  # hallucination check: Grounded / Partially / Not grounded / Not checked
                    from grounding_check.display import present_answer

                    result.text = present_answer(response.text, check.data)
                elif check.data.get("grounded") is False:  # simple checkers that only say True / False
                    result.text = f"{result.text}\n\n{UNGROUNDED_NOTE}"
            except Exception as exc:
                logger.warning("grounding check failed: %s", type(exc).__name__)
                result.grounding = {"grounded": None, "error": _friendly(exc)}
        return self._finish(result, start)

    def _finish(self, result: TurnResult, start: float) -> TurnResult:
        result.total_ms = (time.perf_counter() - start) * 1000
        g = result.grounding or {}
        grounded = g.get("status", g.get("grounded")) if result.grounding is not None else None
        logger.info("turn: intent=%s agent=%s route=%s ok=%s grounded=%s calls=%d time=%.0fms",
                    result.intent, result.agent or "-", result.route, result.ok, grounded,
                    result.gemini_calls, result.total_ms)
        return result
