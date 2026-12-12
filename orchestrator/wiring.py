"""Builds the real orchestrator from .env and the saved library.

    orch = build_orchestrator()                        # built-in summarizer + grounding check
    orch = build_orchestrator(summarizer=team_summarizer, grounding=team_checker)

CONNECT YOUR TEAM'S AGENTS by passing them here (no other change needed):
  summarizer: an object with summarize(document=None, topic=None) -> str or
              {"summary", "sources", "chunks", "gemini_calls"}
  grounding:  an object with check(answer, chunks) -> {"grounded", "score", "unsupported"}
If their method names differ, change only the matching adapter in agents.py.
"""

from __future__ import annotations

from typing import Any, Optional

from .builtin import GeminiSummarizer, LexicalGroundingChecker
from .orchestrator import Orchestrator
from .registry import AGENTS, AgentRegistry, Services
from .router import IntentRouter, gemini_intent_classifier


class WiringError(Exception):
    pass


def build_orchestrator(library_dir=None, settings=None, summarizer: Any = None, grounding: Any = None,
                       use_gemini_router: bool = True) -> Orchestrator:
    try:
        from gemini_embeddings import load_settings
        from multi_ingest import DEFAULT_LIBRARY_DIR, Library
        from qa_cli.answer import gemini_generator, generate_grounded_answer
        from quiz_agent import QuizAgent, gemini_quiz_generator
        from retriever_agent import RetrieverAgent, gemini_query_embedder
    except ImportError as exc:
        raise WiringError(f"Missing earlier story package ({exc.name}) in this repository") from None

    settings = settings or load_settings()  # ConfigError if GEMINI_API_KEY is missing
    library = Library.open(library_dir or DEFAULT_LIBRARY_DIR)
    embed = gemini_query_embedder(settings)
    retriever = RetrieverAgent(library, embed)
    generate = gemini_generator(settings)  # (system, prompt) -> text: answers, summaries, intent fallback

    services = Services(
        library=library,
        retriever=retriever,
        answer_fn=lambda question, chunks: generate_grounded_answer(question, chunks, generate=generate),
        summarizer=summarizer or GeminiSummarizer(library, retriever, generate),
        quiz=QuizAgent(library, gemini_quiz_generator(settings), retriever=RetrieverAgent(library, embed, top_k=8)),
        grounding=grounding or LexicalGroundingChecker(),
        classifier=gemini_intent_classifier(generate) if use_gemini_router else None,
    )
    return orchestrator_from_services(services, library)


def orchestrator_from_services(services: Services, library: Optional[Any] = None, specs=AGENTS) -> Orchestrator:
    registry = AgentRegistry.from_specs(services, specs)
    router = IntentRouter(registry, classifier=services.classifier)
    library = library or services.library

    def documents() -> list[str]:
        if library is None:
            return []
        return sorted({info["document_name"] for info in library.documents.values()})

    return Orchestrator(registry, router, documents=documents)
