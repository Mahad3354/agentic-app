"""SUBTASK 1 - Adapters: the existing agents behind the one Agent interface.

    RetrieverQAAgent    question   Retriever agent (Story 2.2) + grounded answer (Story 5)
    SummarizerAgent     summarize  the summarizer agent: anything with summarize(document=None, topic=None)
    QuizAgentAdapter    quiz       Quiz agent (Story 3.1): generate_quiz(document, topic, num_questions)
    GroundingCheckAgent (chained)  grounding check: anything with check(answer, chunks)

The adapters only translate: the agents themselves are not changed.
"""

from __future__ import annotations

import textwrap
from typing import Callable

from .base import Agent, AgentRequest, AgentResponse

NO_RELEVANT = "I couldn't find anything about that in your documents."


def _sources(chunks, pages=None) -> list[dict]:
    """Unique (document, page) pairs in ranking order. With `pages` (page numbers the answer cited),
    each cited page is taken from the best-ranked chunk with that page only, so a "[Page 1]" citation
    does not also list page 1 of every other document."""
    seen, used_pages, out = set(), set(), []
    for c in chunks:
        key = (c.get("document_name", ""), c.get("page_number"))
        if key in seen:
            continue
        if pages:
            if key[1] not in pages or key[1] in used_pages:
                continue
            used_pages.add(key[1])
        seen.add(key)
        out.append({"document_name": key[0], "page_number": key[1]})
    return out


def _which_document(request: AgentRequest, what: str) -> str:
    docs = request.options.get("available_documents") or []
    listed = f" You have: {', '.join(docs)}." if docs else ""
    return f"Which document or topic should I {what}?{listed}"


# --- question -> Retriever agent + grounded answer ------------------------------------------
class RetrieverQAAgent(Agent):
    name, label = "retriever", "Retriever agent"
    intents = ("question",)
    keywords = {"?": 1, "what": 1, "why": 1, "how": 1, "when": 1, "where": 1, "who": 1, "which": 1,
                "explain": 2, "define": 2, "definition": 2, "meaning of": 2, "difference between": 2,
                "tell me about": 2, "describe": 2}
    action, example = "answer a question", "What is a TCP handshake?"
    description = "the student asks a question and wants an answer from their documents"
    grounding_checked = True

    def __init__(self, retriever, answer_fn: Callable[[str, list], dict]):
        """retriever: RetrieverAgent (.retrieve(query, doc_filter)).
        answer_fn: qa_cli.generate_grounded_answer-style (question, chunks) -> {"answer", "found", "pages"}."""
        self.retriever, self.answer_fn = retriever, answer_fn

    def run(self, request: AgentRequest) -> AgentResponse:
        retrieval = self.retriever.retrieve(request.message, doc_filter=request.document)
        if not retrieval.found:
            return AgentResponse(self.name, ok=True, text=NO_RELEVANT, data={"found": False, "chunks": []},
                                 gemini_calls=1)
        answer = self.answer_fn(request.message, retrieval.chunks)
        pages = answer.get("pages") or None
        return AgentResponse(
            self.name, ok=True, text=answer["answer"],
            data={"found": answer.get("found", True), "chunks": retrieval.chunks},
            sources=_sources(retrieval.chunks, pages) if answer.get("found", True) else [],
            gemini_calls=2,  # query embedding + answer
        )


# --- summarize -> summarizer agent ------------------------------------------------------------
class SummarizerAgent(Agent):
    name, label = "summarizer", "Summarizer agent"
    intents = ("summarize",)
    keywords = {"summarize": 3, "summarise": 3, "summary": 3, "summarization": 3, "tl;dr": 3, "tldr": 3,
                "overview": 2, "key points": 2, "main points": 2, "recap": 2, "outline": 1, "in short": 1}
    action, example = "summarize a document", "Summarize Lecture 1.pdf"
    description = "the student wants a summary, overview or key points of a document or topic"
    grounding_checked = True

    def __init__(self, summarizer):
        """summarizer: anything with summarize(document=None, topic=None) returning a str, or a dict with
        "summary" (or "text"), optional "sources" [{"document_name","page_number"}], optional "chunks"
        and optional "gemini_calls"."""
        self.summarizer = summarizer

    def run(self, request: AgentRequest) -> AgentResponse:
        if not request.document and not request.topic:
            return AgentResponse(self.name, ok=False, needs_input=_which_document(request, "summarize"))
        out = self.summarizer.summarize(document=request.document, topic=request.topic)
        if isinstance(out, str):
            out = {"summary": out}
        text = out.get("summary") or out.get("text") or ""
        return AgentResponse(self.name, ok=bool(text) and out.get("ok", True), text=text or "No summary was produced.",
                             data={"chunks": out.get("chunks", [])}, sources=list(out.get("sources", [])),
                             gemini_calls=int(out.get("gemini_calls", 1)))


# --- quiz -> Quiz agent -----------------------------------------------------------------------
def format_quiz_text(quiz) -> str:
    """Questions first, answers (with explanation and source) after."""
    lines = [f"Note: {quiz.message}", ""] if quiz.message else []
    for q in quiz.questions:
        lines += textwrap.wrap(f"{q.number}. {q.question}", width=88, subsequent_indent="   ")
        lines += [f"   {letter}) {text}" for letter, text in q.options.items()] + [""]
    lines += ["Answers:"]
    for q in quiz.questions:
        lines.append(f"{q.number}. {q.answer}) {q.answer_text} - {q.explanation} "
                     f"[{q.source['document_name']}, page {q.source['page_number']}]")
    return "\n".join(lines)


class QuizAgentAdapter(Agent):
    name, label = "quiz", "Quiz agent"
    intents = ("quiz",)
    keywords = {"quiz": 3, "mcq": 3, "mcqs": 3, "multiple choice": 3, "test me": 3, "self-test": 3,
                "practice questions": 3, "exam questions": 2, "questions on": 2, "questions about": 2}
    action, example = "make a quiz", "Quiz me on Lecture 2.pdf"
    description = "the student wants multiple-choice questions to test themselves"
    grounding_checked = False  # the quiz agent already checks that every question cites a sent chunk

    def __init__(self, quiz_agent):
        """quiz_agent: QuizAgent (.generate_quiz(document=None, topic=None, num_questions=5))."""
        self.quiz_agent = quiz_agent

    def run(self, request: AgentRequest) -> AgentResponse:
        if not request.document and not request.topic:
            return AgentResponse(self.name, ok=False, needs_input=_which_document(request, "make the quiz about"))
        quiz = self.quiz_agent.generate_quiz(document=request.document, topic=request.topic,
                                             num_questions=int(request.options.get("num_questions", 5)))
        sources = []
        for q in quiz.questions:
            src = {"document_name": q.source["document_name"], "page_number": q.source["page_number"]}
            if src not in sources:
                sources.append(src)
        return AgentResponse(self.name, ok=quiz.ok, text=format_quiz_text(quiz) if quiz.ok else quiz.message,
                             data={"quiz": quiz.to_dict()}, sources=sources, gemini_calls=quiz.gemini_calls)


# --- grounding check (chained after question / summarize) ---------------------------------
class GroundingCheckAgent(Agent):
    name, label = "grounding_check", "Grounding check"
    is_checker = True

    def __init__(self, checker):
        """checker: anything with check(answer, chunks) -> {"grounded": bool, "score": float,
        "unsupported": [sentences], optional "gemini_calls"}; a plain function works too."""
        self.checker = checker

    def run(self, request: AgentRequest) -> AgentResponse:
        answer, chunks = request.options.get("answer", ""), request.options.get("chunks", [])
        check = self.checker.check if hasattr(self.checker, "check") else self.checker
        result: dict = dict(check(answer, chunks))
        result.setdefault("unsupported", [])
        grounded = bool(result.get("grounded"))
        text = "Grounded in your documents." if grounded else "Parts of this answer may not be supported by your documents."
        return AgentResponse(self.name, ok=True, text=text, data=result, gemini_calls=int(result.get("gemini_calls", 0)))

