"""QuizAgent: 5 multiple-choice questions with citations from the student's documents.

    agent = QuizAgent.from_library()                              # data/library + Gemini from .env
    quiz = agent.generate_quiz(document="Lecture 1.pdf")          # whole document
    quiz = agent.generate_quiz(topic="TCP handshake")             # topic across all documents
    quiz = agent.generate_quiz(document="Lecture 1.pdf", topic="TCP")

How a quiz is made (Gemini calls in brackets):
  1. pick the material
       document only -> up to 8 chunks spread over its pages, read from the library [0 calls]
       topic         -> RetrieverAgent.retrieve(topic, doc_filter=document)        [1 call]
  2. too little text -> fewer questions, or "not enough content" with no Gemini call
  3. ask Gemini for structured JSON (grounded prompt, JSON schema)                  [1 call]
  4. parse + check every question (4 options, letter answer, one-line explanation,
     source label that we gave it); malformed reply -> retry ONCE                  [+1 call]
     -> still malformed: a clear message, no crash
Normal case: 1 call (document) or 2 calls (topic). Every result records its
calls and time; the NFR is <= 20 s and <= 2 calls.
"""

from __future__ import annotations

import logging
import re
import time
from dataclasses import dataclass, field
from typing import Callable, Optional

from .prompt import SYSTEM_PROMPT, build_prompt, build_retry_prompt, source_label
from .schema import QUIZ_JSON_SCHEMA, Question, QuizFormatError, parse_quiz

logger = logging.getLogger("quiz_agent")

DEFAULT_QUESTIONS = 5
MAX_QUESTIONS = 10
MAX_CONTEXT_CHUNKS = 8
CHARS_PER_QUESTION = 300  # roughly one testable fact per 300 characters of text
MIN_TOTAL_CHARS = 150  # below this there is nothing to quiz on
TIME_LIMIT_S, CALL_LIMIT = 20.0, 2

OK, SMALLER, NOT_ENOUGH, ERROR = "ok", "smaller", "not_enough_content", "error"
NOT_ENOUGH_MESSAGE = "Not enough content to make a quiz from this material."
MALFORMED_MESSAGE = "Gemini returned an invalid quiz twice. Please try again in a moment."
RATE_LIMIT_MESSAGE = "Rate limit reached, please wait and try again."

# (system_prompt, user_prompt, json_schema) -> reply text. One Gemini call.
Generate = Callable[[str, str, dict], str]


class QuizError(Exception):
    """Bad request (e.g. unknown document). `str(exc)` is user-readable."""


@dataclass
class QuizResult:
    status: str  # ok | smaller | not_enough_content | error
    questions: list[Question] = field(default_factory=list)
    message: str = ""
    requested: int = DEFAULT_QUESTIONS
    document: Optional[str] = None
    topic: Optional[str] = None
    gemini_calls: int = 0
    attempts: int = 0  # generation attempts (2 = the one retry was used)
    total_ms: float = 0.0

    @property
    def ok(self) -> bool:
        return self.status in (OK, SMALLER)

    def to_dict(self) -> dict:
        return {"status": self.status, "message": self.message, "requested": self.requested,
                "document": self.document, "topic": self.topic, "gemini_calls": self.gemini_calls,
                "attempts": self.attempts, "total_ms": round(self.total_ms, 1),
                "questions": [q.to_dict() for q in self.questions]}


def _normalise(name: str) -> str:
    name = name.strip().lower()
    return name[:-4] if name.endswith(".pdf") else name


def _friendly(exc: Exception) -> str:
    text = re.sub(r"AIza[0-9A-Za-z_\-]{20,}", "****", str(exc) or type(exc).__name__)
    if getattr(exc, "code", None) == 429 or re.search(r"429|rate limit|resource.?exhausted|quota", text, re.I):
        return RATE_LIMIT_MESSAGE
    if re.search(r"timed out|timeout", text, re.I):
        return "The request timed out. Please check your connection and try again."
    return f"Could not generate the quiz: {text}"


class QuizAgent:
    def __init__(self, library, generate: Generate, retriever=None, max_context_chunks: int = MAX_CONTEXT_CHUNKS):
        """library: Sprint 2 multi_ingest.Library (needs .chunks and .documents).
        retriever: RetrieverAgent (only needed for topic quizzes)."""
        self.library, self.generate, self.retriever = library, generate, retriever
        self.max_context_chunks = max_context_chunks

    # ---- choosing the material ------------------------------------------------------
    def _resolve_document(self, document: str) -> set[str]:
        ids = {d for d, info in self.library.documents.items()
               if d == document or _normalise(info["document_name"]) == _normalise(document)}
        if not ids:
            available = ", ".join(sorted(i["document_name"] for i in self.library.documents.values())) or "none"
            raise QuizError(f"Document '{document}' is not in the library. Available: {available}")
        return ids

    def _document_chunks(self, doc_ids: set[str]) -> list[dict]:
        """Up to max_context_chunks chunks spread evenly over the document's pages (no API call)."""
        chunks = sorted((c for c in self.library.chunks if c["doc_id"] in doc_ids),
                        key=lambda c: (c["page_number"], c["chunk_id"]))
        if len(chunks) <= self.max_context_chunks:
            return chunks
        step = len(chunks) / self.max_context_chunks
        return [chunks[int(i * step)] for i in range(self.max_context_chunks)]

    # ---- the agent's entry point -------------------------------------------------------
    def generate_quiz(self, document: Optional[str] = None, topic: Optional[str] = None,
                      num_questions: int = DEFAULT_QUESTIONS) -> QuizResult:
        if not document and not (topic and topic.strip()):
            raise QuizError("Choose a document or type a topic for the quiz")
        if not 1 <= num_questions <= MAX_QUESTIONS:
            raise QuizError(f"Number of questions must be between 1 and {MAX_QUESTIONS}")
        if len(self.library.chunks) == 0:
            raise QuizError("The library is empty. Ingest some PDFs first (python -m multi_ingest ingest ...)")

        start = time.perf_counter()
        result = QuizResult(status=ERROR, requested=num_questions, document=document, topic=topic)
        doc_ids = self._resolve_document(document) if document else None  # before any API call

        # 1. material
        if topic and topic.strip():
            if self.retriever is None:
                raise QuizError("Topic quizzes need the retriever agent")
            try:
                retrieved = self.retriever.retrieve(topic, doc_filter=document)
            except Exception as exc:
                result.gemini_calls += 1
                result.message = _friendly(exc)
                return self._finish(result, start)
            result.gemini_calls += 1  # the query embedding
            chunks = retrieved.chunks
            if not retrieved.found:
                result.status, result.message = NOT_ENOUGH, f"No content about '{topic}' was found in your documents."
                return self._finish(result, start)
        else:
            chunks = self._document_chunks(doc_ids)

        # 2. how many questions can this text support?
        total_chars = sum(len(c["text"].strip()) for c in chunks)
        possible = min(num_questions, total_chars // CHARS_PER_QUESTION)
        if total_chars < MIN_TOTAL_CHARS or possible < 1:
            result.status, result.message = NOT_ENOUGH, NOT_ENOUGH_MESSAGE
            return self._finish(result, start)

        # 3 + 4. generate, parse, retry once
        sources = {source_label(n): {"document_name": c["document_name"], "page_number": c["page_number"],
                                     "chunk_id": c["chunk_id"]} for n, c in enumerate(chunks, start=1)}
        prompt = build_prompt(chunks, possible, topic)
        for attempt in (1, 2):
            result.attempts = attempt
            result.gemini_calls += 1
            try:
                reply = self.generate(SYSTEM_PROMPT, prompt, QUIZ_JSON_SCHEMA)
            except Exception as exc:  # rate limit, network, bad key...
                result.message = _friendly(exc)
                return self._finish(result, start)
            try:
                questions, dropped = parse_quiz(reply, sources, limit=possible)
                break
            except QuizFormatError as exc:
                logger.warning("attempt %d: %s", attempt, exc)
                if attempt == 2:
                    result.message = MALFORMED_MESSAGE
                    return self._finish(result, start)
                prompt = build_retry_prompt(prompt, str(exc))

        result.questions = questions
        if len(questions) == num_questions:
            result.status = OK
        else:
            result.status = SMALLER
            reason = ("there is not enough text in this material for more" if possible < num_questions
                      else "some of Gemini's questions were invalid and were left out")
            result.message = f"Only {len(questions)} of {num_questions} questions: {reason}."
        return self._finish(result, start)

    def _finish(self, result: QuizResult, start: float) -> QuizResult:
        result.total_ms = (time.perf_counter() - start) * 1000
        logger.info("quiz: status=%s questions=%d calls=%d attempts=%d time=%.0fms",
                    result.status, len(result.questions), result.gemini_calls, result.attempts, result.total_ms)
        if result.total_ms > TIME_LIMIT_S * 1000 or result.gemini_calls > CALL_LIMIT:
            logger.warning("quiz took %.1f s and %d Gemini calls (target <= %.0f s, <= %d calls)",
                           result.total_ms / 1000, result.gemini_calls, TIME_LIMIT_S, CALL_LIMIT)
        return result

    # ---- wiring for the real app --------------------------------------------------------
    @classmethod
    def from_library(cls, library_dir=None, settings=None) -> "QuizAgent":
        try:
            from gemini_embeddings import load_settings
            from multi_ingest import DEFAULT_LIBRARY_DIR, Library
            from retriever_agent import RetrieverAgent, gemini_query_embedder
        except ImportError as exc:
            raise QuizError(f"Missing earlier story package ({exc.name}) in this repository") from None
        settings = settings or load_settings()  # ConfigError if GEMINI_API_KEY is missing
        library = Library.open(library_dir or DEFAULT_LIBRARY_DIR)
        retriever = RetrieverAgent(library, gemini_query_embedder(settings), top_k=MAX_CONTEXT_CHUNKS)
        return cls(library, gemini_quiz_generator(settings), retriever=retriever)


def gemini_quiz_generator(settings, sdk_client=None, temperature: float = 0.4, max_tokens: int = 4096) -> Generate:
    """One Gemini call per quiz attempt, asking for JSON that matches the quiz schema."""
    from google import genai
    from google.genai import types

    try:
        from gemini_embeddings.config import install_log_redaction

        install_log_redaction(settings.api_key)
    except ImportError:
        pass
    client = sdk_client or genai.Client(
        api_key=settings.api_key, http_options=types.HttpOptions(timeout=int(settings.timeout_seconds * 1000)))
    fields = types.GenerateContentConfig.model_fields
    schema_field = "response_json_schema" if "response_json_schema" in fields else "response_schema"

    def generate(system_prompt: str, user_prompt: str, json_schema: dict) -> str:
        config = types.GenerateContentConfig(
            system_instruction=system_prompt,
            temperature=temperature,
            max_output_tokens=max_tokens,
            response_mime_type="application/json",
            automatic_function_calling=types.AutomaticFunctionCallingConfig(disable=True),
            **{schema_field: json_schema},
        )
        response = client.models.generate_content(model=settings.generation_model, contents=user_prompt, config=config)
        try:
            return response.text or ""
        except Exception:  # blocked / no candidates -> treated as malformed
            return ""

    return generate
