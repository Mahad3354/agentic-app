"""SUBTASK 1b - Grounded answer generation with Gemini.

generate_grounded_answer(query, retrieved_chunks) -> dict
  1. put the top-3 chunks (Story 4) and the question into the grounded prompt
  2. one Gemini generation call (system prompt = the rules in prompt.py)
  3. sources = pages the model cited that were really retrieved
     (if it cited none, all retrieved pages); none when the answer is "not found"

Returned dict:
  {"question", "answer", "found": bool, "pages": [int], "sources": "Sources: Pages 2, 5",
   "chunks": [the retrieved chunks]}
"""

from __future__ import annotations

import logging
from typing import Callable, Optional, Sequence

from .prompt import (
    NOT_FOUND_MESSAGE,
    SYSTEM_PROMPT,
    build_prompt,
    cited_pages,
    format_sources,
    is_not_found,
)

logger = logging.getLogger("qa_cli")

# (system_prompt, user_prompt) -> answer text. One Gemini call.
Generate = Callable[[str, str], str]

TEMPERATURE = 0.2  # low: stick to the context, little creativity
MAX_OUTPUT_TOKENS = 1024


class GenerationError(Exception):
    """Answer could not be produced. `str(exc)` is user-readable."""


def _result(question: str, answer: str, found: bool, pages: list[int], chunks: list[dict]) -> dict:
    return {
        "question": question,
        "answer": answer,
        "found": found,
        "pages": pages,
        "sources": format_sources(pages),
        "chunks": chunks,
    }


def generate_grounded_answer(
    query: str, retrieved_chunks: Sequence[dict], generate: Optional[Generate] = None
) -> dict:
    question = (query or "").strip()
    if not question:
        raise GenerationError("Please type a question")

    chunks = [c for c in retrieved_chunks if str(c.get("text") or "").strip()]
    if not chunks:  # nothing retrieved: nothing to ground on, so don't ask Gemini at all
        return _result(question, NOT_FOUND_MESSAGE, False, [], [])

    generate = generate or gemini_generator()
    text = (generate(SYSTEM_PROMPT, build_prompt(question, chunks)) or "").strip()
    if not text:
        raise GenerationError(
            "Gemini returned an empty answer (it may have been blocked). Try rephrasing the question."
        )

    retrieved_pages = sorted({int(c["page_number"]) for c in chunks})
    cited = [p for p in cited_pages(text) if p in retrieved_pages]  # ignore invented pages
    if is_not_found(text) and not cited:
        return _result(question, NOT_FOUND_MESSAGE, False, [], chunks)
    return _result(question, text, True, cited or retrieved_pages, chunks)


def gemini_generator(
    settings=None,
    sdk_client=None,
    temperature: float = TEMPERATURE,
    max_tokens: int = MAX_OUTPUT_TOKENS,
) -> Generate:
    """Real Gemini generation call. Settings (key, model, timeout) come from Story 3's .env loader.

    SDK errors are raised unchanged; errors.friendly_error() turns them into messages.
    """
    from google import genai
    from google.genai import types

    if settings is None:
        try:
            from gemini_embeddings import load_settings
        except ImportError:
            raise GenerationError("gemini_embeddings (Story 3) is needed to read the .env settings") from None
        settings = load_settings()
    try:  # keep the key out of logs, exactly like Story 3
        from gemini_embeddings.config import install_log_redaction

        install_log_redaction(settings.api_key)
    except ImportError:
        pass

    client = sdk_client or genai.Client(
        api_key=settings.api_key,
        http_options=types.HttpOptions(timeout=int(settings.timeout_seconds * 1000)),
    )

    def generate(system_prompt: str, user_prompt: str) -> str:
        response = client.models.generate_content(
            model=settings.generation_model,
            contents=user_prompt,
            config=types.GenerateContentConfig(
                system_instruction=system_prompt,
                temperature=temperature,
                max_output_tokens=max_tokens,
            ),
        )
        try:
            return response.text or ""
        except Exception:  # blocked / no candidates
            return ""

    return generate
