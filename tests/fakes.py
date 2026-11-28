"""Test doubles for Story 3: fake Gemini client / SDK and Story 2-shaped chunks.

No test touches the real Gemini API (except the opt-in test_live.py)."""

import hashlib
import math
from types import SimpleNamespace

FAKE_KEY = "AIzaSyTESTONLY0000000000000000000abcd"  # looks real, is not
DIM = 768


def fake_vector(text: str, dim: int = DIM) -> list[float]:
    """Deterministic, normalised pseudo-embedding for a text."""
    seed = hashlib.sha256(text.encode()).digest()
    raw = [((seed[i % 32] + i) % 97) - 48 + 0.5 for i in range(dim)]
    norm = math.sqrt(sum(v * v for v in raw))
    return [v / norm for v in raw]


class FakeClient:
    """Stands in for GeminiClient: records every request, can fail on demand."""

    def __init__(self, dim: int = DIM, failures=()):
        self.dim = dim
        self.failures = list(failures)  # exceptions raised by the next calls, in order
        self.embed_calls: list[list[str]] = []
        self.generate_calls: list[str] = []

    def embed(self, texts, task_type="RETRIEVAL_DOCUMENT"):
        self.embed_calls.append(list(texts))
        if self.failures:
            raise self.failures.pop(0)
        return [fake_vector(t, self.dim) for t in texts]

    def generate(self, prompt, max_tokens=16):
        self.generate_calls.append(prompt)
        return "OK"


class FakeSdk:
    """Stands in for google.genai.Client: `.models.embed_content` / `.generate_content`."""

    def __init__(self, dim: int = DIM, errors=(), count_override=None):
        self.dim = dim
        self.errors = list(errors)
        self.count_override = count_override
        self.embed_requests: list[dict] = []
        self.generate_requests: list[dict] = []
        self.models = SimpleNamespace(
            embed_content=self._embed_content, generate_content=self._generate_content
        )

    def _embed_content(self, model, contents, config=None):
        self.embed_requests.append({"model": model, "contents": contents, "config": config})
        if self.errors:
            raise self.errors.pop(0)
        n = len(contents) if self.count_override is None else self.count_override
        values = [[3.0] * self.dim for _ in range(n)]  # not normalised on purpose
        return SimpleNamespace(embeddings=[SimpleNamespace(values=v) for v in values])

    def _generate_content(self, model, contents, config=None):
        self.generate_requests.append({"model": model, "contents": contents, "config": config})
        if self.errors:
            raise self.errors.pop(0)
        return SimpleNamespace(text="OK")


def story2_chunks(pages: int = 20, per_page: int = 3) -> list[dict]:
    """Chunks in exactly the Story 2 schema, ~900 characters each."""
    chunks = []
    for page in range(1, pages + 1):
        for i in range(per_page):
            text = f"Page {page} chunk {i}. " + "Course notes about data structures. " * 25
            chunks.append({"chunk_id": f"doc_p{page}_c{i}", "page_number": page, "text": text})
    return chunks
