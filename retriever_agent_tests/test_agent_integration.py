"""Integration with the real Sprint 2 library and Story 3 client (only Google's HTTP client stubbed).

Skipped unless multi_ingest and gemini_embeddings are in the same repository.
"""

from types import SimpleNamespace

import pytest

from fakes_agent import COURSES, keyword_vector

multi_ingest = pytest.importorskip("multi_ingest")
gemini = pytest.importorskip("gemini_embeddings")

from retriever_agent import NO_RELEVANT_CONTENT, RetrieverAgent  # noqa: E402

KEY = "AIzaSyTESTONLY0000000000000000000abcd"


class StubGoogleClient:
    """Replaces google.genai.Client: keyword embeddings, counts requests, no network."""

    requests = 0

    def __init__(self, api_key=None, http_options=None):
        self.models = SimpleNamespace(embed_content=self._embed)

    def _embed(self, model, contents, config=None):
        StubGoogleClient.requests += 1
        return SimpleNamespace(embeddings=[SimpleNamespace(values=keyword_vector(t, config.output_dimensionality))
                                           for t in contents])


@pytest.fixture
def real_library(tmp_path, monkeypatch):
    """A saved Sprint 2 library of the three courses (built with the real Library class)."""
    import google.genai as genai

    monkeypatch.setattr(genai, "Client", StubGoogleClient)
    monkeypatch.setenv("GEMINI_API_KEY", KEY)
    monkeypatch.chdir(tmp_path)
    StubGoogleClient.requests = 0
    lib_dir = tmp_path / "data" / "library"
    library = multi_ingest.Library(lib_dir)
    for name, topics in COURSES.items():
        doc_id = multi_ingest.make_doc_id(name, name.encode().hex().ljust(64, "0"))
        chunks = [{"chunk_id": f"{doc_id}_p{p}_c0", "page_number": p, "text": f"Page {p}. {t}.",
                   "embedding": keyword_vector(f"Page {p}. {t}.", 768)} for p, t in enumerate(topics, start=1)]
        library.add_document(doc_id, name, name.encode().hex().ljust(64, "0"), chunks, pages=len(topics))
    library.save()
    return lib_dir


def test_from_library_end_to_end(real_library):
    agent = RetrieverAgent.from_library(real_library, min_score=0.2)
    result = agent.retrieve("How does the TCP three-way handshake work?")
    assert result.found and (result.chunks[0]["document_name"], result.chunks[0]["page_number"]) == ("Computer Networks.pdf", 1)
    assert StubGoogleClient.requests == 1  # one embedding call; the library was loaded, not re-embedded


def test_filter_and_threshold_on_the_real_library(real_library):
    agent = RetrieverAgent.from_library(real_library, min_score=0.2)
    filtered = agent.retrieve("sliding window", doc_filter="Data Structures")
    assert filtered.documents == ["Data Structures.pdf"]
    unrelated = agent.retrieve("good biryani recipe")
    assert not unrelated.found and unrelated.message == NO_RELEVANT_CONTENT
    assert StubGoogleClient.requests == 2


def test_rate_limit_after_retries_is_a_readable_error(real_library, monkeypatch):
    from google.genai import errors

    from retriever_agent import RetrieverError

    def always_429(self, model, contents, config=None):
        raise errors.ClientError(429, {"error": {"code": 429, "message": "quota", "status": "RESOURCE_EXHAUSTED"}})

    monkeypatch.setattr(StubGoogleClient, "_embed", always_429)
    real_retry = gemini.embedder.call_with_retry  # Story 3 waits 2 s, 4 s, 8 s between retries: skip the waiting
    monkeypatch.setattr(gemini.embedder, "call_with_retry", lambda *a, **k: real_retry(*a, **{**k, "sleep": lambda s: None}))
    agent = RetrieverAgent.from_library(real_library, min_score=0.2)
    with pytest.raises(RetrieverError, match="rate limit"):
        agent.retrieve("tcp")


def test_missing_key_is_a_clean_startup_error(real_library, monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY")
    with pytest.raises(Exception, match="GEMINI_API_KEY is not set"):
        RetrieverAgent.from_library(real_library)
