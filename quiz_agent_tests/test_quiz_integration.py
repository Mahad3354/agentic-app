"""Integration with the real Sprint 2 library, Retriever agent and Story 3 settings.

Only google.genai.Client is stubbed. Skipped unless those packages are in the same repo.
"""

from types import SimpleNamespace

import pytest

from fakes_quiz import course_chunks, make_reply_for, words

multi_ingest = pytest.importorskip("multi_ingest")
pytest.importorskip("retriever_agent")
pytest.importorskip("gemini_embeddings")

from quiz_agent import OK, QuizAgent  # noqa: E402

KEY = "AIzaSyTESTONLY0000000000000000000abcd"


def vector(text, dim=768):
    import hashlib
    import math

    v = [0.0] * dim
    for w in words(text):
        v[int(hashlib.sha256(w.encode()).hexdigest(), 16) % dim] += 1.0
    n = math.sqrt(sum(x * x for x in v)) or 1.0
    return [x / n for x in v] if any(v) else [1.0] + [0.0] * (dim - 1)


class StubGoogleClient:
    embed_calls = 0
    generate_calls = 0

    def __init__(self, api_key=None, http_options=None):
        self.models = SimpleNamespace(embed_content=self._embed, generate_content=self._generate)

    def _embed(self, model, contents, config=None):
        StubGoogleClient.embed_calls += 1
        return SimpleNamespace(embeddings=[SimpleNamespace(values=vector(t, config.output_dimensionality)) for t in contents])

    def _generate(self, model, contents, config=None):
        StubGoogleClient.generate_calls += 1
        assert config.response_mime_type == "application/json"
        return SimpleNamespace(text=make_reply_for(contents))


@pytest.fixture
def library_dir(tmp_path, monkeypatch):
    import google.genai as genai

    monkeypatch.setattr(genai, "Client", StubGoogleClient)
    monkeypatch.setenv("GEMINI_API_KEY", KEY)
    monkeypatch.setenv("RETRIEVER_MIN_SCORE", "0.1")
    monkeypatch.chdir(tmp_path)
    StubGoogleClient.embed_calls = StubGoogleClient.generate_calls = 0
    d = tmp_path / "data" / "library"
    lib = multi_ingest.Library(d)
    rows = course_chunks()  # realistic page lengths
    for name in sorted({r["document_name"] for r in rows}):
        sha = name.encode().hex().ljust(64, "0")[:64]
        doc_id = multi_ingest.make_doc_id(name, sha)
        pages = [r for r in rows if r["document_name"] == name]
        lib.add_document(doc_id, name, sha, [
            {"chunk_id": f"{doc_id}_p{r['page_number']}_c0", "page_number": r["page_number"], "text": r["text"],
             "embedding": vector(r["text"])} for r in pages], pages=len(pages))
    lib.save()
    return d


def test_document_quiz_end_to_end(library_dir):
    quiz = QuizAgent.from_library(library_dir).generate_quiz(document="Data Structures.pdf")
    assert quiz.status == OK and len(quiz.questions) == 5
    assert {q.source["document_name"] for q in quiz.questions} == {"Data Structures.pdf"}
    assert (StubGoogleClient.embed_calls, StubGoogleClient.generate_calls) == (0, 1)


def test_topic_quiz_end_to_end_uses_2_calls(library_dir):
    quiz = QuizAgent.from_library(library_dir).generate_quiz(topic="TCP three-way handshake SYN ACK")
    assert quiz.ok and quiz.gemini_calls == 2
    assert (StubGoogleClient.embed_calls, StubGoogleClient.generate_calls) == (1, 1)
    assert quiz.questions[0].source["document_name"] == "Computer Networks.pdf"
