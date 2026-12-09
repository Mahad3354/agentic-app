"""Integration with the real earlier stories (library, retriever, Q&A answer, quiz agent).

Only google.genai.Client is stubbed. Skipped unless those packages are in the same repo.
"""

import hashlib
import json
import math
import re
from types import SimpleNamespace

import pytest

from fakes_orch import chunks_for

multi_ingest = pytest.importorskip("multi_ingest")
for pkg in ("retriever_agent", "quiz_agent", "qa_cli", "gemini_embeddings"):
    pytest.importorskip(pkg)

from orchestrator import build_orchestrator  # noqa: E402

KEY = "AIzaSyTESTONLY0000000000000000000abcd"


def vector(text, dim=768):
    v = [0.0] * dim
    for w in re.findall(r"[a-z0-9\-]+", text.lower()):
        if len(w) > 2:
            v[int(hashlib.sha256(w.encode()).hexdigest(), 16) % dim] += 1.0
    n = math.sqrt(sum(x * x for x in v)) or 1.0
    return [x / n for x in v]


class StubGoogle:
    calls = {"embed": 0, "generate": 0, "router": 0}

    def __init__(self, api_key=None, http_options=None):
        self.models = SimpleNamespace(embed_content=self._embed, generate_content=self._generate)

    def _embed(self, model, contents, config=None):
        StubGoogle.calls["embed"] += 1
        return SimpleNamespace(embeddings=[SimpleNamespace(values=vector(t, config.output_dimensionality)) for t in contents])

    def _generate(self, model, contents, config=None):
        StubGoogle.calls["generate"] += 1
        system = config.system_instruction or ""
        if "route a student's message" in system:
            StubGoogle.calls["router"] += 1
            return SimpleNamespace(text="summarize")
        if "check quiz questions" in system:  # hallucination check: quiz verifier (if installed)
            nums = re.findall(r"^Question (\d+):", contents, re.M)
            return SimpleNamespace(text=json.dumps({"results": [{"number": int(n), "supported": True, "reason": "ok"}
                                                                for n in nums]}))
        if "check whether an answer is supported" in system:  # hallucination check: answer verifier
            return SimpleNamespace(text=json.dumps({"verdict": "grounded", "supporting_sources": ["S1"],
                                                    "unsupported_claims": [], "reason": "ok"}))
        if config.response_mime_type == "application/json":  # quiz agent
            labels = re.findall(r"^\[(S\d+)\]", contents, re.M)
            n = int(re.search(r"Write (\d+) multiple-choice", contents).group(1))
            qs = [{"question": f"Q{i}?", "options": ["a", "b", "c", "d"], "answer": "A", "explanation": "x.",
                   "source_id": labels[i % len(labels)]} for i in range(n)]
            return SimpleNamespace(text=json.dumps({"questions": qs}))
        if "summarize" in system.lower():
            return SimpleNamespace(text="- TCP uses a three-way handshake [S1]")
        return SimpleNamespace(text="TCP opens a connection with a three-way handshake [Page 1].")


@pytest.fixture
def library_dir(tmp_path, monkeypatch):
    import google.genai as genai

    monkeypatch.setattr(genai, "Client", StubGoogle)
    monkeypatch.setenv("GEMINI_API_KEY", KEY)
    monkeypatch.setenv("RETRIEVER_MIN_SCORE", "0.1")
    monkeypatch.chdir(tmp_path)
    StubGoogle.calls = {"embed": 0, "generate": 0, "router": 0}
    lib = multi_ingest.Library(tmp_path / "library")
    text = ("TCP opens a connection with a three-way handshake: the client sends SYN, the server replies SYN-ACK and "
            "the client answers ACK. TCP is reliable and delivers bytes in order. ") * 3
    rows = chunks_for({"Computer Networks.pdf": [text, text.replace("TCP", "UDP")]})
    sha = "ab" * 32
    doc_id = multi_ingest.make_doc_id("Computer Networks.pdf", sha)
    lib.add_document(doc_id, "Computer Networks.pdf", sha, [
        {**r, "chunk_id": f"{doc_id}_p{r['page_number']}_c0", "embedding": vector(r["text"])} for r in rows], pages=2)
    lib.save()
    return tmp_path / "library"


def test_question_end_to_end(library_dir):
    turn = build_orchestrator(library_dir).handle("What is the TCP three-way handshake?")
    assert turn.agent == "retriever" and "three-way handshake" in turn.text
    assert turn.grounding["grounded"] is True and turn.sources[0]["document_name"] == "Computer Networks.pdf"
    assert StubGoogle.calls["router"] == 0  # keywords decided


def test_quiz_end_to_end(library_dir):
    turn = build_orchestrator(library_dir).handle("Quiz me on Computer Networks")
    assert turn.agent == "quiz" and turn.ok and turn.data["quiz"]["status"] in ("ok", "smaller")


def test_summary_end_to_end(library_dir):
    turn = build_orchestrator(library_dir).handle("Summarize Computer Networks")
    assert turn.agent == "summarizer" and "[Computer Networks.pdf, p.1]" in turn.text


def test_ambiguous_end_to_end_uses_one_gemini_routing_call(library_dir):
    turn = build_orchestrator(library_dir).handle("networks handshake")
    assert turn.route == "gemini" and turn.agent == "summarizer" and StubGoogle.calls["router"] == 1
