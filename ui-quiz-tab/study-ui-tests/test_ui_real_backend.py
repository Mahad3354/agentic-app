"""RealBackend with the real earlier-story packages (library, retriever, Q&A, quiz agent).

Only google.genai.Client is stubbed. Skipped unless those packages are in the same repo.
"""

import hashlib
import json
import math
import re
from types import SimpleNamespace

import pytest

for pkg in ("multi_ingest", "retriever_agent", "quiz_agent", "qa_cli", "gemini_embeddings"):
    pytest.importorskip(pkg)

import multi_ingest  # noqa: E402

from study_ui import RealBackend, score_quiz  # noqa: E402

KEY = "AIzaSyTESTONLY0000000000000000000abcd"
PAGE_1 = ("TCP opens a connection with a three-way handshake: the client sends SYN, the server replies SYN-ACK and "
          "the client answers ACK. TCP is reliable and delivers bytes in order. ") * 3
PAGE_2 = ("UDP is connectionless and does not guarantee delivery or order. It has a small header and low delay, "
          "so it is used for DNS lookups, video calls and online games. ") * 3


def vector(text, dim=768):
    v = [0.0] * dim
    for w in re.findall(r"[a-z0-9\-]+", text.lower()):
        if len(w) > 2:
            v[int(hashlib.sha256(w.encode()).hexdigest(), 16) % dim] += 1.0
    n = math.sqrt(sum(x * x for x in v)) or 1.0
    return [x / n for x in v]


class StubGoogle:
    def __init__(self, *args, **kwargs):
        self.models = SimpleNamespace(embed_content=self._embed, generate_content=self._generate)

    def _embed(self, model, contents, config=None):
        return SimpleNamespace(embeddings=[SimpleNamespace(values=vector(t)) for t in contents])

    def _generate(self, model, contents, config=None):
        system = (config.system_instruction or "") if config else ""
        if "check quiz questions" in system:
            nums = re.findall(r"^Question (\d+):", contents, re.M)
            return SimpleNamespace(text=json.dumps({"results": [{"number": int(n), "supported": True, "reason": "ok"}
                                                                for n in nums]}))
        if "check whether an answer is supported" in system:
            return SimpleNamespace(text=json.dumps({"verdict": "grounded", "supporting_sources": ["S1"],
                                                    "unsupported_claims": [], "reason": "ok"}))
        if config is not None and config.response_mime_type == "application/json":  # quiz agent
            labels = re.findall(r"^\[(S\d+)\]", contents, re.M)
            n = int(re.search(r"Write (\d+) multiple-choice", contents).group(1))
            qs = [{"question": f"Which statement about TCP is true ({i})?",
                   "options": ["TCP opens a connection with a three-way handshake", "UDP is slow", "IP is a cable",
                               "DNS is a game"],
                   "answer": "A", "explanation": "Page 1.", "source_id": labels[0]} for i in range(n)]
            return SimpleNamespace(text=json.dumps({"questions": qs}))
        if "summarise" in system.lower():
            return SimpleNamespace(text="- TCP uses a three-way handshake [Page 1]\n- UDP is connectionless [Page 2]")
        return SimpleNamespace(text="TCP opens a connection with a three-way handshake: SYN, SYN-ACK, ACK [Page 1].")


@pytest.fixture
def ui_backend(tmp_path, monkeypatch):
    import google.genai as genai

    monkeypatch.setattr(genai, "Client", StubGoogle)
    monkeypatch.setenv("GEMINI_API_KEY", KEY)
    monkeypatch.setenv("RETRIEVER_MIN_SCORE", "0.1")
    monkeypatch.setenv("GEMINI_CACHE_DIR", str(tmp_path / "cache"))
    monkeypatch.setenv("APP_LOG_PATH", str(tmp_path / "app.log"))
    monkeypatch.chdir(tmp_path)
    try:
        from resilience import reset_shared_client

        reset_shared_client()
    except ImportError:
        reset_shared_client = None
    lib = multi_ingest.Library(tmp_path / "library")
    sha = "cd" * 32
    doc_id = multi_ingest.make_doc_id("Computer Networks.pdf", sha)
    rows = [{"chunk_id": f"{doc_id}_p{p}_c0", "doc_id": doc_id, "document_name": "Computer Networks.pdf",
             "page_number": p, "chunk_index": 0, "text": t, "embedding": vector(t)}
            for p, t in ((1, PAGE_1), (2, PAGE_2))]
    lib.add_document(doc_id, "Computer Networks.pdf", sha, rows, pages=2)
    lib.save()
    yield RealBackend.from_env(tmp_path / "library")
    if reset_shared_client:
        reset_shared_client()


def test_real_backend_chat_summary_quiz(ui_backend):
    assert ui_backend.documents() == ["Computer Networks.pdf"]
    answer = ui_backend.ask("What is the TCP three-way handshake?")
    assert "three-way handshake" in answer["answer"]
    assert answer["citations"][0] == {"document_name": "Computer Networks.pdf", "page_number": 1}
    summary = ui_backend.summarize("Computer Networks.pdf")
    assert "UDP is connectionless" in summary["summary"] and summary["citations"]
    quiz = ui_backend.make_quiz("Computer Networks.pdf", 2)
    assert quiz["status"] in ("ok", "smaller") and quiz["questions"]
    q = quiz["questions"][0]
    assert q["source"]["document_name"] == "Computer Networks.pdf"
    assert score_quiz(quiz["questions"], {q["number"]: q["answer"]}).correct >= 1
