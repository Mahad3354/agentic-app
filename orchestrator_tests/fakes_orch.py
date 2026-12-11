"""Test doubles for the orchestrator. Nothing here calls the Gemini API."""

import re
from types import SimpleNamespace

DOCS = {
    "Data Structures.pdf": [
        "A stack is a last-in first-out structure: push adds an item on top and pop removes the top item.",
        "A queue is a first-in first-out structure: enqueue adds at the rear and dequeue removes from the front.",
    ],
    "Computer Networks.pdf": [
        "TCP opens a connection with a three-way handshake: the client sends SYN, the server replies SYN-ACK, "
        "and the client answers ACK.",
        "UDP is connectionless and does not guarantee delivery or order of packets.",
    ],
}


def words(text):
    return {w for w in re.findall(r"[a-z0-9\-]+", text.lower()) if len(w) > 2}


def chunks_for(docs=DOCS):
    return [{"chunk_id": f"{name[:2].lower()}_p{p}_c0", "doc_id": name[:2].lower(), "document_name": name,
             "page_number": p, "text": t} for name, pages in docs.items() for p, t in enumerate(pages, start=1)]


class FakeLibrary:
    def __init__(self, docs=DOCS):
        self.chunks = chunks_for(docs)
        self.documents = {c["doc_id"]: {"document_name": c["document_name"]} for c in self.chunks}


class FakeRetriever:
    """RetrieverAgent stand-in: keyword overlap, records (query, doc_filter)."""

    def __init__(self, library):
        self.library, self.calls = library, []

    def retrieve(self, query, doc_filter=None):
        self.calls.append((query, doc_filter))
        q = words(query)
        pool = [c for c in self.library.chunks if not doc_filter
                or c["document_name"].lower().removesuffix(".pdf") == doc_filter.lower().removesuffix(".pdf")]
        hits = sorted((c for c in pool if len(q & words(c["text"])) >= 2), key=lambda c: -len(q & words(c["text"])))[:3]
        return SimpleNamespace(found=bool(hits), chunks=hits)


class FakeAnswer:
    """generate_grounded_answer stand-in: answers with the best chunk's text and cites its page."""

    def __init__(self):
        self.calls = []

    def __call__(self, question, chunks):
        self.calls.append(question)
        top = chunks[0]
        return {"answer": f"{top['text']} [Page {top['page_number']}]", "found": True, "pages": [top["page_number"]]}


class FakeSummarizer:
    def __init__(self, library):
        self.library, self.calls = library, []

    def summarize(self, document=None, topic=None):
        self.calls.append((document, topic))
        chunks = [c for c in self.library.chunks if document is None or c["document_name"] == document]
        return {"summary": " ".join(c["text"] for c in chunks),
                "sources": [{"document_name": c["document_name"], "page_number": c["page_number"]} for c in chunks],
                "chunks": chunks, "gemini_calls": 1}


class FakeQuiz:
    def __init__(self):
        self.calls = []

    def generate_quiz(self, document=None, topic=None, num_questions=5):
        self.calls.append((document, topic, num_questions))
        src = {"document_name": document or "Computer Networks.pdf", "page_number": 1, "chunk_id": "x"}
        questions = [SimpleNamespace(number=n, question=f"Question {n}?",
                                     options={"A": "a", "B": "b", "C": "c", "D": "d"}, answer="B", answer_text="b",
                                     explanation="Because.", source=src) for n in range(1, num_questions + 1)]
        return SimpleNamespace(ok=True, message="", questions=questions, gemini_calls=1,
                               to_dict=lambda: {"status": "ok", "questions": [q.__dict__ for q in questions]})


class FakeChecker:
    def __init__(self, grounded=True):
        self.grounded, self.calls = grounded, []

    def check(self, answer, chunks):
        self.calls.append((answer, len(chunks)))
        return {"grounded": self.grounded, "score": 1.0 if self.grounded else 0.3, "unsupported": []}


class ScriptedClassifier:
    """Gemini intent classifier stand-in: returns the scripted labels (or raises), records messages."""

    def __init__(self, *labels):
        self.labels, self.calls = list(labels), []

    def __call__(self, message, descriptions):
        self.calls.append((message, dict(descriptions)))
        label = self.labels.pop(0) if self.labels else "unclear"
        if isinstance(label, BaseException):
            raise label
        return label
