"""Test doubles for the hallucination check. Nothing here calls the Gemini API."""

import json
from dataclasses import dataclass, field

CHUNKS = [
    {"chunk_id": "cn_p1_c0", "doc_id": "cn", "document_name": "Computer Networks.pdf", "page_number": 1,
     "text": "TCP opens a connection with a three-way handshake: the client sends SYN, the server replies "
             "SYN-ACK, and the client answers ACK. TCP is reliable and delivers bytes in order."},
    {"chunk_id": "cn_p2_c0", "doc_id": "cn", "document_name": "Computer Networks.pdf", "page_number": 2,
     "text": "UDP is connectionless and does not guarantee delivery or order. It has a small header and low "
             "delay, so it is used for DNS lookups, video calls and online games."},
    {"chunk_id": "ds_p1_c0", "doc_id": "ds", "document_name": "Data Structures.pdf", "page_number": 1,
     "text": "A stack is a last-in first-out structure. Push adds an item on top and pop removes the top item."},
]

GROUNDED_ANSWER = ("TCP opens a connection with a three-way handshake. The client sends SYN, the server replies "
                   "SYN-ACK and the client answers ACK [Page 1].")
PARTIAL_ANSWER = ("TCP opens a connection with a three-way handshake [Page 1]. "
                  "TCP was invented by Vint Cerf and Bob Kahn at Stanford in 1974.")
NOT_GROUNDED_ANSWER = "Quantum routers teleport packets between galaxies using entangled photons."
REFUSAL = "This information is not contained in the document."


def verdict(v, sources=(), unsupported=(), reason="checked") -> str:
    return json.dumps({"verdict": v, "supporting_sources": list(sources),
                       "unsupported_claims": list(unsupported), "reason": reason})


class ScriptedGemini:
    """(system, prompt, schema) -> scripted replies; an Exception in the list is raised. Records calls."""

    def __init__(self, *replies):
        self.replies, self.calls = list(replies), []

    def __call__(self, system, prompt, schema):
        self.calls.append({"system": system, "prompt": prompt, "schema": schema})
        reply = self.replies.pop(0) if self.replies else verdict("grounded", ["S1"])
        if isinstance(reply, BaseException):
            raise reply
        return reply


@dataclass
class Q:  # same fields as quiz_agent.schema.Question
    number: int
    question: str
    options: dict
    answer: str
    answer_text: str
    explanation: str
    source: dict

    def to_dict(self):
        return dict(self.__dict__)


def question(n, answer_text, chunk, explanation="From the page."):
    return Q(n, f"Question {n}?", {"A": answer_text, "B": "x", "C": "y", "D": "z"}, "A", answer_text, explanation,
             {"document_name": chunk["document_name"], "page_number": chunk["page_number"], "chunk_id": chunk["chunk_id"]})


@dataclass
class FakeQuizResult:
    status: str = "ok"
    questions: list = field(default_factory=list)
    message: str = ""
    gemini_calls: int = 1

    @property
    def ok(self):
        return self.status in ("ok", "smaller")

    def to_dict(self):
        return {"status": self.status, "message": self.message, "questions": [q.to_dict() for q in self.questions]}


class FakeQuizAgent:
    def __init__(self, questions, library):
        self.questions, self.library, self.calls = questions, library, []

    def generate_quiz(self, document=None, topic=None, num_questions=5):
        self.calls.append((document, topic, num_questions))
        return FakeQuizResult(questions=list(self.questions))


class FakeLibrary:
    def __init__(self, chunks=CHUNKS):
        self.chunks = list(chunks)
        self.documents = {c["doc_id"]: {"document_name": c["document_name"]} for c in self.chunks}
