"""Test doubles for the quiz agent. Nothing here calls the Gemini API.

- course_chunks():   two course documents in the Sprint 2 library format (4 pages each)
- FakeLibrary:       .chunks and .documents, like multi_ingest.Library
- KeywordRetriever:  RetrieverAgent stand-in: .retrieve(topic, doc_filter) -> .found/.chunks
- ScriptedGemini:    generation stand-in: returns scripted replies (or raises them), records calls
- make_reply():      a valid quiz JSON reply for the given source labels
"""

import json
import re
from types import SimpleNamespace

COURSES = {
    "Data Structures.pdf": [
        "A stack is a last-in first-out (LIFO) structure. Push adds an item on top and pop removes the top item. "
        "Stacks are used for undo features, for matching brackets and for the call stack of a running program.",
        "A queue is a first-in first-out (FIFO) structure. Enqueue adds at the rear and dequeue removes from the front. "
        "Queues are used for printer jobs, breadth-first search and buffering data between processes.",
        "A binary search tree keeps smaller keys in the left subtree and larger keys in the right subtree. "
        "Searching a balanced tree takes O(log n) time, but a degenerate tree can take O(n) time.",
        "A hash table maps keys to buckets with a hash function. Two keys in the same bucket cause a collision, "
        "which can be resolved with chaining or with open addressing such as linear probing.",
    ],
    "Computer Networks.pdf": [
        "TCP opens a connection with a three-way handshake: the client sends SYN, the server replies SYN-ACK, "
        "and the client answers ACK. TCP is reliable and delivers bytes in order.",
        "UDP is connectionless and does not guarantee delivery or order. It has a small header and low delay, "
        "so it is used for DNS lookups, video calls and online games.",
        "IP routers forward packets hop by hop using routing tables. Each packet carries source and destination "
        "addresses, and routers choose the next hop for the destination network.",
        "DNS translates domain names into IP addresses. A resolver asks root, TLD and authoritative name servers, "
        "and caches answers for the time given by the record's TTL.",
    ],
}
STOP = set("the a an and or of to in is are by for with it its as at on how what which does do".split())


def doc_id(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", name.lower().removesuffix(".pdf")).strip("-") + "-0000abcd"


REVIEW = (" Review: be ready to explain this idea in your own words, give one example from the lecture"
          " and say when it is the right choice. Key point: ")


def page_text(text: str) -> str:
    """A realistic chunk (~450-500 chars, like Story 2's 500-1000): the page text plus a review paragraph."""
    return text + REVIEW + text.split(". ")[0] + "."


def course_chunks(courses=COURSES, realistic=True) -> list[dict]:
    return [
        {"chunk_id": f"{doc_id(name)}_p{page}_c0", "doc_id": doc_id(name), "document_name": name,
         "page_number": page, "text": page_text(text) if realistic else text}
        for name, pages in courses.items() for page, text in enumerate(pages, start=1)
    ]


class FakeLibrary:
    def __init__(self, chunks):
        self.chunks = list(chunks)
        self.documents = {}
        for c in self.chunks:
            self.documents.setdefault(c["doc_id"], {"document_name": c["document_name"], "chunks": 0})["chunks"] += 1

    def __len__(self):
        return len(self.chunks)


def words(text: str) -> set[str]:
    return {w for w in re.findall(r"[a-z0-9\-]+", text.lower()) if len(w) > 2 and w not in STOP}


class KeywordRetriever:
    """RetrieverAgent stand-in (one 'embedding call' per retrieve)."""

    def __init__(self, library, top_k=8, min_overlap=1):
        self.library, self.top_k, self.min_overlap = library, top_k, min_overlap
        self.calls = []

    def retrieve(self, query, doc_filter=None):
        self.calls.append((query, doc_filter))
        q = words(query)
        pool = [c for c in self.library.chunks
                if doc_filter is None or c["document_name"].lower().removesuffix(".pdf") == doc_filter.lower().removesuffix(".pdf")]
        scored = sorted(((len(q & words(c["text"])), i, c) for i, c in enumerate(pool)), key=lambda t: (-t[0], t[1]))
        hits = [c for score, _, c in scored if score >= self.min_overlap][: self.top_k]
        return SimpleNamespace(found=bool(hits), chunks=hits, message="" if hits else "no relevant content found")


class ScriptedGemini:
    """Returns replies in order; an Exception in the list is raised. A callable is called with the prompt."""

    def __init__(self, *replies):
        self.replies = list(replies)
        self.calls: list[dict] = []

    def __call__(self, system_prompt, user_prompt, json_schema):
        self.calls.append({"system": system_prompt, "prompt": user_prompt, "schema": json_schema})
        reply = self.replies.pop(0) if self.replies else make_reply_for(user_prompt)
        if isinstance(reply, BaseException):
            raise reply
        return reply(user_prompt) if callable(reply) else reply


def make_reply(source_ids, n=5, **overrides) -> str:
    """A valid quiz JSON reply citing the given source labels in turn."""
    questions = []
    for i in range(n):
        q = {"question": f"Question {i + 1} about the material?",
             "options": [f"Option {i}-a", f"Option {i}-b", f"Option {i}-c", f"Option {i}-d"],
             "answer": "ABCD"[i % 4], "explanation": f"Because the passage says so ({i + 1}).",
             "source_id": source_ids[i % len(source_ids)]}
        q.update(overrides)
        questions.append(q)
    return json.dumps({"questions": questions})


def labels_in(prompt: str) -> list[str]:
    return re.findall(r"^\[(S\d+)\]", prompt, re.M)


def asked_for(prompt: str) -> int:
    return int(re.search(r"Write (\d+) multiple-choice questions", prompt).group(1))


def make_reply_for(prompt: str) -> str:
    """Grounded fake: as many questions as asked, citing the labels present in the prompt."""
    return make_reply(labels_in(prompt), n=asked_for(prompt))


def rate_limit_error():
    from google.genai import errors

    return errors.ClientError(429, {"error": {"code": 429, "message": "quota", "status": "RESOURCE_EXHAUSTED"}})
