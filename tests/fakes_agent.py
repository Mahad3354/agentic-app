"""Test doubles for the retriever agent. Nothing here calls the Gemini API.

- KeywordEmbedder: mocked Gemini embeddings (bag of words); counts every call
- FakeLibrary:     same contract as Sprint 2's multi_ingest.Library
                   (.search(vector, k) -> [(chunk, score)], .documents, len())
- COURSES:         three course documents, one topic per page. "window" appears in
                   two documents on purpose, so the document filter can be tested.
"""

import hashlib
import math
import re

import numpy as np

DIM = 256
STOPWORDS = set("the a an and or of to in on for is are was be by with it its this that as at from how "
                "what which why when does do each into can you your we explain explains about".split())

COURSES = {
    "Data Structures.pdf": [
        "stack lifo push pop undo",
        "queue fifo enqueue dequeue buffer",
        "binary search tree keys ordered subtree",
        "hash table hash function collisions chaining",
        "sliding window technique array subarray",
    ],
    "Computer Networks.pdf": [
        "tcp three-way handshake syn ack connection",
        "udp datagram connectionless best effort",
        "ip routing packets router forwarding",
        "dns domain name resolution resolver",
        "congestion control sliding window tcp",
    ],
    "Signals and Systems.pdf": [
        "fourier transform frequency spectrum",
        "laplace transform poles zeros stability",
        "convolution impulse response lti",
        "sampling nyquist rate aliasing",
        "low-pass filter cutoff frequency",
    ],
}


def tokens(text: str) -> list[str]:
    return [w for w in re.findall(r"[a-z0-9\-]+", text.lower()) if len(w) > 2 and w not in STOPWORDS]


def keyword_vector(text: str, dim: int = DIM) -> list[float]:
    v = [0.0] * dim
    for word in tokens(text):
        v[int(hashlib.sha256(word.encode()).hexdigest(), 16) % dim] += 1.0
    norm = math.sqrt(sum(x * x for x in v))
    if norm == 0:
        v[0], norm = 1.0, 1.0
    return [x / norm for x in v]


class KeywordEmbedder:
    """Query embedder interface: question -> vector. Records every call."""

    def __init__(self, dim: int = DIM):
        self.dim = dim
        self.calls: list[str] = []

    def __call__(self, question: str) -> list[float]:
        self.calls.append(question)
        return keyword_vector(question, self.dim)


def doc_id_for(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", name.lower().removesuffix(".pdf")).strip("-") + "-" + hashlib.sha256(name.encode()).hexdigest()[:8]


def course_chunks(courses=COURSES) -> list[dict]:
    """Chunks in the Sprint 2 library format (+ embedding)."""
    chunks = []
    for name, topics in courses.items():
        doc_id = doc_id_for(name)
        for page, topic in enumerate(topics, start=1):
            text = f"Page {page}. {topic}. This lecture covers {topic} with worked examples."
            chunks.append({"chunk_id": f"{doc_id}_p{page}_c0", "doc_id": doc_id, "document_name": name,
                           "page_number": page, "text": text, "embedding": keyword_vector(text)})
    return chunks


class FakeLibrary:
    """Exact-cosine stand-in for multi_ingest.Library (same search() contract)."""

    def __init__(self, chunks):
        self.rows = [{k: v for k, v in c.items() if k != "embedding"} for c in chunks]
        dim = len(chunks[0]["embedding"]) if chunks else DIM
        self.vectors = np.asarray([c["embedding"] for c in chunks], dtype="float32").reshape(len(chunks), dim)
        if len(chunks):
            self.vectors /= np.linalg.norm(self.vectors, axis=1, keepdims=True)
        self.documents = {}
        for c in chunks:
            info = self.documents.setdefault(c["doc_id"], {"document_name": c["document_name"], "chunks": 0})
            info["chunks"] += 1
        self.searches = 0

    def __len__(self):
        return len(self.rows)

    def search(self, vector, k=3):
        self.searches += 1
        q = np.asarray(vector, dtype="float32")
        if q.shape[0] != self.vectors.shape[1]:
            raise ValueError(f"Query has {q.shape[0]} dimensions but the library has {self.vectors.shape[1]}")
        q = q / (np.linalg.norm(q) or 1.0)
        scores = self.vectors @ q
        order = sorted(range(len(self.rows)), key=lambda i: (-round(float(scores[i]), 6), i))
        return [(self.rows[i], float(scores[i])) for i in order[:k]]
