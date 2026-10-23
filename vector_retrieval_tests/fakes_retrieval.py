"""Deterministic mocked embeddings and a fake 20-page course document.

KeywordEmbedder hashes words into vector slots (bag of words), so texts that
share words point in similar directions: enough to make "a known question
returns the expected page" testable without calling Gemini.
"""

import hashlib
import math
import re

DIM = 768
STOPWORDS = set(
    "the a an and or of to in on for is are was be by with it its this that as at from "
    "how what which why when does do each into one two can you your we our they their".split()
)

# 20 pages, one topic each: (page_number, [3 chunk texts])
TOPICS = [
    "algorithm steps input output correctness definition",
    "big-o asymptotic complexity growth rate upper bound",
    "array contiguous memory index constant access",
    "linked list nodes pointers next insertion deletion",
    "stack lifo push pop top undo",
    "queue fifo enqueue dequeue front rear",
    "recursion base case recursive call stack frames",
    "binary search sorted array halves middle element",
    "insertion sort bubble sort swaps nested loops quadratic",
    "merge sort divide halves merge sorted runs stable",
    "quicksort pivot partition smaller larger in-place",
    "hash table hash function buckets collisions chaining probing",
    "binary search tree keys ordered left subtree smaller right subtree larger",
    "avl tree balance factor rotations height balanced",
    "heap priority queue parent child heapify extract max",
    "graph vertices edges adjacency list matrix directed undirected",
    "breadth-first search bfs queue levels shortest unweighted",
    "depth-first search dfs backtracking visited stack",
    "dijkstra shortest path weighted edges distances relaxation",
    "dynamic programming memoization overlapping subproblems table",
]
FILLER = "This lecture explains ideas students should revise before the exam."


def course_pages() -> list[tuple[int, list[str]]]:
    pages = []
    for number, topic in enumerate(TOPICS, start=1):
        words = topic.split()
        chunks = [
            f"Page {number}. {FILLER} Key terms: {topic}.",
            f"{' '.join(words[:4]).capitalize()} are explained with examples. {FILLER} {topic}.",
            f"Summary of {topic}. Practice questions on {' '.join(words[-3:])}. {FILLER}",
        ]
        pages.append((number, chunks))
    return pages


def tokens(text: str) -> list[str]:
    return [w for w in re.findall(r"[a-z0-9\-]+", text.lower()) if len(w) > 2 and w not in STOPWORDS]


class KeywordEmbedder:
    """Mocked embedding model: deterministic, normalised, counts every call."""

    def __init__(self, dim: int = DIM):
        self.dim = dim
        self.calls: list[str] = []  # every text embedded (documents and queries)

    def vector(self, text: str) -> list[float]:
        v = [0.0] * self.dim
        for word in tokens(text):
            slot = int(hashlib.sha256(word.encode()).hexdigest(), 16) % self.dim
            v[slot] += 1.0
        norm = math.sqrt(sum(x * x for x in v)) or 1.0
        if norm == 1.0 and not any(v):
            v[0] = 1.0  # text with no keywords still gets a valid vector
        return [x / norm for x in v]

    def __call__(self, question: str) -> list[float]:
        """Query embedder interface used by Retriever."""
        self.calls.append(question)
        return self.vector(question)

    def embed_chunks(self, chunks: list[dict]) -> list[dict]:
        """Story 3 interface: chunks + "embedding"."""
        self.calls.extend(c["text"] for c in chunks)
        return [{**c, "embedding": self.vector(c["text"])} for c in chunks]


def story2_chunks(doc_id: str = "course") -> list[dict]:
    """The fake document in Story 2's chunk schema (60 chunks over 20 pages)."""
    return [
        {"chunk_id": f"{doc_id}_p{page}_c{i}", "page_number": page, "text": text}
        for page, texts in course_pages()
        for i, text in enumerate(texts)
    ]


def story3_chunks(embedder: KeywordEmbedder, doc_id: str = "course") -> list[dict]:
    """Same chunks with mocked embeddings, exactly like Story 3's output."""
    return embedder.embed_chunks(story2_chunks(doc_id))
