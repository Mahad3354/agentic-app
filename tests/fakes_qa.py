"""Test doubles for Story 5. Nothing here calls the Gemini API.

- course_chunks():   a fake 20-page course document in Story 2/4 chunk format
- KeywordRetriever:  Story 4 stand-in, ranks chunks by shared keywords
- RuleBasedGemini:   generation stand-in that follows the system prompt's rules:
                     cites pages whose passage shares 2+ keywords with the question,
                     otherwise replies with the exact "not contained" sentence
- ScriptedGemini:    returns fixed replies / raises fixed errors, records prompts
- rate_limit_error() a real google-genai 429 ClientError
"""

import hashlib
import math
import re
from types import SimpleNamespace

from google.genai import errors

from qa_cli.prompt import NOT_FOUND_MESSAGE

STOPWORDS = set(
    "the a an and or of to in on for is are was be by with it its this that as at from how what "
    "which why when does do each into one two can you your we our they their about between".split()
)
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


def tokens(text: str) -> set[str]:
    return {w for w in re.findall(r"[a-z0-9\-]+", text.lower()) if len(w) > 2 and w not in STOPWORDS}


def course_chunks(doc_id: str = "course") -> list[dict]:
    chunks = []
    for page, topic in enumerate(TOPICS, start=1):
        texts = [f"Page {page} covers {topic}. {FILLER}", f"Summary: {topic}. Practice questions follow. {FILLER}"]
        for i, text in enumerate(texts):
            chunks.append({"chunk_id": f"{doc_id}_p{page}_c{i}", "page_number": page, "text": text})
    return chunks


def keyword_vector(text: str, dim: int = 768) -> list[float]:
    """Deterministic bag-of-words embedding (for the combined-repo integration tests)."""
    v = [0.0] * dim
    for word in tokens(text):
        v[int(hashlib.sha256(word.encode()).hexdigest(), 16) % dim] += 1.0
    norm = math.sqrt(sum(x * x for x in v))
    if norm == 0:
        v[0], norm = 1.0, 1.0
    return [x / norm for x in v]


class KeywordRetriever:
    """Story 4 stand-in: same .retrieve(question, k) -> obj with .chunks interface."""

    def __init__(self, chunks=None):
        self.chunks = chunks if chunks is not None else course_chunks()
        self.questions: list[str] = []
        self.error = None  # set to an exception to simulate a failing embedding call

    def retrieve(self, question, k=3):
        self.questions.append(question)
        if self.error:
            raise self.error
        q = tokens(question)
        scored = sorted(
            enumerate(self.chunks),
            key=lambda item: (-len(q & tokens(item[1]["text"])), item[0]),
        )[:k]
        chunks = [
            {**c, "rank": r, "similarity_score": round(len(q & tokens(c["text"])) / (len(q) or 1), 4)}
            for r, (_, c) in enumerate(scored, start=1)
        ]
        return SimpleNamespace(chunks=chunks)


_PASSAGE = re.compile(r'\[Page (\d+)\] \(chunk ([^)]+)\)\n"""\n(.*?)\n"""', re.DOTALL)


class RuleBasedGemini:
    """Generation stand-in obeying the grounding rules (see module docstring)."""

    def __init__(self):
        self.calls: list[tuple[str, str]] = []

    def __call__(self, system_prompt: str, user_prompt: str) -> str:
        self.calls.append((system_prompt, user_prompt))
        question = user_prompt.rsplit("Question:", 1)[1].strip()
        q = tokens(question)
        passages = [(page, text, len(q & tokens(text))) for page, _cid, text in _PASSAGE.findall(user_prompt)]
        best = max((overlap for _, _, overlap in passages), default=0)
        cited = []
        for page, text, overlap in passages:
            # relevant = shares 2+ keywords AND is nearly as relevant as the best passage
            if overlap >= 2 and overlap >= 0.6 * best and page not in [p for p, _ in cited]:
                sentences = [" ".join(s.split()).rstrip(".") for s in re.split(r"(?<=[.!?])\s+", text) if s.strip()]
                cited.append((page, max(sentences, key=lambda s: len(q & tokens(s)))))
        if not cited:
            return NOT_FOUND_MESSAGE
        return " ".join(f"{sentence} [Page {page}]." for page, sentence in cited)


class ScriptedGemini:
    """Returns the given replies in order; an Exception in the list is raised instead."""

    def __init__(self, *replies):
        self.replies = list(replies)
        self.calls: list[tuple[str, str]] = []

    def __call__(self, system_prompt: str, user_prompt: str) -> str:
        self.calls.append((system_prompt, user_prompt))
        reply = self.replies.pop(0) if self.replies else "OK [Page 1]"
        if isinstance(reply, BaseException):
            raise reply
        return reply


def rate_limit_error():
    return errors.ClientError(429, {"error": {
        "code": 429, "message": "You exceeded your current quota.", "status": "RESOURCE_EXHAUSTED"}})


def chunk(page: int, text: str, i: int = 0, doc: str = "doc") -> dict:
    return {"chunk_id": f"{doc}_p{page}_c{i}", "page_number": page, "text": text}
