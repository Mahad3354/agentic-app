"""Helpers for the edge-case suite: real PDF files (made with PyMuPDF), a fake embedder and a
scripted Gemini. Nothing here calls the Gemini API, so the suite uses no quota."""

from __future__ import annotations

import hashlib
import json
import math
import re
from pathlib import Path

KEY = "AIzaSyTESTONLY0000000000000000000abcd"

NETWORKS_PAGES = [
    "TCP opens a connection with a three-way handshake: the client sends SYN, the server replies SYN-ACK and the "
    "client answers ACK. TCP is reliable, delivers bytes in order and retransmits lost segments. " * 2,
    "UDP is connectionless and does not guarantee delivery or order. It has a small header and low delay, so it "
    "is used for DNS lookups, video calls and online games where speed matters more than reliability. " * 2,
    "IP addresses identify hosts on a network. Routers forward packets hop by hop using the destination IP "
    "address and their routing tables, which are filled by protocols such as OSPF and BGP. " * 2,
]


def make_pdf(path, pages) -> Path:
    """A real PDF with a text layer: one page per string ('' = a blank page)."""
    import pymupdf

    doc = pymupdf.open()
    for text in pages:
        page = doc.new_page()
        if text:
            page.insert_textbox(pymupdf.Rect(50, 50, 550, 800), text, fontsize=10)
    doc.save(str(path))
    doc.close()
    return Path(path)


def make_scanned_pdf(path, pages: int = 2) -> Path:
    """Looks like a scan: every page is only a picture, there is no selectable text."""
    import pymupdf

    doc = pymupdf.open()
    for _ in range(pages):
        page = doc.new_page()
        pix = pymupdf.Pixmap(pymupdf.csRGB, pymupdf.IRect(0, 0, 200, 260), False)
        pix.clear_with(200)
        page.insert_image(page.rect, pixmap=pix)
    doc.save(str(path))
    doc.close()
    return Path(path)


def keyword_vector(text: str, dim: int = 64) -> list[float]:
    v = [0.0] * dim
    for w in re.findall(r"[a-z0-9\-]+", (text or "").lower()):
        if len(w) > 2:
            v[int(hashlib.sha256(w.encode()).hexdigest(), 16) % dim] += 1.0
    n = math.sqrt(sum(x * x for x in v)) or 1.0
    return [x / n for x in v]


class FakeEmbedder:
    """Pipeline(embed=...) stand-in: (chunks) -> (chunks with 'embedding', api_calls). Counts calls."""

    def __init__(self):
        self.calls = 0

    def __call__(self, chunks):
        self.calls += 1
        return [{**c, "embedding": keyword_vector(c["text"])} for c in chunks], 1


class ScriptedGemini:
    """generate(system, prompt[, schema]) -> scripted replies; an Exception in the list is raised."""

    def __init__(self, *replies):
        self.replies, self.calls = list(replies), 0

    def __call__(self, *args):
        self.calls += 1
        reply = self.replies.pop(0) if self.replies else "OK"
        if isinstance(reply, BaseException):
            raise reply
        return reply


def quiz_json(n: int, source="S1", options=4) -> str:
    letters = "ABCD"[:options]
    return json.dumps({"questions": [{"question": f"Question {i}?", "options": [f"opt {x}" for x in letters],
                                      "answer": "A", "explanation": "From the page.", "source_id": source}
                                     for i in range(1, n + 1)]})


def rate_limit_error():
    from google.genai import errors

    return errors.ClientError(429, {"error": {"code": 429, "message": "Resource exhausted",
                                              "status": "RESOURCE_EXHAUSTED"}})
