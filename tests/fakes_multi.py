"""Test doubles for Story 6. Nothing here calls the Gemini API.

- write_fake_pdf():  tiny stand-in "PDF" (header + pages separated by form feeds)
- FakeExtractor:     Story 1 stand-in with Story 1's exact rejection messages
- fake_chunk():      Story 2 stand-in producing the Story 2 chunk schema
- FakeEmbedder:      Story 3 stand-in: keyword vectors, counts API requests
- write_real_pdf():  a real PDF via PyMuPDF (combined-repo integration tests)
"""

import hashlib
import math
from pathlib import Path

from multi_ingest.sprint1 import DocumentRejected

FAKE_HEADER = b"%PDF-FAKE\n"
COURSES = {
    "algorithms.pdf": "array stack queue recursion sorting searching hashing trees graphs heaps",
    "networks.pdf": "tcp udp socket routing packet handshake congestion ethernet dns http",
    "signals.pdf": "fourier laplace convolution sampling filter frequency impulse spectrum aliasing",
}


def course_pages(name: str, pages: int = 20) -> list[str]:
    terms = COURSES[name].split()
    return [
        " ".join(f"Page {n} of {Path(name).stem}: {terms[(n + i) % len(terms)]} is explained with a worked example."
                 for i in range(8))
        for n in range(1, pages + 1)
    ]


def write_fake_pdf(path, pages) -> Path:
    path = Path(path)
    path.write_bytes(FAKE_HEADER + "\f".join(pages).encode())
    return path


class FakeExtractor:
    def __init__(self):
        self.calls = []

    def __call__(self, path):
        self.calls.append(Path(path).name)
        data = Path(path).read_bytes()
        if not data:
            raise DocumentRejected("The file is empty (0 bytes)")
        if not data.startswith(b"%PDF-"):
            raise DocumentRejected("The file is not a PDF")
        if b"CORRUPT" in data:
            raise DocumentRejected("Invalid or corrupted PDF file")
        texts = data[len(FAKE_HEADER):].decode().split("\f")
        warnings = []
        if len(texts) > 20:
            warnings.append(f"PDF has {len(texts)} pages; only the first 20 were extracted")
            texts = texts[:20]
        return [{"page": n, "text": t} for n, t in enumerate(texts, start=1)], warnings


def fake_chunk(pages, doc_id, size=300):
    chunks = []
    for page in pages:
        text = page["text"].strip()
        for i, start in enumerate(range(0, len(text), size)):
            chunks.append({"chunk_id": f"{doc_id}_p{page['page']}_c{i}", "page_number": page["page"],
                           "text": text[start:start + size]})
    return chunks


def keyword_vector(text: str, dim: int = 64) -> list[float]:
    v = [0.0] * dim
    for word in text.lower().replace(".", " ").replace(":", " ").split():
        v[int(hashlib.sha256(word.encode()).hexdigest(), 16) % dim] += 1.0
    norm = math.sqrt(sum(x * x for x in v)) or 1.0
    return [x / norm for x in v]


class FakeEmbedder:
    """chunks -> (chunks + "embedding", api_calls); 16 chunks per simulated request."""

    def __init__(self, dim: int = 64, batch_size: int = 16):
        self.dim, self.batch_size = dim, batch_size
        self.requests = 0
        self.texts: list[str] = []
        self.error = None  # set to an exception to make the next call fail

    def __call__(self, chunks):
        if self.error:
            error, self.error = self.error, None
            raise error
        calls = math.ceil(len(chunks) / self.batch_size)
        self.requests += calls
        self.texts += [c["text"] for c in chunks]
        return [{**c, "embedding": keyword_vector(c["text"], self.dim)} for c in chunks], calls


def write_real_pdf(path, pages) -> Path:
    import pymupdf

    doc = pymupdf.open()
    for text in pages:
        page = doc.new_page()
        if text:
            page.insert_textbox(pymupdf.Rect(60, 60, 540, 790), text, fontsize=10)
    doc.save(str(path))
    doc.close()
    return Path(path)
