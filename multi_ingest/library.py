"""SUBTASK 2b - One searchable index for all documents, saved to disk.

data/library/ (git-ignored):
    index.faiss    FAISS IndexFlatIP of L2-normalised vectors (inner product = cosine)
    chunks.json    one row per vector: chunk_id, doc_id, document_name, page_number, text
    manifest.json  the documents in the library (see manifest.py)

Library.open() loads the saved files if they exist: a restart needs ZERO embedding
calls. search(vector, k) has the same shape as Story 4's VectorStore.search, so the
Story 4 Retriever / Story 5 CLI can run on the whole library.
"""

from __future__ import annotations

import json
import logging
import os
import tempfile
from pathlib import Path
from typing import Callable, Optional, Sequence

import faiss
import numpy as np

from .manifest import Manifest

logger = logging.getLogger("multi_ingest")

DEFAULT_LIBRARY_DIR = "data/library"
INDEX_FILE, CHUNKS_FILE, MANIFEST_FILE = "index.faiss", "chunks.json", "manifest.json"
ROW_KEYS = ("chunk_id", "doc_id", "document_name", "page_number", "text")


class LibraryError(Exception):
    """The library could not be loaded or changed. `str(exc)` is user-readable."""


def _matrix(vectors: Sequence[Sequence[float]]) -> np.ndarray:
    m = np.asarray(vectors, dtype="float32")
    if m.ndim == 1:
        m = m.reshape(1, -1)
    if m.size == 0 or not np.all(np.isfinite(m)) or np.any(np.linalg.norm(m, axis=1) == 0):
        raise LibraryError("Embeddings are empty, all zeros or contain NaN values")
    faiss.normalize_L2(m)
    return m


def _write_atomic(path: Path, write: Callable[[str], None]) -> None:
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}-", suffix=".tmp")
    os.close(fd)
    try:
        write(tmp)
        os.replace(tmp, path)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise


class Library:
    def __init__(self, directory=DEFAULT_LIBRARY_DIR, index=None, chunks=None, manifest=None):
        self.directory = Path(directory)
        self.index = index
        self.chunks: list[dict] = chunks or []
        self.manifest: Manifest = manifest or Manifest()

    # ---- open / load / save ----------------------------------------------------
    @staticmethod
    def exists(directory) -> bool:
        d = Path(directory)
        return all((d / f).is_file() for f in (INDEX_FILE, CHUNKS_FILE, MANIFEST_FILE))

    @classmethod
    def open(cls, directory=DEFAULT_LIBRARY_DIR) -> "Library":
        """Load the saved library, or start an empty one if there is none yet."""
        return cls.load(directory) if cls.exists(directory) else cls(directory)

    @classmethod
    def load(cls, directory=DEFAULT_LIBRARY_DIR) -> "Library":
        d = Path(directory)
        if not cls.exists(d):
            raise LibraryError(f"No saved library in {d}. Ingest some PDFs first.")
        try:
            manifest = Manifest.from_dict(json.loads((d / MANIFEST_FILE).read_text(encoding="utf-8")))
            chunks = json.loads((d / CHUNKS_FILE).read_text(encoding="utf-8"))
            index = faiss.read_index(str(d / INDEX_FILE))
        except Exception:
            raise LibraryError(f"The saved library in {d} is damaged. Delete the folder and ingest again.") from None

        per_doc: dict[str, int] = {}
        for row in chunks:
            per_doc[row.get("doc_id")] = per_doc.get(row.get("doc_id"), 0) + 1
        expected = {doc_id: info["chunks"] for doc_id, info in manifest.documents.items()}
        if index.ntotal != len(chunks) or per_doc != expected or (chunks and index.d != manifest.dim):
            raise LibraryError(f"The saved library files in {d} do not match each other. Delete the folder and ingest again.")
        logger.info("Loaded library: %d documents, %d chunks (no embedding calls)", len(manifest), len(chunks))
        return cls(d, index, chunks, manifest)

    def save(self) -> Path:
        d = self.directory
        d.mkdir(parents=True, exist_ok=True)
        index = self.index if self.index is not None else faiss.IndexFlatIP(self.manifest.dim or 1)
        _write_atomic(d / INDEX_FILE, lambda tmp: faiss.write_index(index, tmp))
        _write_atomic(d / CHUNKS_FILE, lambda tmp: Path(tmp).write_text(json.dumps(self.chunks), encoding="utf-8"))
        _write_atomic(d / MANIFEST_FILE, lambda tmp: Path(tmp).write_text(json.dumps(self.manifest.to_dict(), indent=2), encoding="utf-8"))
        return d

    # ---- contents --------------------------------------------------------------
    @property
    def dim(self) -> Optional[int]:
        return self.manifest.dim

    def __len__(self) -> int:
        return len(self.chunks)

    @property
    def documents(self) -> dict:
        return self.manifest.documents

    def add_document(self, doc_id: str, document_name: str, sha256: str, embedded_chunks: Sequence[dict], pages: int) -> int:
        """Add one document's embedded chunks (Story 3 output + document metadata)."""
        if doc_id in self.manifest:
            raise LibraryError(f"Document {doc_id} is already in the library")
        if not embedded_chunks:
            raise LibraryError("No chunks to add")
        for c in embedded_chunks:
            missing = [k for k in ("chunk_id", "page_number", "text", "embedding") if k not in c]
            if missing:
                raise LibraryError(f"Chunk is missing {missing} (expected Story 3 output)")
        sizes = {len(c["embedding"]) for c in embedded_chunks}
        if len(sizes) != 1:
            raise LibraryError("Embeddings in one document have different sizes")
        dim = sizes.pop()
        if self.manifest.dim not in (None, dim) and self.chunks:
            raise LibraryError(
                f"{document_name} has {dim}-dimension embeddings but the library uses {self.manifest.dim}. "
                "Use the same embedding settings, or delete the library and ingest again."
            )

        matrix = _matrix([c["embedding"] for c in embedded_chunks])
        if self.index is None or not self.chunks:
            self.index = faiss.IndexFlatIP(dim)
        self.index.add(matrix)
        self.manifest.dim = dim
        for c in embedded_chunks:
            self.chunks.append({
                "chunk_id": c["chunk_id"], "doc_id": doc_id, "document_name": document_name,
                "page_number": int(c["page_number"]), "text": c["text"],
            })
        self.manifest.add(doc_id, document_name, sha256, pages, len(embedded_chunks))
        return len(embedded_chunks)

    def remove_document(self, doc_id: str) -> int:
        """Drop a document's chunks (used when a PDF with the same name is updated)."""
        keep = [i for i, c in enumerate(self.chunks) if c["doc_id"] != doc_id]
        removed = len(self.chunks) - len(keep)
        if removed:
            vectors = self.index.reconstruct_n(0, self.index.ntotal)[keep] if keep else None
            self.index = faiss.IndexFlatIP(self.index.d)
            if vectors is not None:
                self.index.add(np.ascontiguousarray(vectors))
            self.chunks = [self.chunks[i] for i in keep]
        self.manifest.remove(doc_id)
        return removed

    # ---- search (same contract as Story 4 VectorStore.search) -------------------
    def search(self, vector: Sequence[float], k: int = 3) -> list[tuple[dict, float]]:
        if not self.chunks:
            return []
        if k < 1:
            raise LibraryError("k must be at least 1")
        query = _matrix(vector)
        if query.shape[1] != self.index.d:
            raise LibraryError(f"Query has {query.shape[1]} dimensions but the library has {self.index.d}")
        scores, ids = self.index.search(query, len(self.chunks))
        hits = sorted(((float(s), int(i)) for s, i in zip(scores[0], ids[0]) if i != -1),
                      key=lambda h: (-round(h[0], 6), h[1]))
        return [(self.chunks[i], max(-1.0, min(1.0, s))) for s, i in hits[:k]]
