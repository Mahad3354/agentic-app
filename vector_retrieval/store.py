"""SUBTASK 1 - Local vector index (FAISS) with save / load to disk.

Input: Story 3 output, one dict per chunk:
    {"chunk_id": str, "page_number": int, "text": str, "embedding": [float, ...]}

On disk (default data/vector_store/<doc_id>/, git-ignored):
    index.faiss   FAISS IndexFlatIP of L2-normalised vectors (inner product = cosine)
    chunks.json   chunk_id, page_number, text for each row, in index order
    meta.json     format version, dimensions, chunk count, embedding model

load_or_build() loads the saved index if it exists, so a restart needs ZERO
embedding calls for the document; only a missing index triggers a build.
"""

from __future__ import annotations

import json
import logging
import os
import tempfile
from pathlib import Path
from typing import Callable, Optional, Sequence, Union

import faiss
import numpy as np

logger = logging.getLogger("vector_retrieval")

DEFAULT_INDEX_ROOT = "data/vector_store"
INDEX_FILE, CHUNKS_FILE, META_FILE = "index.faiss", "chunks.json", "meta.json"
FORMAT_VERSION = 1

PathLike = Union[str, "os.PathLike[str]"]


class VectorStoreError(Exception):
    """Index could not be built / saved / loaded. `str(exc)` is user-readable."""


def _as_matrix(vectors: Sequence[Sequence[float]]) -> np.ndarray:
    matrix = np.asarray(vectors, dtype="float32")
    if matrix.ndim == 1:
        matrix = matrix.reshape(1, -1)
    if not np.all(np.isfinite(matrix)):
        raise VectorStoreError("Embedding contains NaN or infinite values")
    norms = np.linalg.norm(matrix, axis=1)
    if np.any(norms == 0):
        raise VectorStoreError("Embedding is all zeros")
    faiss.normalize_L2(matrix)  # in place; makes inner product == cosine similarity
    return matrix


def _write_atomic(path: Path, write: Callable[[str], None]) -> None:
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}-", suffix=".tmp")
    os.close(fd)
    try:
        write(tmp)
        os.replace(tmp, path)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise


class VectorStore:
    def __init__(self, index: "faiss.Index", chunks: list[dict], meta: dict):
        self.index, self.chunks, self.meta = index, chunks, meta

    # ---- build -------------------------------------------------------------
    @classmethod
    def build(cls, embedded_chunks: Sequence[dict], model: Optional[str] = None) -> "VectorStore":
        chunks = list(embedded_chunks)
        if not chunks:
            raise VectorStoreError("No chunks to index. The document has no text.")
        seen: set = set()
        for i, c in enumerate(chunks):
            for key in ("chunk_id", "page_number", "text", "embedding"):
                if key not in c:
                    raise VectorStoreError(f"Chunk #{i} is missing '{key}' (expected Story 3 output)")
            if c["chunk_id"] in seen:
                raise VectorStoreError(f"Duplicate chunk_id {c['chunk_id']!r}")
            seen.add(c["chunk_id"])
        dims = {len(c["embedding"]) for c in chunks}
        if len(dims) != 1 or 0 in dims:
            raise VectorStoreError(f"All embeddings must have the same size, got sizes {sorted(dims)}")

        matrix = _as_matrix([c["embedding"] for c in chunks])
        index = faiss.IndexFlatIP(matrix.shape[1])  # exact search; tiny index -> microseconds
        index.add(matrix)
        rows = [{"chunk_id": c["chunk_id"], "page_number": int(c["page_number"]), "text": c["text"]} for c in chunks]
        meta = {"version": FORMAT_VERSION, "dim": int(matrix.shape[1]), "count": len(rows), "model": model}
        logger.info("Built index: %d chunks, %d dims", len(rows), matrix.shape[1])
        return cls(index, rows, meta)

    # ---- properties ----------------------------------------------------------
    @property
    def dim(self) -> int:
        return self.index.d

    def __len__(self) -> int:
        return self.index.ntotal

    # ---- disk --------------------------------------------------------------
    @staticmethod
    def exists(directory: PathLike) -> bool:
        d = Path(directory)
        return all((d / name).is_file() for name in (INDEX_FILE, CHUNKS_FILE, META_FILE))

    def save(self, directory: PathLike) -> Path:
        d = Path(directory)
        d.mkdir(parents=True, exist_ok=True)
        _write_atomic(d / INDEX_FILE, lambda tmp: faiss.write_index(self.index, tmp))
        _write_atomic(d / CHUNKS_FILE, lambda tmp: Path(tmp).write_text(json.dumps(self.chunks), encoding="utf-8"))
        _write_atomic(d / META_FILE, lambda tmp: Path(tmp).write_text(json.dumps(self.meta, indent=2), encoding="utf-8"))
        logger.info("Saved index (%d chunks) to %s", len(self), d)
        return d

    @classmethod
    def load(cls, directory: PathLike) -> "VectorStore":
        d = Path(directory)
        if not cls.exists(d):
            raise VectorStoreError(f"No saved index in {d}. Build it first.")
        try:
            meta = json.loads((d / META_FILE).read_text(encoding="utf-8"))
            chunks = json.loads((d / CHUNKS_FILE).read_text(encoding="utf-8"))
            index = faiss.read_index(str(d / INDEX_FILE))
        except Exception:
            raise VectorStoreError(f"Saved index in {d} is damaged. Delete the folder and rebuild.") from None
        if meta.get("version") != FORMAT_VERSION:
            raise VectorStoreError(f"Saved index in {d} has an unknown format. Rebuild it.")
        if not (index.ntotal == len(chunks) == meta.get("count")) or index.d != meta.get("dim"):
            raise VectorStoreError(f"Saved index files in {d} do not match each other. Rebuild it.")
        logger.info("Loaded index (%d chunks) from %s - no embedding calls", index.ntotal, d)
        return cls(index, chunks, meta)

    # ---- search ------------------------------------------------------------
    def search(self, vector: Sequence[float], k: int = 3) -> list[tuple[dict, float]]:
        """Top-k (chunk, cosine similarity), best first.

        Ties are broken by index order (earlier chunk first), so results are
        deterministic. An index smaller than k simply returns fewer results.
        """
        if k < 1:
            raise VectorStoreError("k must be at least 1")
        query = _as_matrix(vector)
        if query.shape[1] != self.dim:
            raise VectorStoreError(
                f"Query has {query.shape[1]} dimensions but the index has {self.dim}. "
                "Use the same embedding model/size, or rebuild the index."
            )
        n = len(self)
        if n == 0:
            return []
        # Score every row of a single-document index (cheap) so tie-breaks are exact.
        fetch = n if n <= 10_000 else min(n, k * 10)
        scores, ids = self.index.search(query, fetch)
        hits = [(float(s), int(i)) for s, i in zip(scores[0], ids[0]) if i != -1]
        hits.sort(key=lambda h: (-round(h[0], 6), h[1]))
        return [(self.chunks[i], max(-1.0, min(1.0, s))) for s, i in hits[:k]]


def index_dir(doc_id: str, root: PathLike = DEFAULT_INDEX_ROOT) -> Path:
    """Each document gets its own folder, so one document never overwrites another."""
    return Path(root) / doc_id


def load_or_build(
    directory: PathLike,
    build_chunks: Callable[[], Sequence[dict]],
    model: Optional[str] = None,
) -> tuple[VectorStore, bool]:
    """Load the saved index, or call build_chunks() (which embeds) and save it.

    Returns (store, built) where built is False when it came from disk.
    """
    if VectorStore.exists(directory):
        return VectorStore.load(directory), False
    store = VectorStore.build(build_chunks(), model=model)
    store.save(directory)
    return store, True

