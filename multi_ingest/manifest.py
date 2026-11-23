"""SUBTASK 2a - Document manifest: which PDFs are already in the library.

Each document is identified by the SHA-256 of its file bytes, so:
  - the same PDF uploaded again (even renamed or from another folder) is a cache hit
  - an edited PDF has a new hash, so it is ingested again (replacing the old version
    when it has the same file name)

manifest.json (inside the library folder):
    {"version": 1, "dim": 768,
     "documents": {"<doc_id>": {"document_name", "sha256", "pages", "chunks", "ingested_at"}}}
"""

from __future__ import annotations

import hashlib
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

MANIFEST_VERSION = 1


def file_sha256(path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def slug(name: str) -> str:
    """'Lecture 1 (Intro).pdf' -> 'lecture-1-intro'."""
    return re.sub(r"[^a-z0-9]+", "-", Path(name).stem.lower()).strip("-") or "doc"


def make_doc_id(document_name: str, sha256: str) -> str:
    """Readable and unique: two different files called 'notes.pdf' get different IDs."""
    return f"{slug(document_name)}-{sha256[:8]}"


class Manifest:
    def __init__(self, documents: Optional[dict] = None, dim: Optional[int] = None):
        self.documents: dict[str, dict] = documents or {}
        self.dim = dim

    # ---- lookups -------------------------------------------------------------
    def find_by_hash(self, sha256: str) -> Optional[str]:
        return next((d for d, info in self.documents.items() if info["sha256"] == sha256), None)

    def find_by_name(self, document_name: str) -> Optional[str]:
        return next((d for d, info in self.documents.items() if info["document_name"] == document_name), None)

    def __contains__(self, doc_id: str) -> bool:
        return doc_id in self.documents

    def __len__(self) -> int:
        return len(self.documents)

    # ---- changes ---------------------------------------------------------------
    def add(self, doc_id: str, document_name: str, sha256: str, pages: int, chunks: int) -> dict:
        info = {
            "document_name": document_name,
            "sha256": sha256,
            "pages": pages,
            "chunks": chunks,
            "ingested_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        }
        self.documents[doc_id] = info
        return info

    def remove(self, doc_id: str) -> None:
        self.documents.pop(doc_id, None)

    # ---- serialisation ---------------------------------------------------------
    def to_dict(self) -> dict:
        return {"version": MANIFEST_VERSION, "dim": self.dim, "documents": self.documents}

    @classmethod
    def from_dict(cls, data: dict) -> "Manifest":
        if not isinstance(data, dict) or data.get("version") != MANIFEST_VERSION:
            raise ValueError("unknown manifest format")
        documents = data.get("documents")
        if not isinstance(documents, dict):
            raise ValueError("manifest has no documents table")
        return cls(documents, data.get("dim"))
