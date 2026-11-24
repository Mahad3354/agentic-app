"""Shared fixtures (helpers live in fakes_retrieval.py). No fixture calls the Gemini API."""

import pytest

from fakes_retrieval import KeywordEmbedder, story3_chunks
from vector_retrieval.store import VectorStore


@pytest.fixture
def embedder():
    return KeywordEmbedder()


@pytest.fixture
def embedded_chunks(embedder):
    chunks = story3_chunks(embedder)
    embedder.calls.clear()  # tests count only the calls they make themselves
    return chunks


@pytest.fixture
def store(embedded_chunks):
    return VectorStore.build(embedded_chunks, model="mock-keyword-embedder")


@pytest.fixture
def index_path(tmp_path):
    return tmp_path / "data" / "vector_store" / "course"
