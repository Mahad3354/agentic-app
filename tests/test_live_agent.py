"""Optional live test: real Gemini query embedding against your saved library, <= 3 s.

Needs a library built with `python -m multi_ingest ingest ...`, a key in .env, and an opt-in:
    RUN_LIVE_TESTS=1 python -m pytest -m live -v
"""

import os

import pytest

pytestmark = [
    pytest.mark.live,
    pytest.mark.skipif(os.getenv("RUN_LIVE_TESTS") != "1", reason="set RUN_LIVE_TESTS=1 to call the real API"),
]


def test_live_retrieval_under_3_seconds():
    pytest.importorskip("multi_ingest")
    from retriever_agent import RetrieverAgent

    agent = RetrieverAgent.from_library()
    first_doc = next(iter(agent.library.documents.values()))["document_name"]
    result = agent.retrieve("What is the main topic of this course?", doc_filter=first_doc)
    print(f"\nfound={result.found} best={result.best_score} {result.total_ms:.0f} ms")
    assert result.total_ms <= 3000
    assert all(c["document_name"] == first_doc for c in result.chunks)
