"""Optional live test against the real Gemini API (uses a tiny bit of quota).

Skipped unless you opt in:   RUN_LIVE_TESTS=1 python -m pytest -m live -v
"""

import os

import pytest

from gemini_embeddings import GeminiClient, load_settings

pytestmark = [
    pytest.mark.live,
    pytest.mark.skipif(os.getenv("RUN_LIVE_TESTS") != "1", reason="set RUN_LIVE_TESTS=1 to call the real API"),
]


def test_real_embedding_has_expected_dimensions():
    settings = load_settings()
    vectors = GeminiClient(settings).embed(["What is a binary search tree?", "Define recursion."])
    assert len(vectors) == 2
    assert all(len(v) == settings.embedding_dim for v in vectors)
