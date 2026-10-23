"""Shared fixtures (helpers live in fakes.py)."""

from types import SimpleNamespace

import pytest

from fakes import FAKE_KEY, story2_chunks
from gemini_embeddings.config import Settings


@pytest.fixture
def settings(tmp_path):
    return Settings(api_key=FAKE_KEY, cache_path=str(tmp_path / ".cache" / "embeddings.json"))


@pytest.fixture
def chunks_20_pages():
    return story2_chunks(20, 3)  # 60 chunks = a full 20-page document


@pytest.fixture
def no_sleep():
    """Records requested sleeps instead of waiting, so retry tests run instantly."""
    delays = []
    return SimpleNamespace(delays=delays, sleep=delays.append)
