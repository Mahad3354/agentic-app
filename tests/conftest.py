"""Shared fixtures: all test text is generated in code (no data files in git)."""

import pytest

from chunking_helpers import make_text


@pytest.fixture
def normal_text():
    return make_text(1800, seed=1)  # story: ~1500-2000 chars


@pytest.fixture
def short_text():
    return make_text(300, seed=2)  # story: < 500 chars


@pytest.fixture
def long_text():
    return make_text(12000, seed=3)  # story: multi-thousand chars
