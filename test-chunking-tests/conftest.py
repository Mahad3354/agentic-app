"""Shared fixtures: all test text is generated in code (no data files in git)."""

import random

import pytest

WORDS = (
    "retrieval augmented generation splits course documents into passages so "
    "semantic search returns focused relevant context for each student question "
    "about data structures algorithms and software engineering practices"
).split()


def make_text(n_chars: int, seed: int = 0) -> str:
    """Realistic word text of about n_chars characters (never ends mid-word)."""
    rng = random.Random(seed)
    words = []
    while len(" ".join(words)) < n_chars:
        words.append(rng.choice(WORDS))
    text = " ".join(words)
    cut = text.rfind(" ", 0, n_chars + 1)
    return text[: cut if cut > 0 else n_chars]


@pytest.fixture
def normal_text():
    return make_text(1800, seed=1)  # story: ~1500-2000 chars


@pytest.fixture
def short_text():
    return make_text(300, seed=2)  # story: < 500 chars


@pytest.fixture
def long_text():
    return make_text(12000, seed=3)  # story: multi-thousand chars
