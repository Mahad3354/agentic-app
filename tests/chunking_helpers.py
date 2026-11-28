"""Text generator shared by the chunking tests (kept out of conftest.py so it can be imported)."""

import random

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
