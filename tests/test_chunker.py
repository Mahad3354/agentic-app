"""Subtask 1 tests - windowing and overlap (pure string tests)."""

import pytest

from chunking_helpers import make_text
from text_chunking.chunker import (
    MAX_CHARS,
    MIN_CHARS,
    OVERLAP,
    OVERLAP_SLACK,
    find_cut,
    find_next_start,
    split_text,
)


def shared_overlap(prev: str, nxt: str) -> int:
    for k in range(min(len(prev), len(nxt)), 0, -1):
        if prev.endswith(nxt[:k]):
            return k
    return 0


def test_every_piece_is_500_to_1000_chars_for_many_lengths():
    for n in range(MAX_CHARS + 1, 8000, 37):
        for piece in split_text(make_text(n, seed=n)):
            assert MIN_CHARS <= len(piece) <= MAX_CHARS, n


def test_adjacent_pieces_overlap_by_about_100_chars(long_text):
    pieces = split_text(long_text)
    for prev, nxt in zip(pieces, pieces[1:]):
        k = shared_overlap(prev, nxt)
        assert OVERLAP - OVERLAP_SLACK <= k <= OVERLAP + OVERLAP_SLACK + 5, k


def test_words_are_never_sliced(long_text):
    vocab = set(long_text.split())
    for piece in split_text(long_text):
        assert piece.split()[0] in vocab and piece.split()[-1] in vocab


def test_no_text_is_lost(long_text):
    pieces = split_text(long_text)
    assert long_text.startswith(pieces[0]) and long_text.endswith(pieces[-1])


def test_text_up_to_max_is_one_piece():
    text = make_text(MAX_CHARS)
    assert split_text(text) == [text]


def test_blank_text_gives_no_pieces():
    for blank in ("", "   ", "\n\t", None):
        assert split_text(blank) == []


def test_text_without_spaces_falls_back_to_hard_cut():
    pieces = split_text("x" * 2500)
    assert len(pieces) >= 3 and all(len(p) <= MAX_CHARS for p in pieces)


@pytest.mark.parametrize("kwargs", [
    {"min_chars": 100, "max_chars": 50},
    {"min_chars": 100, "overlap": 100},
    {"overlap": -1},
])
def test_invalid_settings_raise(kwargs):
    with pytest.raises(ValueError):
        split_text("abc", **kwargs)


def test_find_cut_prefers_whitespace():
    assert find_cut("aaaa bbbb cccc", 0, 12, 2) == 9  # space before "cccc"
    assert find_cut("x" * 20, 0, 10, 5) == 10  # no space -> hard cut


def test_find_next_start_lands_on_word_start():
    text = "alpha beta gamma delta"
    # raw start (22 - 8 = 14) is inside "gamma" -> moved back to its first letter
    assert text[find_next_start(text, len(text), 8):] == "gamma delta"
