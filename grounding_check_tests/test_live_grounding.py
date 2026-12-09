"""Optional live test: one real Gemini verification call (needs a key; RUN_LIVE_TESTS=1)."""

import os

import pytest

from fakes_grounding import CHUNKS, GROUNDED_ANSWER, NOT_GROUNDED_ANSWER

pytestmark = [
    pytest.mark.live,
    pytest.mark.skipif(os.getenv("RUN_LIVE_TESTS") != "1", reason="set RUN_LIVE_TESTS=1 to call the real API"),
]


def test_live_verification():
    pytest.importorskip("gemini_embeddings")
    from grounding_check import GROUNDED, NOT_GROUNDED, GroundingConfig, checker_from_settings

    checker = checker_from_settings(config=GroundingConfig(gemini_mode="always"))
    good = checker.check_answer(GROUNDED_ANSWER, CHUNKS)
    bad = checker.check_answer(NOT_GROUNDED_ANSWER, CHUNKS)
    print(f"\n{good.status} / {bad.status}")
    assert good.status == GROUNDED and bad.status == NOT_GROUNDED
    assert good.gemini_calls == bad.gemini_calls == 1
