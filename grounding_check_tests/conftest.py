"""Shared fixtures (helpers live in fakes_grounding.py). No fixture calls the Gemini API."""

import pytest

from fakes_grounding import CHUNKS, ScriptedGemini
from grounding_check import GroundingConfig, HallucinationChecker


@pytest.fixture
def g_chunks():
    return [dict(c) for c in CHUNKS]


@pytest.fixture
def g_gemini():
    return ScriptedGemini()


@pytest.fixture
def g_checker(g_gemini):
    return HallucinationChecker(g_gemini, GroundingConfig())  # defaults: on, Gemini when uncertain, drop bad quiz questions
