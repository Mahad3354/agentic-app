"""Subtasks 1 + 2 - config, schema, similarity pre-check and the Gemini verification call."""

from types import SimpleNamespace

import pytest

from fakes_grounding import GROUNDED_ANSWER, NOT_GROUNDED_ANSWER, PARTIAL_ANSWER, REFUSAL, ScriptedGemini, verdict
from grounding_check import (
    GROUNDED,
    NOT_CHECKED,
    NOT_GROUNDED,
    PARTIAL,
    GroundingConfig,
    GroundingConfigError,
    GroundingResult,
    HallucinationChecker,
    gemini_json_generator,
    lexical_check,
)
from grounding_check.verifier import ANSWER_SCHEMA, ANSWER_SYSTEM_PROMPT


# --- config + schema --------------------------------------------------------------------------
def test_config_defaults_and_env():
    assert GroundingConfig.from_env({}) == GroundingConfig(enabled=True, gemini_mode="uncertain", quiz_mode="drop")
    c = GroundingConfig.from_env({"GROUNDING_CHECK": "OFF", "GROUNDING_GEMINI": "always", "QUIZ_VERIFY": "flag"})
    assert (c.enabled, c.gemini_mode, c.quiz_mode) == (False, "always", "flag")


@pytest.mark.parametrize("env", [{"GROUNDING_CHECK": "maybe"}, {"GROUNDING_GEMINI": "sometimes"}, {"QUIZ_VERIFY": "x"}])
def test_bad_config_is_a_readable_error(env):
    with pytest.raises(GroundingConfigError, match="must be one of"):
        GroundingConfig.from_env(env)


def test_config_read_from_dotenv(tmp_path, monkeypatch):
    pytest.importorskip("dotenv")
    monkeypatch.delenv("GROUNDING_CHECK", raising=False)
    (tmp_path / ".env").write_text("GROUNDING_CHECK=off\n")
    monkeypatch.chdir(tmp_path)
    assert GroundingConfig.from_env().enabled is False


def test_result_schema():
    d = GroundingResult(PARTIAL, 0.5, [{"document_name": "A.pdf", "page_number": 2}], ["x"], "r").to_dict()
    assert set(d) == {"status", "score", "cited_pages", "unsupported", "reason", "method", "gemini_calls", "grounded"}
    assert d["grounded"] is False
    assert GroundingResult(GROUNDED).grounded is True and GroundingResult(NOT_CHECKED).grounded is None


# --- similarity pre-check ---------------------------------------------------------------------
def test_lexical_grounded_partial_not_grounded(g_chunks):
    assert lexical_check(GROUNDED_ANSWER, g_chunks).status == GROUNDED
    assert lexical_check(PARTIAL_ANSWER, g_chunks).status == PARTIAL
    assert lexical_check(NOT_GROUNDED_ANSWER, g_chunks).status == NOT_GROUNDED


def test_lexical_ignores_citations_bullets_and_short_lines(g_chunks):
    r = lexical_check("- A stack is a last-in first-out structure [Data Structures.pdf, p.1]\n- Yes.", g_chunks)
    assert r.status == GROUNDED and len(r.matches) == 1 and r.matches[0].chunk["page_number"] == 1


def test_lexical_clear_cut_flags(g_chunks):
    assert lexical_check(GROUNDED_ANSWER, g_chunks).clear_cut
    assert lexical_check(NOT_GROUNDED_ANSWER, g_chunks).clear_cut
    assert not lexical_check(PARTIAL_ANSWER, g_chunks).clear_cut


def test_refusal_and_empty_answers(g_chunks):
    assert lexical_check(REFUSAL, g_chunks).status == NOT_CHECKED
    assert lexical_check("OK.", g_chunks).status == NOT_CHECKED


# --- Gemini verification (max 1 call) ---------------------------------------------------------
def test_uncertain_mode_calls_gemini_once_with_labelled_passages(g_chunks):
    gemini = ScriptedGemini(verdict("partially_grounded", ["S1"], ["history claim"]))
    HallucinationChecker(gemini, GroundingConfig()).check_answer(PARTIAL_ANSWER, g_chunks)
    call = gemini.calls[0]
    assert len(gemini.calls) == 1 and call["system"] == ANSWER_SYSTEM_PROMPT and call["schema"] == ANSWER_SCHEMA
    assert "[S1] Computer Networks.pdf, page 1" in call["prompt"] and PARTIAL_ANSWER in call["prompt"]


def test_always_mode_calls_even_when_clear_cut(g_chunks):
    gemini = ScriptedGemini(verdict("grounded", ["S1"]))
    r = HallucinationChecker(gemini, GroundingConfig(gemini_mode="always")).check_answer(GROUNDED_ANSWER, g_chunks)
    assert r.gemini_calls == 1 and r.method == "lexical+gemini" and r.status == GROUNDED


def test_off_mode_never_calls_gemini(g_chunks):
    gemini = ScriptedGemini()
    r = HallucinationChecker(gemini, GroundingConfig(gemini_mode="off")).check_answer(PARTIAL_ANSWER, g_chunks)
    assert r.status == PARTIAL and r.method == "lexical" and gemini.calls == []


def test_gemini_supporting_sources_become_cited_pages_and_bad_labels_are_ignored(g_chunks):
    gemini = ScriptedGemini(verdict("grounded", ["S2", "S9"]))
    r = HallucinationChecker(gemini, GroundingConfig(gemini_mode="always")).check_answer(
        "UDP is connectionless and does not guarantee delivery or order.", g_chunks)
    assert r.cited_pages == [{"document_name": "Computer Networks.pdf", "page_number": 2}]


def test_gemini_grounded_with_almost_no_matching_words_is_downgraded(g_chunks):
    gemini = ScriptedGemini(verdict("grounded", ["S1"]))
    r = HallucinationChecker(gemini, GroundingConfig(gemini_mode="always")).check_answer(NOT_GROUNDED_ANSWER, g_chunks)
    assert r.status == PARTIAL and "Few of the answer's words" in r.reason


@pytest.mark.parametrize("reply", ["not json", '{"verdict": "maybe"}', RuntimeError("429 rate limit")])
def test_gemini_failure_falls_back_to_the_similarity_result(g_chunks, reply):
    gemini = ScriptedGemini(reply)
    r = HallucinationChecker(gemini, GroundingConfig()).check_answer(PARTIAL_ANSWER, g_chunks)
    assert r.status == PARTIAL and r.gemini_calls == 1 and "similarity check only" in r.reason


def test_no_chunks_means_not_grounded(g_checker):
    assert g_checker.check_answer(GROUNDED_ANSWER, []).status == NOT_GROUNDED


def test_check_returns_a_dict_for_the_orchestrator(g_checker, g_chunks):
    d = g_checker.check(GROUNDED_ANSWER, g_chunks)
    assert d["status"] == GROUNDED and d["grounded"] is True


# --- the real Gemini call, HTTP layer faked --------------------------------------------------
class FakeSdk:
    def __init__(self):
        self.requests = []
        self.models = SimpleNamespace(generate_content=self._generate)

    def _generate(self, model, contents, config=None):
        self.requests.append({"model": model, "contents": contents, "config": config})
        return SimpleNamespace(text=verdict("grounded"))


def test_gemini_json_generator_config():
    sdk = FakeSdk()
    settings = SimpleNamespace(api_key="AIzaSyTESTONLY0000000000000000000abcd", generation_model="gemini-3.5-flash-lite",
                               timeout_seconds=30)
    assert gemini_json_generator(settings, sdk_client=sdk)("sys", "prompt", ANSWER_SCHEMA) == verdict("grounded")
    cfg = sdk.requests[0]["config"]
    assert cfg.response_mime_type == "application/json" and cfg.temperature == 0.0
    assert cfg.system_instruction == "sys" and cfg.automatic_function_calling.disable is True
    assert (getattr(cfg, "response_json_schema", None) or cfg.response_schema) is not None
