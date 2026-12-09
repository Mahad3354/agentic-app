"""Subtask 4 - the acceptance scenarios with mocked Gemini:
grounded, partially grounded, not grounded, unrelated question, and the check turned off."""

from fakes_grounding import (
    GROUNDED_ANSWER,
    NOT_GROUNDED_ANSWER,
    PARTIAL_ANSWER,
    REFUSAL,
    ScriptedGemini,
    verdict,
)
from grounding_check import (
    GROUNDED,
    NOT_CHECKED,
    NOT_GROUNDED,
    PARTIAL,
    GroundingConfig,
    HallucinationChecker,
    present_answer,
)


def test_1_grounded_answer(g_checker, g_gemini, g_chunks):
    r = g_checker.check_answer(GROUNDED_ANSWER, g_chunks)
    assert r.status == GROUNDED and r.score == 1.0 and r.unsupported == []
    assert r.cited_pages == [{"document_name": "Computer Networks.pdf", "page_number": 1}]
    assert r.gemini_calls == 0 and g_gemini.calls == []  # clear-cut: the word check was enough


def test_2_partially_grounded_answer(g_chunks):
    gemini = ScriptedGemini(verdict("partially_grounded", ["S1"], ["TCP was invented by Vint Cerf ... in 1974"],
                                    "The handshake is on page 1; the history is not in the passages."))
    r = HallucinationChecker(gemini, GroundingConfig()).check_answer(PARTIAL_ANSWER, g_chunks)
    assert r.status == PARTIAL and r.gemini_calls == 1 and len(gemini.calls) == 1
    assert r.cited_pages == [{"document_name": "Computer Networks.pdf", "page_number": 1}]
    assert r.unsupported == ["TCP was invented by Vint Cerf ... in 1974"]
    assert "Not supported:" in present_answer(PARTIAL_ANSWER, r)


def test_3_not_grounded_answer_is_not_presented_as_fact(g_checker, g_chunks):
    r = g_checker.check_answer(NOT_GROUNDED_ANSWER, g_chunks)
    assert r.status == NOT_GROUNDED and r.cited_pages == [] and r.unsupported == [NOT_GROUNDED_ANSWER]
    shown = present_answer(NOT_GROUNDED_ANSWER, r)
    assert shown.startswith("❌ Not grounded: this answer is NOT supported by your documents.")
    assert "> Quantum routers" in shown  # quoted as unverified, not stated as fact


def test_4a_unrelated_question_honest_refusal_is_not_flagged(g_checker, g_gemini, g_chunks):
    r = g_checker.check_answer(REFUSAL, g_chunks)
    assert r.status == NOT_CHECKED and "not in your documents" in r.reason
    assert g_gemini.calls == [] and present_answer(REFUSAL, r) == REFUSAL


def test_4b_unrelated_question_invented_answer_is_not_grounded(g_chunks):
    gemini = ScriptedGemini(verdict("not_grounded", [], ["Lahore biryani uses basmati rice"], "Unrelated to the passages."))
    answer = "The best biryani in Lahore uses aged basmati rice, saffron and slow-cooked mutton."
    r = HallucinationChecker(gemini, GroundingConfig(gemini_mode="always")).check_answer(answer, g_chunks)
    assert r.status == NOT_GROUNDED and r.gemini_calls == 1


def test_5_check_can_be_turned_off_to_save_quota(g_gemini, g_chunks):
    config = GroundingConfig.from_env({"GROUNDING_CHECK": "off"})
    r = HallucinationChecker(g_gemini, config).check_answer(NOT_GROUNDED_ANSWER, g_chunks)
    assert r.status == NOT_CHECKED and r.method == "disabled" and r.gemini_calls == 0 and g_gemini.calls == []
    assert present_answer(NOT_GROUNDED_ANSWER, r) == NOT_GROUNDED_ANSWER  # shown, but marked "Not checked"


def test_never_more_than_one_gemini_call_per_answer(g_chunks):
    gemini = ScriptedGemini(*[verdict("grounded", ["S1"])] * 5)
    checker = HallucinationChecker(gemini, GroundingConfig(gemini_mode="always"))
    for answer in (GROUNDED_ANSWER, PARTIAL_ANSWER, NOT_GROUNDED_ANSWER):
        before = len(gemini.calls)
        assert checker.check_answer(answer, g_chunks).gemini_calls <= 1
        assert len(gemini.calls) - before <= 1
