"""SCRUM-85 - repeated summaries / quizzes / embeddings come from the cache (no API call)."""

from types import SimpleNamespace

from fakes_resilience import FakeSdk, text
from resilience import ResponseCache


def test_same_prompt_twice_is_one_api_call(r_make):
    sdk = FakeSdk(text("summary of chapter 1"))
    g = r_make(sdk)
    assert g.generate_text("Summarize chapter 1") == g.generate_text("Summarize chapter 1") == "summary of chapter 1"
    assert len(sdk.calls) == 1 and g.stats["cache_hits"] == 1


def test_different_parameters_are_different_entries(r_make):
    sdk = FakeSdk(text("a"), text("b"), text("c"))
    g = r_make(sdk)
    g.generate_text("p")
    g.generate_text("p", temperature=0.9)
    g.generate_text("p", system="other")
    assert len(sdk.calls) == 3


def test_quiz_json_is_cached_and_survives_a_restart(r_make):
    schema = {"type": "object", "properties": {"questions": {"type": "array"}}}
    sdk = FakeSdk(text('{"questions": []}'))
    assert r_make(sdk).generate_json("sys", "quiz on TCP", schema) == '{"questions": []}'
    assert r_make(FakeSdk()).generate_json("sys", "quiz on TCP", schema) == '{"questions": []}'  # new wrapper, same disk
    assert len(sdk.calls) == 1


def test_embeddings_cached_per_text(r_make):
    sdk = FakeSdk()
    g = r_make(sdk)
    g.embed(["chunk one", "chunk two"])
    g.embed(["chunk two", "chunk three"])
    assert sdk.embed_calls == [["chunk one", "chunk two"], ["chunk three"]]


def test_cache_can_be_turned_off(r_make):
    sdk = FakeSdk(text("x"), text("y"))
    g = r_make(sdk, cache=False)
    assert g.generate_text("p") == "x" and g.generate_text("p") == "y" and len(sdk.calls) == 2


def test_errors_and_empty_answers_are_never_cached(tmp_path):
    cache = ResponseCache(tmp_path)
    cache.set("text-abc", "")
    assert cache.get("text-abc") is None
    assert ResponseCache.make_key("text", "m", a=1) != ResponseCache.make_key("text", "m", a=2)


def test_works_as_sdk_client_for_earlier_stories(r_make):
    """gemini_generator(settings, sdk_client=wrapper) uses client.models.generate_content(...)."""
    sdk = FakeSdk(text("answer [Page 1]"))
    g = r_make(sdk)
    response = g.models.generate_content(model="gemini-3.5-flash-lite", contents="q", config=None)
    assert response.text == "answer [Page 1]"
    again = g.models.generate_content(model="gemini-3.5-flash-lite", contents="q", config=None)
    assert again.text == "answer [Page 1]" and len(sdk.calls) == 1
    emb = g.models.embed_content(model="gemini-embedding-001", contents=["t"], config=None)
    assert isinstance(emb.embeddings[0], SimpleNamespace) and emb.embeddings[0].values
