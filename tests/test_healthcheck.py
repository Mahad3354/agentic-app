"""Subtask 1 tests - healthcheck prints PASS / FAIL and never the key."""

import pytest
from google.genai import errors

from fakes import FAKE_KEY, FakeClient, FakeSdk
from gemini_embeddings import healthcheck
from gemini_embeddings.client import GeminiApiError, GeminiClient
from gemini_embeddings.healthcheck import run_healthcheck


def run(**kwargs):
    lines = []
    ok = run_healthcheck(out=lines.append, **kwargs)
    return ok, lines


def test_pass_when_configured_correctly(settings):
    client = FakeClient()
    ok, lines = run(settings=settings, client=client)
    assert ok and lines[-1] == "PASS"
    assert len(client.generate_calls) == 1 and len(client.embed_calls) == 1  # one of each


def test_fail_with_bad_key(settings):
    def bad_key():  # exactly what the SDK raises for a wrong key
        return errors.ClientError(400, {"error": {
            "code": 400, "message": "API key not valid. Please pass a valid API key.",
            "status": "INVALID_ARGUMENT", "details": [{"reason": "API_KEY_INVALID"}]}})

    client = GeminiClient(settings, sdk_client=FakeSdk(errors=[bad_key(), bad_key()]))
    ok, lines = run(settings=settings, client=client)
    assert not ok and lines[-1] == "FAIL"
    assert any("Generation  FAIL  Gemini API key is invalid" in line for line in lines)
    assert any("Embedding   FAIL  Gemini API key is invalid" in line for line in lines)


def test_fail_when_embedding_fails(settings):
    class EmbedBroken(FakeClient):
        def embed(self, texts, task_type="RETRIEVAL_DOCUMENT"):
            raise GeminiApiError("Gemini model not found (404)")

    ok, lines = run(settings=settings, client=EmbedBroken())
    assert not ok and any("Embedding   FAIL" in line for line in lines)


def test_fail_on_wrong_dimension(settings):
    ok, lines = run(settings=settings, client=FakeClient(dim=3072))
    assert not ok and any("expected 768 dimensions, got 3072" in line for line in lines)


def test_fail_cleanly_when_key_missing(monkeypatch, tmp_path):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.chdir(tmp_path)  # no .env here
    ok, lines = run()
    assert not ok and lines == [lines[0], "FAIL"] and "GEMINI_API_KEY is not set" in lines[0]


def test_output_never_contains_key(settings):
    _, lines = run(settings=settings, client=FakeClient())
    assert all(FAKE_KEY not in line for line in lines)
    assert "****abcd" in lines[0]


@pytest.mark.parametrize("result, code", [(True, 0), (False, 1)])
def test_exit_codes(monkeypatch, result, code):
    monkeypatch.setattr(healthcheck, "run_healthcheck", lambda: result)
    assert healthcheck.main() == code
