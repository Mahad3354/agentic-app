"""Subtask 1 tests - SDK wrapper: requests, normalisation, readable errors."""

import math

try:  # google-genai 3.x uses httpx2; older versions use httpx
    import httpx2 as httpx
except ImportError:
    import httpx
import pytest
from google.genai import errors

from fakes import DIM, FAKE_KEY, FakeSdk
from gemini_embeddings.client import (
    GeminiApiError,
    GeminiClient,
    TransientApiError,
    l2_normalize,
    to_api_error,
)


def rate_limit(delay="37s"):
    return errors.ClientError(429, {"error": {
        "code": 429, "message": "Resource has been exhausted (e.g. check quota).",
        "status": "RESOURCE_EXHAUSTED",
        "details": [{"@type": "type.googleapis.com/google.rpc.RetryInfo", "retryDelay": delay}],
    }})


def bad_key():
    return errors.ClientError(400, {"error": {
        "code": 400, "message": "API key not valid. Please pass a valid API key.",
        "status": "INVALID_ARGUMENT", "details": [{"reason": "API_KEY_INVALID"}],
    }})


# --- requests ---------------------------------------------------------------
def test_embed_sends_one_request_with_model_dim_and_task(settings):
    sdk = FakeSdk()
    vectors = GeminiClient(settings, sdk_client=sdk).embed(["a", "b", "c"])
    assert len(sdk.embed_requests) == 1
    req = sdk.embed_requests[0]
    assert req["model"] == "gemini-embedding-001" and req["contents"] == ["a", "b", "c"]
    assert req["config"].output_dimensionality == DIM
    assert req["config"].task_type == "RETRIEVAL_DOCUMENT"
    assert len(vectors) == 3 and all(len(v) == DIM for v in vectors)


def test_vectors_are_normalised(settings):
    vector = GeminiClient(settings, sdk_client=FakeSdk()).embed(["a"])[0]
    assert math.isclose(math.sqrt(sum(v * v for v in vector)), 1.0)


def test_wrong_number_of_vectors_is_an_error(settings):
    client = GeminiClient(settings, sdk_client=FakeSdk(count_override=1))
    with pytest.raises(GeminiApiError, match="1 embeddings for 3 texts"):
        client.embed(["a", "b", "c"])


def test_generate_uses_generation_model(settings):
    sdk = FakeSdk()
    assert GeminiClient(settings, sdk_client=sdk).generate("hi") == "OK"
    assert sdk.generate_requests[0]["model"] == settings.generation_model


def test_real_sdk_client_is_created_without_network(settings):
    client = GeminiClient(settings)  # constructing must not call the API
    assert FAKE_KEY not in repr(client) and "****abcd" in repr(client)


def test_l2_normalize_rejects_zero_vector():
    with pytest.raises(GeminiApiError):
        l2_normalize([0.0, 0.0])


# --- error translation -----------------------------------------------------
def test_429_is_transient_and_keeps_retry_delay():
    err = to_api_error(rate_limit("37s"))
    assert isinstance(err, TransientApiError) and err.retry_after == 37.0
    assert "429" in str(err)


@pytest.mark.parametrize("exc", [
    httpx.ReadTimeout("read timed out"),
    httpx.ConnectTimeout("connect timed out"),
    TimeoutError(),
    errors.ServerError(503, {"error": {"code": 503, "message": "overloaded", "status": "UNAVAILABLE"}}),
])
def test_timeouts_and_busy_server_are_transient(exc):
    assert isinstance(to_api_error(exc), TransientApiError)


@pytest.mark.parametrize("exc, msg", [
    (bad_key(), "API key is invalid"),
    (errors.ClientError(404, {"error": {"code": 404, "message": "not found", "status": "NOT_FOUND"}}), "model not found"),
    (httpx.ConnectError("no route"), "internet connection"),
])
def test_permanent_errors_are_readable_and_not_transient(exc, msg):
    err = to_api_error(exc)
    assert not isinstance(err, TransientApiError) and msg in str(err)


def test_error_messages_never_contain_the_key(settings):
    leak = errors.ClientError(500 + 1, {"error": {"code": 501, "message": f"bad request for key {FAKE_KEY}"}})
    client = GeminiClient(settings, sdk_client=FakeSdk(errors=[leak]))
    with pytest.raises(GeminiApiError) as info:
        client.embed(["a"])
    assert FAKE_KEY not in str(info.value)
    assert info.value.__cause__ is None and info.value.__suppress_context__  # no SDK trace attached


def test_sdk_errors_surface_as_gemini_errors(settings):
    client = GeminiClient(settings, sdk_client=FakeSdk(errors=[rate_limit()]))
    with pytest.raises(TransientApiError):
        client.embed(["a"])
