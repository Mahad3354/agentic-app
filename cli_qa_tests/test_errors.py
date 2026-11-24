"""Subtask 3 tests - every failure becomes one friendly line."""

try:  # google-genai 3.x uses httpx2; older versions use httpx
    import httpx2 as httpx
except ImportError:
    import httpx
import pytest
from google.genai import errors

from fakes_qa import rate_limit_error
from qa_cli.errors import (
    GENERIC_MESSAGE,
    NETWORK_MESSAGE,
    RATE_LIMIT_MESSAGE,
    TIMEOUT_MESSAGE,
    friendly_error,
)


# Same names as the Story 3 / 4 classes: errors.py recognises them by name.
class TransientApiError(Exception): ...
class EmbeddingError(Exception): ...
class RetrievalError(Exception): ...
class VectorStoreError(Exception): ...
class ConfigError(Exception): ...


@pytest.mark.parametrize("exc", [
    rate_limit_error(),                                                     # raw SDK 429 (generation)
    TransientApiError("Gemini API rate limit reached (429)"),              # Story 3
    RetrievalError("Gemini API rate limit reached (429). Still failing after 3 retries."),  # Story 4 query
    Exception("RESOURCE_EXHAUSTED: quota exceeded"),
])
def test_quota_errors_give_the_rate_limit_message(exc):
    assert friendly_error(exc) == RATE_LIMIT_MESSAGE == "Rate limit reached, please wait and try again."


@pytest.mark.parametrize("exc", [httpx.ReadTimeout("read"), TimeoutError(), TransientApiError("Request to the Gemini API timed out")])
def test_timeouts(exc):
    assert friendly_error(exc) == TIMEOUT_MESSAGE


@pytest.mark.parametrize("exc", [httpx.ConnectError("no route"), EmbeddingError("Could not reach the Gemini API. Check your internet connection.")])
def test_network_drops(exc):
    assert friendly_error(exc) == NETWORK_MESSAGE


@pytest.mark.parametrize("exc", [
    VectorStoreError("No saved index in data/vector_store/x. Build it first."),
    ConfigError("GEMINI_API_KEY is not set."),
])
def test_readable_story_errors_keep_their_message(exc):
    assert friendly_error(exc) == f"Error: {exc}"


def test_unknown_errors_are_generic_not_a_traceback():
    assert friendly_error(KeyError("internal")) == GENERIC_MESSAGE
    assert friendly_error(errors.ClientError(400, {"error": {"code": 400, "message": "bad", "status": "INVALID"}})) == GENERIC_MESSAGE


def test_key_is_never_shown():
    msg = friendly_error(ConfigError("bad key AIzaSyTESTONLY0000000000000000000abcd"))
    assert "AIza" not in msg and "****" in msg
