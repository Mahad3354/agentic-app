"""Subtask 2 tests - batching, retry with exponential backoff, clean failure."""

import pytest

from fakes import DIM, FakeClient, story2_chunks
from gemini_embeddings.client import GeminiApiError, TransientApiError
from gemini_embeddings.embedder import (
    EmbeddingError,
    call_with_retry,
    embed_chunks,
    make_batches,
)


def embed(chunks, client, no_sleep, **kwargs):
    return embed_chunks(chunks, client, sleep=no_sleep.sleep, **kwargs)


# --- batching ---------------------------------------------------------------
def test_make_batches():
    assert make_batches(list(range(35)), 16) == [list(range(16)), list(range(16, 32)), [32, 33, 34]]
    assert make_batches([], 16) == []
    with pytest.raises(ValueError):
        make_batches([1], 0)


def test_20_page_document_sent_in_small_batches(chunks_20_pages, no_sleep):
    client = FakeClient()
    result = embed(chunks_20_pages, client, no_sleep, batch_size=16)

    assert [len(b) for b in client.embed_calls] == [16, 16, 16, 12]  # 60 chunks
    assert all(len(b) <= 20 for b in client.embed_calls)
    assert result.api_calls == 4 and result.from_api == 60 and result.from_cache == 0
    assert no_sleep.delays == [1.0, 1.0, 1.0]  # short pause between batches


def test_every_chunk_gets_a_vector_in_order(chunks_20_pages, no_sleep):
    result = embed(chunks_20_pages, FakeClient(), no_sleep)
    assert [c["chunk_id"] for c in result.chunks] == [c["chunk_id"] for c in chunks_20_pages]
    for c in result.chunks:
        assert set(c) == {"chunk_id", "page_number", "text", "embedding"}
        assert len(c["embedding"]) == DIM


def test_duplicate_texts_are_sent_once(no_sleep):
    chunks = [{"chunk_id": f"d_p1_c{i}", "page_number": 1, "text": "same text"} for i in range(3)]
    client = FakeClient()
    result = embed(chunks, client, no_sleep)
    assert client.embed_calls == [["same text"]] and len(result.chunks) == 3


def test_input_chunks_are_not_modified(no_sleep):
    chunks = story2_chunks(1, 1)
    embed(chunks, FakeClient(), no_sleep)
    assert "embedding" not in chunks[0]


def test_empty_input_makes_no_calls(no_sleep):
    client = FakeClient()
    assert embed([], client, no_sleep).chunks == [] and client.embed_calls == []


def test_chunk_without_text_is_rejected(no_sleep):
    with pytest.raises(EmbeddingError, match="doc_p1_c0 has no text"):
        embed([{"chunk_id": "doc_p1_c0", "page_number": 1, "text": "  "}], FakeClient(), no_sleep)


# --- retry ------------------------------------------------------------------
def test_throttled_then_succeeds_on_retry(no_sleep):
    client = FakeClient(failures=[TransientApiError("rate limit (429)")] * 2)
    result = embed(story2_chunks(1, 2), client, no_sleep)
    assert len(result.chunks) == 2 and result.api_calls == 3
    assert no_sleep.delays == [2.0, 4.0]  # exponential backoff


def test_gives_up_after_3_retries_with_clear_message(no_sleep):
    client = FakeClient(failures=[TransientApiError("Gemini API rate limit reached (429)")] * 10)
    with pytest.raises(EmbeddingError) as info:
        embed(story2_chunks(1, 1), client, no_sleep)
    assert len(client.embed_calls) == 4  # 1 try + 3 retries
    assert no_sleep.delays == [2.0, 4.0, 8.0]
    assert "after 3 retries" in str(info.value) and "429" in str(info.value)
    assert info.value.__cause__ is None and info.value.__suppress_context__  # no unhandled trace


def test_timeout_is_retried(no_sleep):
    client = FakeClient(failures=[TransientApiError("Request to the Gemini API timed out")])
    assert embed(story2_chunks(1, 1), client, no_sleep).api_calls == 2


def test_server_retry_delay_is_respected_and_capped(no_sleep):
    client = FakeClient(failures=[TransientApiError("429", retry_after=37), TransientApiError("429", retry_after=500)])
    embed(story2_chunks(1, 1), client, no_sleep)
    assert no_sleep.delays == [37, 60.0]


def test_permanent_error_is_not_retried(no_sleep):
    client = FakeClient(failures=[GeminiApiError("Gemini API key is invalid.")])
    with pytest.raises(EmbeddingError, match="key is invalid"):
        embed(story2_chunks(1, 1), client, no_sleep)
    assert len(client.embed_calls) == 1 and no_sleep.delays == []


def test_call_with_retry_returns_attempts(no_sleep):
    calls = iter([TransientApiError("x"), "done"])

    def flaky():
        value = next(calls)
        if isinstance(value, Exception):
            raise value
        return value

    assert call_with_retry(flaky, sleep=no_sleep.sleep) == ("done", 2)
