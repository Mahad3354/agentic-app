"""Subtask 4 - integration tests and edge cases, end to end.

Real GeminiClient + real disk cache + embedder; only the network layer
(google.genai.Client) is replaced by FakeSdk, so no quota is used.
"""

import pytest
from google.genai import errors

from fakes import DIM, FakeClient, FakeSdk, story2_chunks
from gemini_embeddings import EmbeddingCache, EmbeddingError, GeminiClient, embed_chunks, embed_document


def rate_limit():
    return errors.ClientError(429, {"error": {"code": 429, "message": "Resource exhausted", "status": "RESOURCE_EXHAUSTED"}})


@pytest.fixture
def stack(settings):
    """Everything real except the HTTP layer."""
    sdk = FakeSdk()
    client = GeminiClient(settings, sdk_client=sdk)
    cache = EmbeddingCache.from_settings(settings)
    return sdk, client, cache


def no_wait(_):
    pass


# --- AC: every chunk of a 20-page document gets a vector ---------------------
def test_story2_chunks_get_vectors_matching_model_spec(stack, settings, chunks_20_pages):
    sdk, client, cache = stack
    result = embed_chunks(chunks_20_pages, client, cache=cache, sleep=no_wait)

    assert len(result.chunks) == 60
    for original, embedded in zip(chunks_20_pages, result.chunks):
        assert {k: embedded[k] for k in original} == original  # Story 2 fields unchanged
        assert len(embedded["embedding"]) == settings.embedding_dim == DIM
        assert any(v != 0 for v in embedded["embedding"])
    assert all(len(r["contents"]) <= 20 for r in sdk.embed_requests)


# --- AC: cache -> second run makes 0 network calls ---------------------------
def test_second_run_makes_zero_network_calls(stack, settings, chunks_20_pages):
    sdk, client, cache = stack
    first = embed_chunks(chunks_20_pages, client, cache=cache, sleep=no_wait)
    requests_after_first = len(sdk.embed_requests)

    # brand-new objects, as if the program was started again
    sdk2 = FakeSdk()
    second = embed_chunks(
        chunks_20_pages,
        GeminiClient(settings, sdk_client=sdk2),
        cache=EmbeddingCache.from_settings(settings),
        sleep=no_wait,
    )
    assert requests_after_first == 4
    assert sdk2.embed_requests == [] and second.api_calls == 0
    assert second.from_cache == 60 and second.chunks == first.chunks


def test_only_new_chunks_are_sent(stack, settings):
    sdk, client, cache = stack
    embed_chunks(story2_chunks(2, 2), client, cache=cache, sleep=no_wait)
    sdk.embed_requests.clear()

    grown = story2_chunks(3, 2)  # one extra page
    result = embed_chunks(grown, client, cache=cache, sleep=no_wait)
    assert [r["contents"] for r in sdk.embed_requests] == [[c["text"] for c in grown[4:]]]
    assert result.from_cache == 4 and result.from_api == 2


# --- AC: mock 429 -> 3-retry ceiling -----------------------------------------
def test_mock_429_hits_3_retry_ceiling_then_clear_error(settings):
    sdk = FakeSdk(errors=[rate_limit()] * 10)
    client = GeminiClient(settings, sdk_client=sdk)
    waits = []
    with pytest.raises(EmbeddingError) as info:
        embed_chunks(story2_chunks(1, 1), client, sleep=waits.append)
    assert len(sdk.embed_requests) == 4 and len(waits) == 3
    assert str(info.value).startswith("Gemini API rate limit reached (429)")
    assert "after 3 retries" in str(info.value)


def test_mock_429_recovers_and_result_is_cached(settings):
    sdk = FakeSdk(errors=[rate_limit()])
    client = GeminiClient(settings, sdk_client=sdk)
    cache = EmbeddingCache.from_settings(settings)
    result = embed_chunks(story2_chunks(1, 2), client, cache=cache, sleep=no_wait)
    assert result.api_calls == 2 and len(cache) == 2


def test_finished_batches_are_cached_even_if_a_later_batch_fails(settings):
    sdk = FakeSdk()
    client = GeminiClient(settings, sdk_client=sdk)
    cache = EmbeddingCache.from_settings(settings)
    chunks = story2_chunks(10, 2)  # 20 chunks -> batches of 16 + 4

    real = sdk.models.embed_content
    def second_batch_always_429(model, contents, config=None):
        if len(sdk.embed_requests) >= 1 and len(contents) == 4:
            sdk.embed_requests.append({"contents": contents})
            raise rate_limit()
        return real(model, contents, config)
    sdk.models.embed_content = second_batch_always_429

    with pytest.raises(EmbeddingError):
        embed_chunks(chunks, client, cache=cache, sleep=no_wait)
    assert len(EmbeddingCache.from_settings(settings)) == 16  # first batch was saved


# --- convenience entry point -----------------------------------------------
def test_embed_document_wires_settings_client_and_cache(settings, chunks_20_pages):
    client = FakeClient()
    first = embed_document(chunks_20_pages, settings=settings, client=client)
    second = embed_document(chunks_20_pages, settings=settings, client=client)
    assert first.api_calls == 4 and second.api_calls == 0


# --- with the real Story 2 code, once the projects are combined -------------
def test_with_real_story2_chunker(stack):
    text_chunking = pytest.importorskip("text_chunking")
    pages = [{"page": 1, "text": "Lecture notes. " * 200}, {"page": 2, "text": "  "}]
    chunks = text_chunking.chunk_pages(pages, doc_id="lec")
    sdk, client, cache = stack
    result = embed_chunks(chunks, client, cache=cache, sleep=no_wait)
    assert result.chunks and all(len(c["embedding"]) == DIM for c in result.chunks)
