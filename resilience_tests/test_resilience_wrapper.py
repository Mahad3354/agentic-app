"""SCRUM-84 - one wrapper: 429 / timeouts / invalid key / empty responses, 3 retries with backoff."""

import pytest

from fakes_resilience import FakeSdk, ReadTimeout, bad_key, rate_limit, server_busy, text
from resilience import (
    EmptyResponseError,
    GeminiTimeoutError,
    InvalidKeyError,
    MissingKeyError,
    RateLimitError,
    ResilientGemini,
    ServiceError,
    WrapperConfig,
    classify,
)


def test_success_needs_one_call(r_make, r_sleeps):
    sdk = FakeSdk(text("TCP is reliable."))
    assert r_make(sdk).generate_text("Explain TCP") == "TCP is reliable."
    assert len(sdk.calls) == 1 and r_sleeps == []


def test_429_is_retried_with_exponential_backoff(r_make, r_sleeps):
    sdk = FakeSdk(rate_limit(), rate_limit(), text("done"))
    g = r_make(sdk)
    assert g.generate_text("q") == "done"
    assert len(sdk.calls) == 3 and r_sleeps == [2.0, 4.0] and g.stats["retries"] == 2


def test_429_gives_up_after_3_retries_with_friendly_message(r_make, r_sleeps):
    sdk = FakeSdk(*[rate_limit()] * 10)
    with pytest.raises(RateLimitError) as err:
        r_make(sdk).generate_text("q")
    assert len(sdk.calls) == 4 and r_sleeps == [2.0, 4.0, 8.0]  # 1 try + 3 retries
    assert err.value.friendly == "Free-tier limit reached, please wait a minute and try again."


def test_timeout_and_server_errors_are_retried(r_make):
    sdk = FakeSdk(ReadTimeout("timed out"), server_busy(), text("ok"))
    assert r_make(sdk).generate_text("q") == "ok" and len(sdk.calls) == 3


def test_invalid_key_is_not_retried(r_make, r_sleeps):
    sdk = FakeSdk(bad_key(), text("never"))
    with pytest.raises(InvalidKeyError):
        r_make(sdk).generate_text("q")
    assert len(sdk.calls) == 1 and r_sleeps == []


def test_missing_key_gives_the_setup_guide_and_makes_no_call(tmp_path):
    sdk = FakeSdk()
    g = ResilientGemini(WrapperConfig(api_key="", log_path=str(tmp_path / "app.log"), cache_dir=str(tmp_path)),
                        sdk_client=sdk)
    with pytest.raises(MissingKeyError) as err:
        g.generate_text("q")
    assert "GEMINI_API_KEY=your-key-here" in err.value.friendly and sdk.calls == [] and not g.has_key


def test_empty_response_is_retried_then_reported(r_make):
    sdk = FakeSdk(text(""), text(None), text("finally"))
    assert r_make(sdk).generate_text("q") == "finally"
    with pytest.raises(EmptyResponseError):
        r_make(FakeSdk(*[text("")] * 4), cache=False).generate_text("q2")


def test_embeddings_also_go_through_the_wrapper(r_make):
    sdk = FakeSdk(embed_replies=[rate_limit()])
    vectors = r_make(sdk).embed(["ab", "abcd"])
    assert len(vectors) == 2 and len(sdk.embed_calls) == 2  # retried once
    assert abs(sum(x * x for x in vectors[0]) - 1) < 1e-9  # normalised


@pytest.mark.parametrize("exc, expected", [(rate_limit(), RateLimitError), (bad_key(), InvalidKeyError),
                                           (server_busy(), ServiceError), (ReadTimeout("x"), GeminiTimeoutError),
                                           (TimeoutError(), GeminiTimeoutError)])
def test_classify(exc, expected):
    assert type(classify(exc)) is expected


def test_max_retries_never_above_3():
    assert WrapperConfig.from_env({"GEMINI_API_KEY": "k", "GEMINI_MAX_RETRIES": "10"}).max_retries == 3
    assert WrapperConfig.from_env({"GEMINI_MAX_RETRIES": "1"}).max_retries == 1
