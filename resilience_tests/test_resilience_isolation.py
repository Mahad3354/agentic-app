"""SCRUM-86 - one agent failing never stops the app; friendly UI messages; safe logs."""

import logging

import pytest

from fakes_resilience import KEY, FakeSdk, bad_key, rate_limit, text
from resilience import (
    SETUP_GUIDE,
    MissingKeyError,
    RateLimitError,
    friendly_message,
    install,
    isolated,
    redact,
    reset_shared_client,
    run_agent,
    shared_client,
    uninstall,
)
from resilience.ui import setup_banner, show_outcome


def test_one_failing_agent_does_not_stop_the_others():
    def quiz():
        raise RateLimitError("429")

    def summary():
        return "Chapter 1 is about TCP."

    def grounding():
        raise ValueError("bug in the checker")

    results = [run_agent("Quiz agent", quiz), run_agent("Summary agent", summary), run_agent("Grounding check", grounding)]
    assert [r.ok for r in results] == [False, True, False]
    assert results[0].message == "Free-tier limit reached, please wait a minute and try again." and results[0].is_rate_limit
    assert results[1].value == "Chapter 1 is about TCP."
    assert "Grounding check hit a problem" in results[2].message and "Traceback" not in results[2].message


def test_missing_key_outcome_shows_the_setup_guide():
    @isolated("Chat")
    def ask():
        raise MissingKeyError()

    outcome = ask()
    assert not outcome.ok and outcome.needs_setup and outcome.message == SETUP_GUIDE


def test_config_error_from_story_3_also_gives_setup_guide():
    class ConfigError(Exception):
        pass

    assert friendly_message(ConfigError("GEMINI_API_KEY is not set")) == SETUP_GUIDE


class FakeSt:
    def __init__(self):
        self.calls = []

    def __getattr__(self, name):
        return lambda *a, **k: self.calls.append((name, a[0] if a else None))


def test_streamlit_messages_per_error():
    st = FakeSt()
    assert show_outcome(st, run_agent("x", lambda: 1)) is True and st.calls == []
    show_outcome(st, run_agent("x", lambda: (_ for _ in ()).throw(RateLimitError())))
    show_outcome(st, run_agent("x", lambda: (_ for _ in ()).throw(MissingKeyError())))
    assert st.calls[0][0] == "warning" and "Free-tier limit reached" in st.calls[0][1]
    assert st.calls[1] == ("error", "🔑 Gemini API key not set up.") and st.calls[2][0] == "code"


def test_setup_banner(r_make):
    st = FakeSt()
    assert setup_banner(st, r_make(FakeSdk())) is True and st.calls == []


def test_log_file_never_contains_the_key(r_make, tmp_path):
    g = r_make(FakeSdk(bad_key()))
    with pytest.raises(Exception):
        g.generate_text("q")
    logging.getLogger("resilience").error("request url ...?key=%s failed, key %s", KEY, KEY)
    log = (tmp_path / "logs" / "app.log").read_text()
    assert "InvalidKeyError" in log and KEY not in log and "key=*** failed, key ***" in log
    assert KEY not in repr(g) and redact(f"x {KEY} y") == "x AIza*** y"


def test_install_routes_every_genai_client_through_the_wrapper(monkeypatch, tmp_path):
    from google import genai

    monkeypatch.setenv("GEMINI_API_KEY", KEY)
    monkeypatch.setenv("GEMINI_CACHE_DIR", str(tmp_path / "c"))
    monkeypatch.setenv("APP_LOG_PATH", str(tmp_path / "app.log"))
    reset_shared_client()
    try:
        wrapper = install()
        assert genai.Client(api_key="anything") is wrapper is shared_client()
        wrapper._sdk = FakeSdk(rate_limit(), text("hi"))
        wrapper._sleep = lambda s: None
        assert genai.Client().models.generate_content(model="m", contents="x").text == "hi"
    finally:
        uninstall()
        reset_shared_client()
    assert genai.Client is not wrapper
