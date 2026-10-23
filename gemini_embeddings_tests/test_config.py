"""Subtask 1 tests - .env loading, missing key, secret masking in logs."""

import logging
from pathlib import Path

import pytest

from fakes import FAKE_KEY
from gemini_embeddings.config import (
    GOOGLE_KEY_PATTERN,
    ConfigError,
    RedactingFilter,
    install_log_redaction,
    load_settings,
    mask,
    redact,
)


# --- key loading ------------------------------------------------------------
@pytest.mark.parametrize("env", [{}, {"GEMINI_API_KEY": ""}, {"GEMINI_API_KEY": "your-api-key-here"}])
def test_missing_key_stops_startup_with_clear_message(env):
    with pytest.raises(ConfigError, match="GEMINI_API_KEY is not set"):
        load_settings(env)


def test_key_is_read_from_dotenv_file(tmp_path, monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    env_file = tmp_path / ".env"
    env_file.write_text(f"GEMINI_API_KEY={FAKE_KEY}\nEMBEDDING_BATCH_SIZE=12\n")
    s = load_settings(dotenv_path=str(env_file))
    assert s.api_key == FAKE_KEY and s.batch_size == 12


def test_dotenv_is_found_from_current_directory(tmp_path, monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    (tmp_path / ".env").write_text(f"GEMINI_API_KEY={FAKE_KEY}\n")
    monkeypatch.chdir(tmp_path)
    assert load_settings().api_key == FAKE_KEY


def test_real_environment_variable_wins_over_dotenv(tmp_path, monkeypatch):
    (tmp_path / ".env").write_text("GEMINI_API_KEY=AIzaFromDotenvFile000000000000000000\n")
    monkeypatch.setenv("GEMINI_API_KEY", FAKE_KEY)
    assert load_settings(dotenv_path=str(tmp_path / ".env")).api_key == FAKE_KEY


def test_defaults():
    s = load_settings({"GEMINI_API_KEY": FAKE_KEY})
    assert s.embedding_model == "gemini-embedding-001"
    assert s.embedding_dim == 768 and s.batch_size == 16
    assert 10 <= s.batch_size <= 20  # story: 10-20 chunks per request


@pytest.mark.parametrize("name, value, msg", [
    ("EMBEDDING_BATCH_SIZE", "abc", "whole number"),
    ("EMBEDDING_BATCH_SIZE", "0", "between 1 and 100"),
    ("EMBEDDING_DIM", "5000", "between 128 and 3072"),
    ("REQUEST_TIMEOUT_SECONDS", "-1", "greater than 0"),
    ("REQUEST_TIMEOUT_SECONDS", "soon", "must be a number"),
])
def test_bad_settings_give_readable_errors(name, value, msg):
    with pytest.raises(ConfigError, match=msg):
        load_settings({"GEMINI_API_KEY": FAKE_KEY, name: value})


# --- masking ----------------------------------------------------------------
def test_settings_repr_never_shows_key():
    s = load_settings({"GEMINI_API_KEY": FAKE_KEY})
    assert FAKE_KEY not in repr(s) and FAKE_KEY not in str(s)
    assert s.masked_key == "****abcd"


def test_mask_and_redact():
    assert mask(FAKE_KEY) == "****abcd" and mask("short") == "****"
    assert FAKE_KEY not in redact(f"url?key={FAKE_KEY}", [FAKE_KEY])
    assert "AIza" not in redact("leaked AIzaSyAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA here")


def test_redacting_filter_scrubs_message_and_args():
    record = logging.LogRecord("x", logging.INFO, __file__, 1, "key=%s", (FAKE_KEY,), None)
    RedactingFilter([FAKE_KEY]).filter(record)
    assert FAKE_KEY not in record.getMessage()


@pytest.mark.parametrize("logger_name", ["gemini_embeddings", "httpx", "google_genai"])
def test_key_never_reaches_log_output(logger_name, capsys):
    handler = logging.StreamHandler()  # writes to stderr
    log = logging.getLogger(logger_name)
    log.addHandler(handler)
    log.setLevel(logging.DEBUG)
    try:
        install_log_redaction(FAKE_KEY)
        log.info("calling Gemini with key %s", FAKE_KEY)
        log.warning(f"header x-goog-api-key: {FAKE_KEY}")
    finally:
        log.removeHandler(handler)
    err = capsys.readouterr().err
    assert "calling Gemini" in err and FAKE_KEY not in err


# --- DoD: no secrets committed ---------------------------------------------
def test_no_api_keys_in_repository():
    root = Path(__file__).resolve().parent.parent
    skip = {".git", ".venv", "__pycache__", ".pytest_cache", ".cache"}
    for path in root.rglob("*"):
        if path.is_file() and path.name != ".env" and not skip & set(path.parts):
            text = path.read_text(encoding="utf-8", errors="ignore")
            for match in GOOGLE_KEY_PATTERN.findall(text):
                assert match == FAKE_KEY or "TEST" in match or "AAAA" in match or "FromDotenv" in match, path
