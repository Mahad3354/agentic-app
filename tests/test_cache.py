"""Subtask 3 tests - disk cache: lookup, persistence, invalidation, robustness."""

import json

from fakes import fake_vector
from gemini_embeddings.cache import EmbeddingCache


def make(tmp_path, model="gemini-embedding-001", dim=768):
    return EmbeddingCache(tmp_path / "cache" / "embeddings.json", model, dim)


def test_miss_then_hit(tmp_path):
    cache = make(tmp_path)
    assert cache.get("hello") is None and "hello" not in cache
    cache.put("hello", [0.1, 0.2])
    assert cache.get("hello") == [0.1, 0.2] and "hello" in cache and len(cache) == 1


def test_survives_restart(tmp_path):
    cache = make(tmp_path)
    cache.put_many({"a": fake_vector("a"), "b": fake_vector("b")})
    cache.save()
    reloaded = make(tmp_path)
    assert reloaded.get("a") == fake_vector("a") and len(reloaded) == 2


def test_file_format(tmp_path):
    cache = make(tmp_path)
    cache.put("a", [1.0])
    cache.save()
    data = json.loads(cache.path.read_text())
    assert data["version"] == 1 and list(data["entries"].values()) == [[1.0]]
    assert "a" not in data["entries"]  # keys are hashes, not raw text


def test_edited_text_is_a_miss(tmp_path):
    cache = make(tmp_path)
    cache.put("original chunk text", [1.0])
    assert cache.get("original chunk text, edited") is None


def test_model_or_dimension_change_invalidates(tmp_path):
    cache = make(tmp_path)
    cache.put("a", [1.0])
    cache.save()
    assert make(tmp_path, model="another-model").get("a") is None
    assert make(tmp_path, dim=1536).get("a") is None
    assert make(tmp_path).get("a") == [1.0]


def test_save_is_atomic_no_temp_files_left(tmp_path):
    cache = make(tmp_path)
    cache.put("a", [1.0])
    cache.save()
    cache.save()
    assert [p.name for p in cache.path.parent.iterdir()] == ["embeddings.json"]


def test_corrupted_file_starts_empty_without_crashing(tmp_path, caplog):
    path = tmp_path / "cache" / "embeddings.json"
    path.parent.mkdir()
    path.write_text("{ not json")
    cache = make(tmp_path)
    assert len(cache) == 0 and "could not be read" in caplog.text
    cache.put("a", [1.0])
    cache.save()  # overwrites the broken file
    assert make(tmp_path).get("a") == [1.0]


def test_unknown_version_is_ignored(tmp_path):
    path = tmp_path / "cache" / "embeddings.json"
    path.parent.mkdir()
    path.write_text(json.dumps({"version": 99, "entries": {}}))
    assert len(make(tmp_path)) == 0


def test_clear_removes_file(tmp_path):
    cache = make(tmp_path)
    cache.put("a", [1.0])
    cache.save()
    cache.clear()
    assert len(cache) == 0 and not cache.path.exists()


def test_from_settings(settings):
    cache = EmbeddingCache.from_settings(settings)
    assert str(cache.path) == settings.cache_path
    assert (cache.model, cache.dim) == ("gemini-embedding-001", 768)
