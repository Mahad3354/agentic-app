"""Subtask 2 tests - document hashing and the manifest."""

import pytest

from multi_ingest.manifest import Manifest, file_sha256, make_doc_id, slug


def test_hash_depends_on_content_not_name(tmp_path):
    a = tmp_path / "a.pdf"
    b = tmp_path / "renamed copy.pdf"
    c = tmp_path / "c.pdf"
    a.write_bytes(b"%PDF same bytes")
    b.write_bytes(b"%PDF same bytes")
    c.write_bytes(b"%PDF other bytes")
    assert file_sha256(a) == file_sha256(b) != file_sha256(c)
    assert len(file_sha256(a)) == 64


def test_slug_and_doc_id():
    assert slug("Lecture 1 (Intro).pdf") == "lecture-1-intro"
    assert slug("###.pdf") == "doc"
    assert make_doc_id("Lecture 1.pdf", "3fa2b9c1" + "0" * 56) == "lecture-1-3fa2b9c1"


def test_find_by_hash_and_name():
    m = Manifest()
    m.add("notes-1234abcd", "notes.pdf", "1234abcd" * 8, pages=3, chunks=5)
    assert m.find_by_hash("1234abcd" * 8) == "notes-1234abcd"
    assert m.find_by_name("notes.pdf") == "notes-1234abcd"
    assert m.find_by_hash("f" * 64) is None and m.find_by_name("other.pdf") is None
    assert "notes-1234abcd" in m and len(m) == 1


def test_entry_fields():
    info = Manifest().add("d", "d.pdf", "a" * 64, pages=20, chunks=40)
    assert set(info) == {"document_name", "sha256", "pages", "chunks", "ingested_at"}
    assert info["ingested_at"].endswith("+00:00")


def test_round_trip_and_remove():
    m = Manifest(dim=768)
    m.add("d", "d.pdf", "a" * 64, 1, 2)
    again = Manifest.from_dict(m.to_dict())
    assert again.documents == m.documents and again.dim == 768
    again.remove("d")
    assert len(again) == 0


@pytest.mark.parametrize("bad", [{}, {"version": 2, "documents": {}}, {"version": 1}, "x"])
def test_unknown_format_is_rejected(bad):
    with pytest.raises(ValueError):
        Manifest.from_dict(bad)
