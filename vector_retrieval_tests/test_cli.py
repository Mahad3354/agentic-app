"""CLI tests - build / ask with Stories 1-3 and Gemini replaced by mocks."""

import pytest

from fakes_retrieval import KeywordEmbedder, story3_chunks
from vector_retrieval import cli
from vector_retrieval.store import VectorStore


@pytest.fixture
def mocked(monkeypatch):
    """Replace the PDF->embeddings pipeline and the Gemini query embedder."""
    embedder = KeywordEmbedder()
    builds = []

    def fake_embed_pdf(pdf, doc_id):
        builds.append((pdf, doc_id))
        return story3_chunks(embedder, doc_id)

    monkeypatch.setattr(cli, "embed_pdf", fake_embed_pdf)
    monkeypatch.setattr(cli, "gemini_query_embedder", lambda: embedder)
    return builds


def test_slug():
    assert cli.slug("notes/Lecture 1 (Intro).pdf") == "lecture-1-intro"
    assert cli.slug("###.pdf") == "doc"


def test_build_then_reuse(mocked, tmp_path, capsys):
    root = str(tmp_path)
    assert cli.main(["build", "Lecture 1.pdf", "--index-root", root]) == 0
    assert cli.main(["build", "Lecture 1.pdf", "--index-root", root]) == 0
    out = capsys.readouterr().out
    assert "Built and saved index 'lecture-1': 60 chunks" in out
    assert "Loaded existing index 'lecture-1'" in out
    assert mocked == [("Lecture 1.pdf", "lecture-1")]  # embedded only once
    assert VectorStore.exists(tmp_path / "lecture-1")


def test_rebuild_forces_new_embedding(mocked, tmp_path):
    root = str(tmp_path)
    cli.main(["build", "a.pdf", "--index-root", root])
    cli.main(["build", "a.pdf", "--index-root", root, "--rebuild"])
    assert len(mocked) == 2


def test_ask_prints_top3_pages_and_scores(mocked, tmp_path, capsys):
    root = str(tmp_path)
    cli.main(["build", "course.pdf", "--index-root", root])
    capsys.readouterr()
    assert cli.main(["ask", "What pivot does quicksort partition around?", "--doc-id", "course", "--index-root", root]) == 0
    out = capsys.readouterr().out
    assert out.count(" score ") == 3
    assert "1. page 11" in out and "Retrieved in" in out


def test_ask_without_index_is_a_clean_error(mocked, tmp_path, capsys):
    assert cli.main(["ask", "q", "--doc-id", "missing", "--index-root", str(tmp_path)]) == 1
    assert "ERROR: No saved index" in capsys.readouterr().err


def test_build_without_earlier_stories_is_a_clean_error(tmp_path, capsys, monkeypatch):
    def missing(pdf, doc_id):
        raise cli.RetrievalError("Missing earlier story package (pdf_ingest). Combine Stories 1-3 first.")

    monkeypatch.setattr(cli, "embed_pdf", missing)
    assert cli.main(["build", "x.pdf", "--index-root", str(tmp_path)]) == 1
    assert "Combine Stories 1-3" in capsys.readouterr().err
