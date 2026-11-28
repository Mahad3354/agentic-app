"""Subtask 2 tests - document filter resolution, threshold, RETRIEVER_MIN_SCORE setting."""

import pytest

from fakes_agent import doc_id_for
from retriever_agent.filters import (
    DEFAULT_MIN_SCORE,
    RetrieverError,
    UnknownDocumentError,
    apply_threshold,
    load_min_score,
    resolve_doc_filter,
)

DOCS = {
    doc_id_for("Data Structures.pdf"): {"document_name": "Data Structures.pdf"},
    doc_id_for("Computer Networks.pdf"): {"document_name": "Computer Networks.pdf"},
    "lecture-1-aaaa1111": {"document_name": "Lecture 1.pdf"},
    "lecture-1-bbbb2222": {"document_name": "Lecture 1.pdf"},  # same name, different file
}
DS, CN = doc_id_for("Data Structures.pdf"), doc_id_for("Computer Networks.pdf")


@pytest.mark.parametrize("value", [None, "", "  ", []])
def test_no_filter(value):
    assert resolve_doc_filter(DOCS, value) is None


@pytest.mark.parametrize("value", ["Data Structures.pdf", "data structures.pdf", "Data Structures", " DATA STRUCTURES "])
def test_filter_by_file_name_any_case_pdf_optional(value):
    assert resolve_doc_filter(DOCS, value) == {DS}


def test_filter_by_doc_id():
    assert resolve_doc_filter(DOCS, CN) == {CN}


def test_filter_several_documents():
    assert resolve_doc_filter(DOCS, ["Data Structures.pdf", CN]) == {DS, CN}


def test_same_name_selects_both_files():
    assert resolve_doc_filter(DOCS, "Lecture 1.pdf") == {"lecture-1-aaaa1111", "lecture-1-bbbb2222"}


def test_unknown_document_lists_what_is_available():
    with pytest.raises(UnknownDocumentError) as info:
        resolve_doc_filter(DOCS, "Thermodynamics.pdf")
    assert "Document 'Thermodynamics.pdf' is not in the library" in str(info.value)
    assert "Computer Networks.pdf, Data Structures.pdf, Lecture 1.pdf" in str(info.value)


def test_apply_threshold_keeps_equal_and_above():
    hits = [({"id": 1}, 0.9), ({"id": 2}, 0.55), ({"id": 3}, 0.5499)]
    assert [c["id"] for c, _ in apply_threshold(hits, 0.55)] == [1, 2]


def test_min_score_default_and_setting():
    assert load_min_score({}) == DEFAULT_MIN_SCORE
    assert load_min_score({"RETRIEVER_MIN_SCORE": "0.62"}) == 0.62
    assert load_min_score({"RETRIEVER_MIN_SCORE": " "}) == DEFAULT_MIN_SCORE


@pytest.mark.parametrize("raw, msg", [("high", "must be a number"), ("1.5", "between -1 and 1")])
def test_bad_min_score(raw, msg):
    with pytest.raises(RetrieverError, match=msg):
        load_min_score({"RETRIEVER_MIN_SCORE": raw})


def test_min_score_read_from_dotenv(tmp_path, monkeypatch):
    pytest.importorskip("dotenv")
    monkeypatch.delenv("RETRIEVER_MIN_SCORE", raising=False)
    (tmp_path / ".env").write_text("RETRIEVER_MIN_SCORE=0.7\n")
    monkeypatch.chdir(tmp_path)
    assert load_min_score() == 0.7
