"""Fixtures for the edge-case suite. No fixture calls the Gemini API."""

import pytest

from edge_helpers import NETWORKS_PAGES, FakeEmbedder, keyword_vector, make_pdf


@pytest.fixture
def edge_embedder():
    return FakeEmbedder()


@pytest.fixture
def edge_pipeline(edge_embedder):
    """The real ingestion pipeline (PyMuPDF extraction + Story 2 chunking) with a fake embedder."""
    ingest = pytest.importorskip("multi_ingest")
    from multi_ingest.sprint1 import Pipeline

    return Pipeline(embed=edge_embedder) if ingest else None


@pytest.fixture
def edge_library(tmp_path):
    multi_ingest = pytest.importorskip("multi_ingest")
    return multi_ingest.Library(tmp_path / "library")


@pytest.fixture
def edge_networks_pdf(tmp_path):
    return make_pdf(tmp_path / "Computer Networks.pdf", NETWORKS_PAGES)


@pytest.fixture
def edge_loaded_library(edge_library, edge_pipeline, edge_networks_pdf):
    from multi_ingest import ingest_batch

    report = ingest_batch([edge_networks_pdf], edge_library, edge_pipeline)
    assert report.all_ok, report.results[0].message
    return edge_library


@pytest.fixture
def edge_embed_query():
    return lambda question: keyword_vector(question)
