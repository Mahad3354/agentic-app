"""Combined fixtures for all project test suites."""
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent.parent
UI_DIR = ROOT if (ROOT / "app.py").is_file() and (ROOT / "document_registry.py").is_file() else ROOT / "Streamlit UI"
sys.path.insert(0, str(UI_DIR))


# tests

import pytest

from chunking_helpers import make_text


@pytest.fixture
def normal_text():
    return make_text(1800, seed=1)  # story: ~1500-2000 chars


@pytest.fixture
def short_text():
    return make_text(300, seed=2)  # story: < 500 chars


@pytest.fixture
def long_text():
    return make_text(12000, seed=3)  # story: multi-thousand chars

# gemini_embeddings_tests

from types import SimpleNamespace

import pytest

from fakes import FAKE_KEY, story2_chunks


@pytest.fixture
def settings(tmp_path):
    from gemini_embeddings.config import Settings
    return Settings(api_key=FAKE_KEY, cache_path=str(tmp_path / ".cache" / "embeddings.json"))


@pytest.fixture
def chunks_20_pages():
    return story2_chunks(20, 3)  # 60 chunks = a full 20-page document


@pytest.fixture
def no_sleep():
    """Records requested sleeps instead of waiting, so retry tests run instantly."""
    delays = []
    return SimpleNamespace(delays=delays, sleep=delays.append)

# multi_ingest_tests

from types import SimpleNamespace

import pytest



@pytest.fixture
def fake_pipeline():
    from fakes_multi import FakeEmbedder, FakeExtractor, fake_chunk
    from multi_ingest.sprint1 import Pipeline
    return Pipeline(extract=FakeExtractor(), chunk=fake_chunk, embed=FakeEmbedder())


@pytest.fixture
def library_dir(tmp_path):
    return tmp_path / "data" / "library"


@pytest.fixture
def course_pdfs(tmp_path):
    """Three valid 20-page course PDFs (fake format)."""
    from fakes_multi import course_pages, write_fake_pdf
    folder = tmp_path / "uploads"
    folder.mkdir()
    return SimpleNamespace(**{
        name.removesuffix(".pdf"): write_fake_pdf(folder / name, course_pages(name))
        for name in ("algorithms.pdf", "networks.pdf", "signals.pdf")
    })


@pytest.fixture
def bad_files(tmp_path):
    from fakes_multi import write_fake_pdf
    folder = tmp_path / "bad"
    folder.mkdir()
    (folder / "notes.txt").write_text("just my notes, not a PDF")
    (folder / "corrupted.pdf").write_bytes(b"%PDF-1.4\nCORRUPT garbage \x00\xff")
    (folder / "empty.pdf").write_bytes(b"")
    write_fake_pdf(folder / "scanned.pdf", ["", "   ", ""])
    return folder

# retriever_agent_tests

import pytest

from fakes_agent import FakeLibrary, KeywordEmbedder as AgentKeywordEmbedder, course_chunks

# Mocked keyword vectors have their own score scale: related questions score ~0.3-0.6,
# unrelated ones 0. Real Gemini scores differ: calibrate with `python -m retriever_agent.calibrate`.
MOCK_MIN_SCORE = 0.2


@pytest.fixture
def query_embedder():
    return AgentKeywordEmbedder()


@pytest.fixture
def agent_library():
    return FakeLibrary(course_chunks())


@pytest.fixture
def agent(agent_library, query_embedder):
    from retriever_agent import RetrieverAgent
    return RetrieverAgent(agent_library, query_embedder, min_score=MOCK_MIN_SCORE)

# vector_retrieval_tests

import pytest

from fakes_retrieval import KeywordEmbedder as RetrievalKeywordEmbedder, story3_chunks


@pytest.fixture
def embedder():
    return RetrievalKeywordEmbedder()


@pytest.fixture
def embedded_chunks(embedder):
    chunks = story3_chunks(embedder)
    embedder.calls.clear()  # tests count only the calls they make themselves
    return chunks


@pytest.fixture
def store(embedded_chunks):
    from vector_retrieval.store import VectorStore
    return VectorStore.build(embedded_chunks, model="mock-keyword-embedder")


@pytest.fixture
def index_path(tmp_path):
    return tmp_path / "data" / "vector_store" / "course"

# cli_qa_tests

import pytest



@pytest.fixture
def gemini():
    from fakes_qa import RuleBasedGemini
    return RuleBasedGemini()


@pytest.fixture
def retriever():
    from fakes_qa import KeywordRetriever
    return KeywordRetriever()


@pytest.fixture
def session(retriever, gemini):
    from qa_cli.session import QASession
    return QASession(retriever, gemini, doc_id="course", pages=list(range(1, 21)))

# PDF ingestion fixtures (missing from the original archive).
import fitz


def _text_pdf(path, count):
    with fitz.open() as doc:
        for number in range(1, count + 1):
            page = doc.new_page()
            page.insert_text((72, 72), f"Course content for page {number}. MARKER-{number:02d}-END")
        doc.save(str(path))
    return path

@pytest.fixture
def text_pdf_3(tmp_path):
    return _text_pdf(tmp_path / "three.pdf", 3)

@pytest.fixture
def text_pdf_20(tmp_path):
    return _text_pdf(tmp_path / "twenty.pdf", 20)

@pytest.fixture
def empty_file(tmp_path):
    path = tmp_path / "empty.pdf"
    path.write_bytes(b"")
    return path

@pytest.fixture
def non_pdf_file(tmp_path):
    path = tmp_path / "notes.txt"
    path.write_text("Not a PDF")
    return path

@pytest.fixture
def corrupted_pdf(tmp_path):
    path = tmp_path / "corrupted.pdf"
    path.write_bytes(b"%PDF-1.4\ninvalid PDF contents")
    return path

@pytest.fixture
def password_pdf(tmp_path):
    path = tmp_path / "protected.pdf"
    with fitz.open() as doc:
        doc.new_page().insert_text((72, 72), "Protected course notes")
        doc.save(str(path), encryption=fitz.PDF_ENCRYPT_AES_256, owner_pw="test-owner", user_pw="test-user")
    return path

@pytest.fixture
def scanned_pdf(tmp_path):
    path = tmp_path / "scanned.pdf"
    with fitz.open() as doc:
        page = doc.new_page()
        pix = fitz.Pixmap(fitz.csRGB, fitz.IRect(0, 0, 100, 100), False)
        pix.clear_with(255)
        page.insert_image(fitz.Rect(72, 72, 172, 172), pixmap=pix)
        doc.save(str(path))
    return path
