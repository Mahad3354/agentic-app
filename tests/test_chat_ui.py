"""Optional browser-free Streamlit rendering smoke test."""
import pytest
st = pytest.importorskip('streamlit')
from streamlit.testing.v1 import AppTest
from pathlib import Path

def test_startup():
    app = AppTest.from_file(str(Path(__file__).resolve().parents[1] / 'Streamlit_Chat_QA' / 'app.py')).run()
    assert not app.exception
    assert any(x.label == 'Document scope' for x in app.selectbox)
    assert any(x.label == 'Summarize' and x.disabled for x in app.button)
    assert any(x.label == 'Ingest' and x.disabled for x in app.button)


def _app_with_document(monkeypatch, tmp_path, generate):
    import chat_adapters
    from document_registry import DemoIndex, Document
    monkeypatch.chdir(tmp_path)  # keep .summary_cache out of the project
    monkeypatch.setattr(chat_adapters, 'make_generator', lambda: generate)
    backend = DemoIndex()
    backend.ingest(Document('a', 'networks.pdf', 1, ('UDP is connectionless.',), (1,)))
    app = AppTest.from_file(str(Path(__file__).resolve().parents[1] / 'Streamlit_Chat_QA' / 'app.py'))
    app.session_state['document_backend'] = backend
    app.run()
    next(x for x in app.selectbox if x.label == 'Document scope').set_value('a').run()
    return app


def test_summarize_button(monkeypatch, tmp_path):
    app = _app_with_document(monkeypatch, tmp_path, lambda prompt: 'Short summary of UDP notes.')
    button = next(x for x in app.button if x.label == 'Summarize')
    assert not button.disabled
    button.click().run()
    assert not app.exception
    assert any('Short summary of UDP notes.' in m.value for m in app.markdown)


def test_rate_limit_banner_no_crash(monkeypatch, tmp_path):
    def limited(prompt):
        raise RuntimeError('429 RESOURCE_EXHAUSTED')
    app = _app_with_document(monkeypatch, tmp_path, limited)
    next(x for x in app.button if x.label == 'Summarize').click().run()
    assert not app.exception
    assert any('rate limit' in w.value.lower() for w in app.warning)
    # Session survives: a follow-up question still runs without an exception.
    app.chat_input[0].set_value('What is UDP?').run()
    assert not app.exception
    assert any('rate limit' in w.value.lower() for w in app.warning)


def test_unrelated_question_fallback(monkeypatch, tmp_path):
    app = _app_with_document(monkeypatch, tmp_path, lambda prompt: 'unused')
    app.chat_input[0].set_value('Who invented chocolate?').run()
    assert not app.exception
    assert any(m.value == 'answer not found in your documents' for m in app.markdown)
