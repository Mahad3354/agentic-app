"""Optional browser-free Streamlit rendering smoke test."""
import pytest
st = pytest.importorskip('streamlit')
from streamlit.testing.v1 import AppTest
from pathlib import Path

def test_startup():
    app = AppTest.from_file(str(Path(__file__).resolve().parents[1] / 'app.py')).run()
    assert not app.exception
    assert any(x.label == 'Document scope' for x in app.selectbox)
    assert any(x.label == 'Summarize' and x.disabled for x in app.button)
    assert any(x.label == 'Ingest' and x.disabled for x in app.button)
