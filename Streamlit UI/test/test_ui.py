import pytest
pytest.importorskip('streamlit')
from streamlit.testing.v1 import AppTest


def test_startup_and_secret_not_rendered(monkeypatch):
    secret = 'fake-secret-for-testing-only'
    monkeypatch.setenv('GOOGLE_API_KEY', secret)
    app = AppTest.from_file('app.py').run()
    assert not app.exception
    assert app.title[0].value == 'Student Document Hub'
    assert secret not in str(app._tree)
    assert app.button[0].disabled
