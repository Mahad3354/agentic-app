"""Combined-repo integration: real Stories 3 + 4 + 5, only Google's HTTP client stubbed.

Skipped in the standalone project; runs once Stories 3 and 4 are in the same repo.
"""

from types import SimpleNamespace

import pytest

from fakes_qa import RuleBasedGemini, course_chunks, keyword_vector, rate_limit_error

gemini_embeddings = pytest.importorskip("gemini_embeddings")
vector_retrieval = pytest.importorskip("vector_retrieval")

from qa_cli import cli  # noqa: E402
from qa_cli.errors import RATE_LIMIT_MESSAGE, friendly_error  # noqa: E402
from qa_cli.session import open_session  # noqa: E402

KEY = "AIzaSyTESTONLY0000000000000000000abcd"


class StubGoogleClient:
    """Replaces google.genai.Client: keyword embeddings + rule-based answers, no network."""

    instances = []

    def __init__(self, api_key=None, http_options=None):
        self.embed_calls, self.generate_calls, self.fail_next_generate = 0, 0, False
        self.answerer = RuleBasedGemini()
        self.models = SimpleNamespace(embed_content=self._embed, generate_content=self._generate)
        StubGoogleClient.instances.append(self)

    def _embed(self, model, contents, config=None):
        self.embed_calls += 1
        dim = config.output_dimensionality
        return SimpleNamespace(embeddings=[SimpleNamespace(values=keyword_vector(t, dim)) for t in contents])

    def _generate(self, model, contents, config=None):
        self.generate_calls += 1
        if self.fail_next_generate:
            self.fail_next_generate = False
            raise rate_limit_error()
        return SimpleNamespace(text=self.answerer(config.system_instruction, contents))


@pytest.fixture
def indexed(tmp_path, monkeypatch):
    """A saved Story 4 index of the fake course + a stubbed Google client."""
    import google.genai as genai

    StubGoogleClient.instances = []
    monkeypatch.setattr(genai, "Client", StubGoogleClient)
    monkeypatch.setenv("GEMINI_API_KEY", KEY)
    monkeypatch.chdir(tmp_path)  # no stray .env / cache from the repo
    chunks = [{**c, "embedding": keyword_vector(c["text"])} for c in course_chunks("course")]
    vector_retrieval.VectorStore.build(chunks).save(vector_retrieval.index_dir("course", tmp_path / "idx"))
    return str(tmp_path / "idx")


def test_open_session_and_answer_three_sample_questions(indexed):
    session = open_session(doc_id="course", index_root=indexed)
    factual = session.ask("How does a binary search tree keep its keys ordered?")
    multi = session.ask("Compare breadth-first search and depth-first search.")
    unrelated = session.ask("What is a good recipe for chocolate chip cookies?")

    assert factual["pages"] == [13]
    assert multi["pages"] == [17, 18]
    assert not unrelated["found"] and unrelated["pages"] == []
    # 3 questions -> 3 query embeddings + 3 generations; the document is never re-embedded
    assert sum(c.embed_calls for c in StubGoogleClient.instances) == 3
    assert sum(c.generate_calls for c in StubGoogleClient.instances) == 3


def test_cli_repl_end_to_end_with_429(indexed):
    out, lines = [], iter(["What is a heap priority queue?", "What is a heap priority queue?", "exit"])
    session = open_session(doc_id="course", index_root=indexed)
    for client in StubGoogleClient.instances:
        client.fail_next_generate = True  # whichever client generates, the first call is a 429
    code = cli.main(["--doc-id", "course", "--index-root", indexed],
                    session_factory=lambda **kw: session, input_fn=lambda p: next(lines), out=out.append)
    text = "\n".join(out)
    assert code == 0 and RATE_LIMIT_MESSAGE in text and "Sources: Page 15" in text


def test_missing_key_stops_startup_cleanly(indexed, monkeypatch, capsys):
    monkeypatch.delenv("GEMINI_API_KEY")
    assert cli.main(["--doc-id", "course", "--index-root", indexed]) == 1
    assert capsys.readouterr().err.startswith("ERROR: GEMINI_API_KEY is not set")


def test_missing_index_stops_startup_cleanly(indexed, capsys):
    assert cli.main(["--doc-id", "nope", "--index-root", indexed]) == 1
    assert "ERROR: No saved index" in capsys.readouterr().err


def test_real_story3_and_story4_errors_are_recognised():
    from gemini_embeddings import TransientApiError
    from vector_retrieval import RetrievalError

    assert friendly_error(TransientApiError("Gemini API rate limit reached (429)")) == RATE_LIMIT_MESSAGE
    assert friendly_error(RetrievalError("Gemini API rate limit reached (429). Still failing after 3 retries.")) == RATE_LIMIT_MESSAGE
