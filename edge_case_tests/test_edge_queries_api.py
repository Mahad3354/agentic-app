"""SCRUM-93 - question, API-error and malformed-output edge cases. Gemini is always mocked."""

import pytest

from edge_helpers import KEY, ScriptedGemini, quiz_json, rate_limit_error

retriever_agent = pytest.importorskip("retriever_agent")
qa_answer = pytest.importorskip("qa_cli.answer")


def test_08_unrelated_question(edge_loaded_library, edge_embed_query):
    agent = retriever_agent.RetrieverAgent(edge_loaded_library, edge_embed_query, min_score=0.3)
    found = agent.retrieve("What is the best biryani recipe in Lahore?")
    assert found.found is False and found.chunks == [] and found.message
    gemini = ScriptedGemini("I made this up")
    answer = qa_answer.generate_grounded_answer("best biryani recipe?", found.chunks, generate=gemini)
    assert answer["answer"] == "This information is not contained in the document." and answer["found"] is False
    assert gemini.calls == 0  # nothing retrieved -> Gemini is not asked to invent an answer


@pytest.mark.parametrize("question", ["", "   ", "\n\t"])
def test_09_empty_question(edge_loaded_library, edge_embed_query, question):
    agent = retriever_agent.RetrieverAgent(edge_loaded_library, edge_embed_query)
    with pytest.raises(retriever_agent.RetrieverError, match="Please type a question"):
        agent.retrieve(question)
    with pytest.raises(Exception, match="Please type a question"):
        qa_answer.generate_grounded_answer(question, [{"text": "x", "page_number": 1}], generate=ScriptedGemini())


def test_10_missing_api_key():
    config = pytest.importorskip("gemini_embeddings.config")
    for env in ({}, {"GEMINI_API_KEY": ""}, {"GEMINI_API_KEY": "   "}):
        with pytest.raises(config.ConfigError) as err:
            config.load_settings(env=env)
        assert "GEMINI_API_KEY" in str(err.value) and "aistudio.google.com/apikey" in str(err.value)
    settings = config.load_settings(env={"GEMINI_API_KEY": KEY})
    assert KEY not in repr(settings) and KEY not in str(settings)  # the key is never printed


def test_11_rate_limit_429(edge_loaded_library, tmp_path):
    errors = pytest.importorskip("qa_cli.errors")
    quiz_agent = pytest.importorskip("quiz_agent")
    message = errors.friendly_error(rate_limit_error())
    assert "limit" in message.lower() and "Traceback" not in message
    gemini = ScriptedGemini(rate_limit_error(), rate_limit_error())
    result = quiz_agent.QuizAgent(edge_loaded_library, gemini).generate_quiz(
        document="Computer Networks.pdf", num_questions=2)
    assert result.status == "error" and "limit" in result.message.lower()  # readable, no crash
    try:  # SCRUM-53 wrapper, when it is in the repo: 3 retries with backoff, then a friendly message
        from resilience import RateLimitError, ResilientGemini, WrapperConfig
    except ImportError:
        return
    from types import SimpleNamespace

    calls, sleeps = [], []

    def generate_content(**kwargs):
        calls.append(1)
        raise rate_limit_error()

    wrapper = ResilientGemini(WrapperConfig(api_key=KEY, cache_enabled=False, log_path=str(tmp_path / "app.log")),
                              sdk_client=SimpleNamespace(models=SimpleNamespace(generate_content=generate_content)),
                              sleep=sleeps.append)
    with pytest.raises(RateLimitError) as err:
        wrapper.generate_text("q")
    assert len(calls) == 4 and sleeps == [2.0, 4.0, 8.0]
    assert err.value.friendly == "Free-tier limit reached, please wait a minute and try again."


@pytest.mark.parametrize("bad_reply", ["this is not JSON at all", '{"questions": "oops"}', "```json\n{\"quest",
                                       '{"something_else": []}'])
def test_12_malformed_quiz_json(edge_loaded_library, bad_reply):
    quiz_agent = pytest.importorskip("quiz_agent")
    gemini = ScriptedGemini(bad_reply, bad_reply)
    result = quiz_agent.QuizAgent(edge_loaded_library, gemini).generate_quiz(
        document="Computer Networks.pdf", num_questions=2)
    assert result.status == "error" and result.questions == [] and result.message
    assert gemini.calls == 2  # one retry, then a clear message (no endless retries)


def test_12b_malformed_quiz_recovers_on_retry(edge_loaded_library):
    quiz_agent = pytest.importorskip("quiz_agent")
    gemini = ScriptedGemini("not json", quiz_json(2))
    result = quiz_agent.QuizAgent(edge_loaded_library, gemini).generate_quiz(
        document="Computer Networks.pdf", num_questions=2)
    assert result.ok and len(result.questions) == 2 and gemini.calls == 2


def test_12c_questions_with_wrong_option_count_are_dropped(edge_loaded_library):
    quiz_agent = pytest.importorskip("quiz_agent")
    gemini = ScriptedGemini(quiz_json(2, options=3), quiz_json(2, options=3))
    result = quiz_agent.QuizAgent(edge_loaded_library, gemini).generate_quiz(
        document="Computer Networks.pdf", num_questions=2)
    assert result.questions == [] and result.status == "error"
