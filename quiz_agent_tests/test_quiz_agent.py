"""QuizAgent: material selection, request checks, errors, result format, Gemini client."""

from types import SimpleNamespace

import pytest

from fakes_quiz import FakeLibrary, ScriptedGemini, course_chunks, labels_in, rate_limit_error
from quiz_agent import QUIZ_JSON_SCHEMA, QuizAgent, QuizError, gemini_quiz_generator
from quiz_agent.agent import ERROR, RATE_LIMIT_MESSAGE
from quiz_agent.prompt import SYSTEM_PROMPT


def test_document_quiz_needs_one_gemini_call(quiz_agent, gemini, quiz_retriever):
    quiz = quiz_agent.generate_quiz(document="data structures")  # any case, .pdf optional
    assert quiz.gemini_calls == 1 and len(gemini.calls) == 1 and quiz_retriever.calls == []


def test_topic_filtered_to_one_document(quiz_agent, quiz_retriever):
    quiz_agent.generate_quiz(document="Computer Networks.pdf", topic="routing")
    assert quiz_retriever.calls == [("routing", "Computer Networks.pdf")]


def test_long_document_is_sampled_across_its_pages():
    pages = {"Big.pdf": [f"Page {n} text about topic number {n}. " * 12 for n in range(1, 31)]}
    gemini = ScriptedGemini()
    QuizAgent(FakeLibrary(course_chunks(pages, realistic=False)), gemini, max_context_chunks=8).generate_quiz(document="Big.pdf")
    prompt = gemini.calls[0]["prompt"]
    assert len(labels_in(prompt)) == 8
    assert "page 1\n" in prompt and "page 30\n" not in prompt and "page 27\n" in prompt  # spread, not first 8


@pytest.mark.parametrize("kwargs, msg", [
    ({}, "Choose a document or type a topic"),
    ({"document": "Thermodynamics.pdf"}, "not in the library. Available: Computer Networks.pdf, Data Structures.pdf"),
    ({"document": "Data Structures.pdf", "num_questions": 0}, "between 1 and 10"),
    ({"document": "Data Structures.pdf", "num_questions": 11}, "between 1 and 10"),
])
def test_bad_requests_are_readable_and_spend_no_api_call(quiz_agent, gemini, kwargs, msg):
    with pytest.raises(QuizError, match=msg):
        quiz_agent.generate_quiz(**kwargs)
    assert gemini.calls == []


def test_empty_library():
    with pytest.raises(QuizError, match="library is empty"):
        QuizAgent(FakeLibrary([]), ScriptedGemini()).generate_quiz(document="x")


def test_topic_without_retriever(quiz_library):
    with pytest.raises(QuizError, match="need the retriever"):
        QuizAgent(quiz_library, ScriptedGemini()).generate_quiz(topic="tcp")


def test_rate_limit_gives_friendly_message(quiz_library):
    quiz = QuizAgent(quiz_library, ScriptedGemini(rate_limit_error())).generate_quiz(document="Data Structures.pdf")
    assert quiz.status == ERROR and quiz.message == RATE_LIMIT_MESSAGE and quiz.gemini_calls == 1


def test_retriever_failure_is_a_message_not_a_crash(quiz_library):
    class Broken:
        def retrieve(self, q, doc_filter=None):
            raise RuntimeError("Gemini API rate limit reached (429). Still failing after 3 retries.")

    quiz = QuizAgent(quiz_library, ScriptedGemini(), retriever=Broken()).generate_quiz(topic="tcp")
    assert quiz.status == ERROR and quiz.message == RATE_LIMIT_MESSAGE


def test_other_errors_never_show_the_key(quiz_library):
    gemini = ScriptedGemini(RuntimeError("bad key AIzaSyTESTONLY0000000000000000000abcd"))
    quiz = QuizAgent(quiz_library, gemini).generate_quiz(document="Data Structures.pdf")
    assert "AIza" not in quiz.message and "****" in quiz.message


def test_result_to_dict_is_json_ready(quiz_agent):
    import json

    d = quiz_agent.generate_quiz(document="Data Structures.pdf").to_dict()
    assert json.loads(json.dumps(d))["questions"][0]["source"]["document_name"] == "Data Structures.pdf"
    assert {"status", "message", "requested", "gemini_calls", "attempts", "total_ms", "questions"} <= set(d)


def test_timing_and_calls_are_logged(quiz_agent, caplog):
    with caplog.at_level("INFO", logger="quiz_agent"):
        quiz_agent.generate_quiz(document="Data Structures.pdf")
    assert "quiz: status=ok questions=5 calls=1" in caplog.text


# --- the real Gemini generation call, with the HTTP layer faked --------------------------
class FakeSdk:
    def __init__(self, text='{"questions": []}'):
        self.requests, self.text = [], text
        self.models = SimpleNamespace(generate_content=self._generate)

    def _generate(self, model, contents, config=None):
        self.requests.append({"model": model, "contents": contents, "config": config})
        return SimpleNamespace(text=self.text)


SETTINGS = SimpleNamespace(api_key="AIzaSyTESTONLY0000000000000000000abcd",
                           generation_model="gemini-3.5-flash-lite", timeout_seconds=30)


def test_gemini_generator_asks_for_structured_json():
    sdk = FakeSdk()
    assert gemini_quiz_generator(SETTINGS, sdk_client=sdk)(SYSTEM_PROMPT, "prompt", QUIZ_JSON_SCHEMA) == '{"questions": []}'
    req = sdk.requests[0]
    cfg = req["config"]
    assert req["model"] == "gemini-3.5-flash-lite" and req["contents"] == "prompt"
    assert cfg.response_mime_type == "application/json"
    assert (getattr(cfg, "response_json_schema", None) or cfg.response_schema) is not None
    assert cfg.system_instruction == SYSTEM_PROMPT
    assert cfg.automatic_function_calling.disable is True


def test_gemini_generator_blocked_reply_is_empty():
    assert gemini_quiz_generator(SETTINGS, sdk_client=FakeSdk(text=None))("s", "p", {}) == ""
