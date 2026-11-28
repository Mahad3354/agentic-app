"""Subtask 1 tests - generate_grounded_answer() and the Gemini generation client."""

from types import SimpleNamespace

import pytest

from fakes_qa import ScriptedGemini, chunk
from qa_cli.answer import GenerationError, gemini_generator, generate_grounded_answer
from qa_cli.prompt import NOT_FOUND_MESSAGE, SYSTEM_PROMPT

TOP3 = [chunk(2, "Stacks are LIFO."), chunk(5, "Queues are FIFO."), chunk(9, "Heaps are trees.")]


def test_result_shape_and_one_gemini_call():
    gemini = ScriptedGemini("A stack is LIFO [Page 2].")
    r = generate_grounded_answer("What is a stack?", TOP3, generate=gemini)
    assert set(r) == {"question", "answer", "found", "pages", "sources", "chunks"}
    assert r["found"] and r["answer"] == "A stack is LIFO [Page 2]."
    assert len(gemini.calls) == 1
    system, prompt = gemini.calls[0]
    assert system == SYSTEM_PROMPT and "Question: What is a stack?" in prompt


def test_sources_are_the_pages_the_model_cited():
    r = generate_grounded_answer("q", TOP3, generate=ScriptedGemini("Stacks [Page 2] vs queues [Page 5]."))
    assert r["pages"] == [2, 5] and r["sources"] == "Sources: Pages 2, 5"


def test_invented_page_numbers_are_dropped():
    r = generate_grounded_answer("q", TOP3, generate=ScriptedGemini("Fact [Page 2]. Other [Page 44]."))
    assert r["pages"] == [2]


def test_uncited_answer_falls_back_to_retrieved_pages():
    r = generate_grounded_answer("q", TOP3, generate=ScriptedGemini("Stacks are LIFO."))
    assert r["found"] and r["pages"] == [2, 5, 9]


@pytest.mark.parametrize("reply", [NOT_FOUND_MESSAGE, "this information is not contained in the document"])
def test_not_found_reply_gives_fallback_and_no_sources(reply):
    r = generate_grounded_answer("Best pizza topping?", TOP3, generate=ScriptedGemini(reply))
    assert not r["found"] and r["answer"] == NOT_FOUND_MESSAGE
    assert r["pages"] == [] and r["sources"] == "Sources: none (not found in the document)"


def test_no_retrieved_chunks_means_not_found_without_calling_gemini():
    gemini = ScriptedGemini()
    r = generate_grounded_answer("q", [chunk(1, "   ")], generate=gemini)
    assert not r["found"] and gemini.calls == []


def test_empty_model_reply_is_a_readable_error():
    with pytest.raises(GenerationError, match="empty answer"):
        generate_grounded_answer("q", TOP3, generate=ScriptedGemini(""))


def test_empty_question_is_rejected():
    with pytest.raises(GenerationError, match="type a question"):
        generate_grounded_answer("  ", TOP3, generate=ScriptedGemini())


# --- the real Gemini generation call, with the HTTP layer faked ----------------
class FakeSdk:
    def __init__(self, text="Answer [Page 2]."):
        self.requests = []
        self.models = SimpleNamespace(generate_content=self._generate)
        self.text = text

    def _generate(self, model, contents, config=None):
        self.requests.append({"model": model, "contents": contents, "config": config})
        return SimpleNamespace(text=self.text)


SETTINGS = SimpleNamespace(api_key="AIzaSyTESTONLY0000000000000000000abcd",
                           generation_model="gemini-2.5-flash-lite", timeout_seconds=30)


def test_gemini_generator_sends_system_prompt_low_temperature_and_model():
    sdk = FakeSdk()
    generate = gemini_generator(SETTINGS, sdk_client=sdk)
    assert generate(SYSTEM_PROMPT, "Context...\n\nQuestion: q") == "Answer [Page 2]."
    req = sdk.requests[0]
    assert req["model"] == "gemini-2.5-flash-lite"
    assert req["config"].system_instruction == SYSTEM_PROMPT
    assert req["config"].temperature <= 0.3 and req["config"].max_output_tokens >= 256
    assert req["contents"].endswith("Question: q")


def test_gemini_generator_blocked_reply_becomes_empty():
    assert gemini_generator(SETTINGS, sdk_client=FakeSdk(text=None))("s", "p") == ""


def test_gemini_generator_creates_real_client_without_network():
    assert callable(gemini_generator(SETTINGS))  # constructing must not call the API
