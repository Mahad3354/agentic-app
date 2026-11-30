"""JSON quiz format: parsing and checking Gemini's reply."""

import json

import pytest

from fakes_quiz import make_reply
from quiz_agent.schema import QUIZ_JSON_SCHEMA, QuizFormatError, parse_quiz

SOURCES = {
    "S1": {"document_name": "Data Structures.pdf", "page_number": 1, "chunk_id": "ds_p1_c0"},
    "S2": {"document_name": "Computer Networks.pdf", "page_number": 3, "chunk_id": "cn_p3_c0"},
}


def one(**fields):
    q = {"question": "What does LIFO mean?", "options": ["Last in, first out", "First in, first out", "Random", "Sorted"],
         "answer": "A", "explanation": "A stack removes the newest item first.", "source_id": "S1"}
    q.update(fields)
    return json.dumps({"questions": [q]})


def test_valid_reply_is_parsed_into_questions():
    questions, dropped = parse_quiz(make_reply(["S1", "S2"], n=5), SOURCES, limit=5)
    assert len(questions) == 5 and dropped == 0
    q = questions[0]
    assert q.number == 1 and list(q.options) == ["A", "B", "C", "D"]
    assert q.answer == "A" and q.answer_text == q.options["A"]
    assert q.source == SOURCES["S1"] and questions[1].source == SOURCES["S2"]
    assert set(q.to_dict()) == {"number", "question", "options", "answer", "answer_text", "explanation", "source"}


def test_code_fences_are_ignored():
    assert parse_quiz("```json\n" + one() + "\n```", SOURCES, 5)[0]


@pytest.mark.parametrize("answer, letter", [("A", "A"), ("b", "B"), ("C)", "C"), ("D. Sorted", "D"),
                                            (0, "A"), ("First in, first out", "B")])
def test_answer_forms_are_normalised(answer, letter):
    assert parse_quiz(one(answer=answer), SOURCES, 5)[0][0].answer == letter


def test_option_letter_prefixes_are_removed():
    q = parse_quiz(one(options=["A) Last in, first out", "B) First in, first out", "C. Random", "D) Sorted"]), SOURCES, 5)[0][0]
    assert q.options["A"] == "Last in, first out"


def test_explanation_is_one_line_and_short():
    q = parse_quiz(one(explanation="Line one\nline two " + "x" * 300), SOURCES, 5)[0][0]
    assert "\n" not in q.explanation and len(q.explanation) <= 200


@pytest.mark.parametrize("bad", [
    {"options": ["a", "b", "c"]},                 # 3 options
    {"options": ["a", "b", "c", "d", "e"]},       # 5 options
    {"options": ["same", "Same", "x", "y"]},      # duplicate options
    {"answer": "E"},                              # no such option
    {"explanation": " "},                         # no explanation
    {"source_id": "S9"},                          # a source we never sent
    {"question": ""},
])
def test_invalid_question_is_dropped(bad):
    reply = json.dumps({"questions": [json.loads(one())["questions"][0],
                                      {**json.loads(one(question="Second?"))["questions"][0], **bad}]})
    questions, dropped = parse_quiz(reply, SOURCES, 5)
    assert len(questions) == 1 and dropped == 1


def test_duplicate_questions_are_dropped():
    reply = json.dumps({"questions": json.loads(one())["questions"] * 2})
    assert parse_quiz(reply, SOURCES, 5) [1] == 1


def test_limit():
    questions, dropped = parse_quiz(make_reply(["S1"], n=7), SOURCES, limit=5)
    assert len(questions) == 5 and dropped == 2


@pytest.mark.parametrize("reply, msg", [
    ("not json at all", "not valid JSON"),
    ('{"questions": [', "not valid JSON"),
    ('{"quiz": []}', "no 'questions' list"),
    ('{"questions": [{"question": "x"}]}', "no valid question"),
    ("", "not valid JSON"),
])
def test_malformed_reply_raises(reply, msg):
    with pytest.raises(QuizFormatError, match=msg):
        parse_quiz(reply, SOURCES, 5)


def test_schema_requires_every_field():
    item = QUIZ_JSON_SCHEMA["properties"]["questions"]["items"]
    assert set(item["required"]) == {"question", "options", "answer", "explanation", "source_id"}
    assert item["properties"]["options"]["minItems"] == item["properties"]["options"]["maxItems"] == 4
