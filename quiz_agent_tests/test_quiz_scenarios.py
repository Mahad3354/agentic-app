"""Acceptance-criteria scenarios, with mocked Gemini replies.

Required: (1) valid JSON parsed, (2) malformed JSON handled, (3) citations present.
Plus: grounding (questions only from sent chunks), too little text, topic quiz.
"""

import json

from fakes_quiz import FakeLibrary, ScriptedGemini, course_chunks, labels_in, make_reply, make_reply_for
from quiz_agent import NOT_ENOUGH, OK, SMALLER, QuizAgent
from quiz_agent.agent import ERROR, MALFORMED_MESSAGE


# --- 1. valid JSON is parsed into a 5-question quiz ------------------------------------------
def test_1_valid_json_gives_5_complete_questions(quiz_agent, gemini):
    quiz = quiz_agent.generate_quiz(document="Data Structures.pdf")
    assert quiz.status == OK and len(quiz.questions) == 5
    for q in quiz.questions:
        assert q.question and len(q.options) == 4 and q.answer in "ABCD"
        assert q.answer_text == q.options[q.answer]
        assert q.explanation and "\n" not in q.explanation
    assert len(gemini.calls) == 1 and gemini.calls[0]["schema"]["required"] == ["questions"]


# --- 2. malformed JSON: retried once, then a clear message -------------------------------
def test_2_malformed_reply_is_retried_once_and_recovers(quiz_library):
    gemini = ScriptedGemini("Sure! Here is your quiz: {broken", make_reply_for)
    quiz = QuizAgent(quiz_library, gemini).generate_quiz(document="Data Structures.pdf")
    assert quiz.status == OK and len(quiz.questions) == 5
    assert quiz.attempts == 2 and quiz.gemini_calls == 2
    assert "could not be used" in gemini.calls[1]["prompt"]  # the retry says what went wrong


def test_2b_malformed_twice_gives_a_clear_message_not_a_crash(quiz_library):
    gemini = ScriptedGemini("not json", '{"questions": [{"question": "only a question"}]}')
    quiz = QuizAgent(quiz_library, gemini).generate_quiz(document="Data Structures.pdf")
    assert quiz.status == ERROR and quiz.message == MALFORMED_MESSAGE
    assert quiz.questions == [] and len(gemini.calls) == 2  # retried exactly once


# --- 3. citations: every question has a real document name and page ----------------------
def test_3_every_question_cites_a_chunk_that_was_sent(quiz_agent, gemini):
    quiz = quiz_agent.generate_quiz(document="Computer Networks.pdf")
    prompt = gemini.calls[0]["prompt"]
    for q in quiz.questions:
        assert set(q.source) == {"document_name", "page_number", "chunk_id"}
        assert q.source["document_name"] == "Computer Networks.pdf"
        assert f'{q.source["document_name"]}, page {q.source["page_number"]}' in prompt


def test_3b_question_citing_an_unknown_source_is_dropped(quiz_library):
    good = json.loads(make_reply(["S1"], n=4))["questions"]
    invented = {**good[0], "question": "From outside knowledge?", "source_id": "S99"}
    gemini = ScriptedGemini(json.dumps({"questions": good + [invented]}))
    quiz = QuizAgent(quiz_library, gemini).generate_quiz(document="Data Structures.pdf")
    assert quiz.status == SMALLER and len(quiz.questions) == 4
    assert all(q.question != "From outside knowledge?" for q in quiz.questions)


# --- grounding --------------------------------------------------------------------------------
def test_questions_come_only_from_the_selected_document(quiz_agent, gemini):
    quiz_agent.generate_quiz(document="Data Structures.pdf")
    prompt = gemini.calls[0]["prompt"]
    assert "Data Structures.pdf" in prompt and "Computer Networks.pdf" not in prompt
    assert "do not use outside knowledge" in gemini.calls[0]["system"].lower()


# --- too little text --------------------------------------------------------------------------
def test_short_document_gives_a_smaller_quiz():
    short = {"Notes.pdf": ["A stack is LIFO: push adds on top and pop removes the top item. " * 5,
                           "A queue is FIFO: enqueue at the rear, dequeue from the front. " * 5]}
    gemini = ScriptedGemini()
    quiz = QuizAgent(FakeLibrary(course_chunks(short, realistic=False)), gemini).generate_quiz(document="Notes.pdf")
    assert quiz.status == SMALLER and 1 <= len(quiz.questions) < 5
    assert "Write 2 multiple-choice questions" in gemini.calls[0]["prompt"]
    assert "Only 2 of 5 questions" in quiz.message


def test_tiny_document_gives_not_enough_content_without_calling_gemini():
    gemini = ScriptedGemini()
    lib = FakeLibrary(course_chunks({"Tiny.pdf": ["Just a title page."]}, realistic=False))
    quiz = QuizAgent(lib, gemini).generate_quiz(document="Tiny.pdf")
    assert quiz.status == NOT_ENOUGH and "Not enough content" in quiz.message
    assert quiz.questions == [] and gemini.calls == []


# --- topic quiz through the retriever ---------------------------------------------------------
def test_topic_quiz_uses_retriever_chunks_and_two_calls(quiz_agent, gemini, quiz_retriever):
    quiz = quiz_agent.generate_quiz(topic="TCP three-way handshake SYN")
    assert quiz.ok and quiz.gemini_calls == 2  # 1 query embedding + 1 generation
    assert quiz_retriever.calls == [("TCP three-way handshake SYN", None)]
    assert labels_in(gemini.calls[0]["prompt"])[0] == "S1"
    assert 'about "TCP three-way handshake SYN"' in gemini.calls[0]["prompt"]


def test_topic_not_in_documents_gives_not_enough_content(quiz_agent, gemini):
    quiz = quiz_agent.generate_quiz(topic="biryani recipe")
    assert quiz.status == NOT_ENOUGH and "No content about 'biryani recipe'" in quiz.message
    assert gemini.calls == []
