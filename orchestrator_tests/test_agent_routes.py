"""Subtask 4 - one test per agent route plus ambiguous/unclear input (Gemini mocked).

question -> Retriever agent (+ grounding check), summarize -> Summarizer agent (+ grounding check),
quiz -> Quiz agent, grounding check chained, ambiguous -> one Gemini call, unclear -> clarifying question.
"""

from fakes_orch import ScriptedClassifier


def test_question_goes_to_the_retriever_agent(orch, fakes):
    turn = orch.handle("What is the TCP three-way handshake?")
    assert (turn.intent, turn.agent, turn.route) == ("question", "retriever", "keywords")
    assert turn.badge == "Using: Retriever agent"
    assert fakes.retriever.calls == [("What is the TCP three-way handshake?", None)]
    assert "SYN" in turn.text and turn.sources == [{"document_name": "Computer Networks.pdf", "page_number": 1}]
    assert fakes.classifier.calls == []  # keywords were enough: no Gemini routing call


def test_summarize_goes_to_the_summarizer_agent(orch, fakes):
    turn = orch.handle("Summarize Data Structures.pdf")
    assert (turn.intent, turn.agent, turn.badge) == ("summarize", "summarizer", "Using: Summarizer agent")
    assert fakes.summarizer.calls == [("Data Structures.pdf", None)]
    assert "stack" in turn.text and fakes.retriever.calls == [] and fakes.quiz.calls == []


def test_quiz_goes_to_the_quiz_agent(orch, fakes):
    turn = orch.handle("Quiz me on Computer Networks")
    assert (turn.intent, turn.agent, turn.badge) == ("quiz", "quiz", "Using: Quiz agent")
    assert fakes.quiz.calls == [("Computer Networks.pdf", None, 5)]
    assert turn.text.count("A) a") == 5 and "Answers:" in turn.text
    assert turn.grounding is None  # quiz checks its own citations


def test_grounding_check_runs_after_question_and_summary(orch, fakes):
    q = orch.handle("What is the TCP three-way handshake?")
    s = orch.handle("Give me a summary of Data Structures")
    assert [a for a, _ in fakes.checker.calls] == [q.text, s.text]
    assert q.grounding["grounded"] is True and s.grounding["grounded"] is True


def test_ungrounded_answer_gets_a_warning(services, fakes):
    from orchestrator import orchestrator_from_services

    fakes.checker.grounded = False
    turn = orchestrator_from_services(services).handle("What is the TCP three-way handshake?")
    assert turn.grounding["grounded"] is False and "may not be supported" in turn.text


def test_ambiguous_input_uses_one_gemini_call(services, fakes):
    from orchestrator import orchestrator_from_services

    services.classifier = ScriptedClassifier("quiz")
    turn = orchestrator_from_services(services).handle("TCP handshake and UDP")  # no keyword at all
    assert (turn.intent, turn.route, turn.agent) == ("quiz", "gemini", "quiz")
    assert len(services.classifier.calls) == 1 and turn.gemini_calls >= 1


def test_unclear_input_asks_a_clarifying_question(orch, fakes):
    fakes.classifier.labels = ["unclear"]
    turn = orch.handle("hmm, the networks thing")
    assert turn.needs_input and turn.intent is None and turn.agent is None
    assert turn.text.startswith("Do you want me to answer a question, summarize a document or make a quiz?")
    assert fakes.retriever.calls == fakes.quiz.calls == fakes.summarizer.calls == []
