"""SCRUM-88 - the Streamlit app: Chat, Summary and Quiz tabs.   Start:  streamlit run app.py"""

from __future__ import annotations

import streamlit as st

from .backend import DemoBackend, RealBackend
from .logic import badge_markdown, citations_line, format_citation, grounding_status, option_labels, score_quiz

INSTRUCTIONS = """**How to use**
1. Add PDFs first (command line): `py -m multi_ingest add "file.pdf"`
2. **Chat** – ask a question about your documents.
3. **Summary** – pick a document and get the key points.
4. **Quiz** – pick a document, generate a quiz, answer, then submit to see your score.

Every answer shows its pages and a grounding badge:
✅ Grounded · ⚠️ Partially grounded · ❌ Not grounded · ℹ️ Not checked"""


# ---- helpers -------------------------------------------------------------------------------------
def safe(label: str, fn, *args, **kwargs):
    """(ok, value, message). Uses the SCRUM-53 wrapper's run_agent when it is in the repo."""
    try:
        from resilience import run_agent

        outcome = run_agent(label, fn, *args, **kwargs)
        return outcome.ok, outcome.value, outcome.message
    except ImportError:
        pass
    try:
        return True, fn(*args, **kwargs), ""
    except Exception as exc:  # no stack trace for the student
        text = str(exc)
        if "GEMINI_API_KEY" in text:
            return False, None, "Gemini API key not set up: add GEMINI_API_KEY=your-key to the .env file and restart."
        if "429" in text or "RESOURCE_EXHAUSTED" in text:
            return False, None, "Free-tier limit reached, please wait a minute."
        return False, None, f"The {label} could not finish ({type(exc).__name__}). Please try again."


def get_backend():
    """Backend from session state (tests / demo) or the real agents. Falls back to demo with a note."""
    if "backend" in st.session_state:
        return st.session_state["backend"]
    ok, backend, message = safe("app setup", RealBackend.from_env)
    if not ok:
        st.session_state["setup_problem"] = message
        backend = DemoBackend()
    st.session_state["backend"] = backend
    return backend


def show_citations(citations, key: str):
    if not citations:
        return
    st.caption("Sources: " + citations_line(citations))
    with st.expander("Show cited pages"):
        for c in citations:
            st.markdown(format_citation(c))


def show_answer(item: dict, key: str):
    st.markdown(item["answer"])
    st.markdown(badge_markdown(item.get("grounding")))
    show_citations(item.get("citations"), key)


# ---- tabs ----------------------------------------------------------------------------------------
def chat_tab(backend, document):
    st.subheader("Ask about your documents")
    history = st.session_state.setdefault("chat", [])
    for i, item in enumerate(history):
        with st.chat_message("user"):
            st.markdown(item["question"])
        with st.chat_message("assistant"):
            if item.get("error"):
                st.warning(item["error"])
            else:
                show_answer(item, f"chat{i}")
    question = st.chat_input("Type your question…")
    if question is not None:
        if not question.strip():
            st.warning("Please type a question first.")
            return
        with st.spinner("Searching your documents…"):
            ok, result, message = safe("Chat agent", backend.ask, question.strip(), document)
        history.append({"question": question.strip(), **(result or {}), "error": None if ok else message})
        st.rerun()


def summary_tab(backend, documents):
    st.subheader("Summary")
    if not documents:
        st.info("No documents yet. Add PDFs first (see the instructions on the left).")
        return
    doc = st.selectbox("Document to summarise", documents, key="summary_doc")
    if st.button("Summarise", key="summarise", type="primary"):
        with st.spinner(f"Summarising {doc}…"):
            ok, result, message = safe("Summary agent", backend.summarize, doc)
        st.session_state["summary"] = {"doc": doc, "ok": ok, "result": result, "message": message}
    data = st.session_state.get("summary")
    if data:
        if not data["ok"]:
            st.warning(data["message"])
        else:
            st.markdown(f"**{data['doc']}**")
            st.markdown(data["result"]["summary"])
            show_citations(data["result"].get("citations"), "summary")


def quiz_tab(backend, documents):
    st.subheader("Quiz")
    if not documents:
        st.info("No documents yet. Add PDFs first (see the instructions on the left).")
        return
    left, right = st.columns([3, 1])
    doc = left.selectbox("Document for the quiz", documents, key="quiz_doc")
    count = right.number_input("Questions", min_value=1, max_value=10, value=5, key="quiz_count")
    if st.button("Generate quiz", key="generate_quiz", type="primary"):
        with st.spinner("Writing questions from your document…"):
            ok, quiz, message = safe("Quiz agent", backend.make_quiz, doc, int(count))
        st.session_state.pop("quiz_score", None)
        st.session_state["quiz"] = quiz if ok else {"status": "error", "message": message, "questions": []}
        st.session_state["quiz_round"] = st.session_state.get("quiz_round", 0) + 1

    quiz = st.session_state.get("quiz")
    if not quiz:
        return
    if quiz.get("message"):
        (st.warning if quiz["status"] in ("error", "not_enough_content") else st.info)(quiz["message"])
    questions = quiz.get("questions") or []
    if not questions:
        return
    rnd = st.session_state.get("quiz_round", 0)
    with st.form(f"quiz_form_{rnd}"):
        for q in questions:
            st.markdown(f"**{q['number']}. {q['question']}**")
            st.radio("Your answer", option_labels(q), index=None, key=f"q{rnd}_{q['number']}",
                     label_visibility="collapsed")
        submitted = st.form_submit_button("Submit answers", type="primary")
    if submitted:
        answers = {q["number"]: st.session_state.get(f"q{rnd}_{q['number']}") for q in questions}
        st.session_state["quiz_score"] = score_quiz(questions, answers)
    score = st.session_state.get("quiz_score")
    if score:
        st.metric("Your score", score.label)
        if score.unanswered:
            st.caption(f"{score.unanswered} question(s) left blank (counted as wrong).")
        for r in score.results:
            icon = "✅" if r.is_correct else "❌"
            with st.container(border=True):
                st.markdown(f"{icon} **{r.number}. {r.question}**")
                if not r.is_correct:
                    st.markdown(f"Your answer: {r.your_answer or '—'} {r.your_answer_text}")
                st.markdown(f"Correct answer: **{r.correct_answer}) {r.correct_answer_text}**")
                if r.explanation:
                    st.caption(r.explanation)
                st.caption(format_citation(r.citation))


# ---- page ----------------------------------------------------------------------------------------
def main():
    st.set_page_config(page_title="Study Copilot", page_icon="📚", layout="wide")
    backend = get_backend()
    with st.sidebar:
        st.title("📚 Study Copilot")
        st.markdown(INSTRUCTIONS)
        if getattr(backend, "demo", False):
            st.warning("Demo mode: showing sample content. "
                       + st.session_state.get("setup_problem", "Your library or API key is not set up."))
        ok, documents, message = safe("document list", backend.documents)
        documents = documents if ok else []
        if not ok:
            st.error(message)
        st.markdown(f"**Documents ({len(documents)})**")
        for d in documents:
            st.markdown(f"- {d}")
        choice = st.selectbox("Chat searches in", ["All documents", *documents], key="chat_scope")
    document = None if choice == "All documents" else choice

    chat, summary, quiz = st.tabs(["💬 Chat", "📝 Summary", "🧠 Quiz"])
    with chat:
        chat_tab(backend, document)
    with summary:
        summary_tab(backend, documents)
    with quiz:
        quiz_tab(backend, documents)


__all__ = ["main", "grounding_status"]
