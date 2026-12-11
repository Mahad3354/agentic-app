"""SUBTASK 3 - The optional "Using: Quiz agent" indicator for the UI.

In the Streamlit chat page:

    from orchestrator.ui import render_agent_badge, render_sources
    result = orchestrator.handle(prompt, document=selected_doc)
    with st.chat_message("assistant"):
        render_agent_badge(st, result, show=st.session_state.get("show_agent", True))
        st.markdown(result.text)
        render_sources(st, result)
"""

from __future__ import annotations


def badge_text(result) -> str | None:
    if result.needs_input:
        return "Need a bit more information"
    return result.badge


def render_agent_badge(st, result, show: bool = True) -> str | None:
    """Show the chosen agent above the reply (st.caption works in every Streamlit version)."""
    text = badge_text(result)
    if show and text:
        st.caption(f"🤖 {text}")
    return text if show else None


def render_sources(st, result) -> None:
    g = result.grounding
    if g is not None and "status" in g:  # hallucination check: coloured status + cited pages
        from grounding_check.display import render_grounding

        render_grounding(st, g, retrieved_pages=result.sources)
        return
    if result.sources:
        pages = ", ".join(f"{s['document_name']} p.{s['page_number']}" for s in result.sources)
        st.caption(f"Sources: {pages}")
    if g is not None and g.get("grounded") is False:
        st.caption("⚠️ Some sentences could not be matched to your documents.")
