"""SUBTASK 3 (SCRUM-86) - friendly messages in Streamlit (no stack traces).

    from resilience.ui import show_outcome, setup_banner
    setup_banner(st)                      # top of the page: setup guide if the key is missing
    outcome = run_agent("Quiz agent", ...)
    if not show_outcome(st, outcome): return
"""

from __future__ import annotations

from .errors import SETUP_GUIDE
from .isolation import AgentOutcome


def show_outcome(st, outcome: AgentOutcome) -> bool:
    """Shows the message for a failed outcome. Returns True when the outcome is OK."""
    if outcome.ok:
        return True
    if outcome.needs_setup:
        st.error("🔑 " + outcome.message.splitlines()[0])
        if "\n" in outcome.message:
            st.code("\n".join(outcome.message.splitlines()[1:]), language=None)
    elif outcome.is_rate_limit:
        st.warning("⏳ " + outcome.message)
    else:
        st.error("⚠️ " + outcome.message)
    return False


def setup_banner(st, client=None) -> bool:
    """Shows the API-key setup guide when no key is configured. Returns True when the key is set."""
    if client is None:
        from .wrapper import shared_client

        client = shared_client()
    if client.has_key:
        return True
    st.error("🔑 Gemini API key not set up")
    st.code("\n".join(SETUP_GUIDE.splitlines()[1:]), language=None)
    return False
