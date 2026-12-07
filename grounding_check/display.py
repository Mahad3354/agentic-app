"""SUBTASK 3 - Show the grounding status and cited pages with every answer.

present_answer(answer, grounding)   the text to show: a Not grounded answer is NOT presented as fact
status_line(grounding)              "✅ Grounded | Sources: Data Structures.pdf p.1, p.3"
render_grounding(st, grounding)     Streamlit: green / orange / red box + sources caption

Input: the checker's result (subtasks 1 + 2), as a dict or an object with to_dict():
    {"status": "Grounded" | "Partially grounded" | "Not grounded" | "Not checked",
     "score": 0.0-1.0 or None,
     "cited_pages": [{"document_name": "A.pdf", "page_number": 3}],
     "unsupported": ["claim the documents do not support", ...],
     "reason": "one short sentence"}
"""

from __future__ import annotations

from typing import Optional

# The 4 statuses the checker (subtasks 1 + 2) puts in its result's "status" field.
# Kept here so this file works on its own; they must match grounding_check/config.py.
GROUNDED, PARTIAL, NOT_GROUNDED, NOT_CHECKED = "Grounded", "Partially grounded", "Not grounded", "Not checked"

ICONS = {GROUNDED: "✅", PARTIAL: "⚠️", NOT_GROUNDED: "❌", NOT_CHECKED: "ℹ️"}
NOT_GROUNDED_WARNING = ("❌ Not grounded: this answer is NOT supported by your documents. "
                        "Do not rely on it; check the course material or ask again more specifically.")
PARTIAL_NOTE = "⚠️ Partially grounded: some parts are not supported by your documents (see below)."


def _as_dict(grounding) -> dict:
    if grounding is None:
        return {}
    return grounding if isinstance(grounding, dict) else grounding.to_dict()


def format_pages(pages) -> str:
    by_doc: dict[str, list] = {}
    for p in pages or []:
        by_doc.setdefault(p["document_name"], [])
        if p["page_number"] not in by_doc[p["document_name"]]:
            by_doc[p["document_name"]].append(p["page_number"])
    return "; ".join(f"{doc} p.{', '.join(str(n) for n in sorted(nums))}" for doc, nums in by_doc.items())


def status_line(grounding, retrieved_pages=None) -> str:
    """retrieved_pages: shown when the answer was not checked, so the pages are visible with every answer."""
    g = _as_dict(grounding)
    status = g.get("status", NOT_CHECKED)
    pages = format_pages(g.get("cited_pages"))
    line = f"{ICONS.get(status, '')} {status}"
    if g.get("score") is not None and status != NOT_CHECKED:
        line += f" (score {g['score']:.2f})"
    if pages:
        return f"{line} | Sources: {pages}"
    if status == NOT_CHECKED and retrieved_pages:
        return f"{line} | Retrieved pages: {format_pages(retrieved_pages)}"
    return f"{line} | Sources: none"


def present_answer(answer: str, grounding) -> str:
    """The answer as the student should see it."""
    g = _as_dict(grounding)
    status = g.get("status")
    if status == NOT_GROUNDED:
        quoted = "\n".join(f"> {line}" for line in (answer or "").splitlines())
        return f"{NOT_GROUNDED_WARNING}\n\nUnverified answer:\n{quoted}"
    if status == PARTIAL:
        unsupported = g.get("unsupported") or []
        listed = "\n".join(f"  - {u}" for u in unsupported[:5])
        return f"{answer}\n\n{PARTIAL_NOTE}" + (f"\nNot supported:\n{listed}" if listed else "")
    return answer


def render_grounding(st, grounding, show: bool = True, retrieved_pages=None) -> Optional[str]:
    """Streamlit: one coloured line with the status and the cited pages."""
    g = _as_dict(grounding)
    if not show or not g:
        return None
    line = status_line(g, retrieved_pages)
    {GROUNDED: st.success, PARTIAL: st.warning, NOT_GROUNDED: st.error}.get(g.get("status"), st.info)(line)
    if g.get("reason"):
        st.caption(g["reason"])
    return line
