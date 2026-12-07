"""SUBTASK 1b - Local similarity pre-check (no API call).
 updated
Every sentence of the answer is compared with every retrieved chunk: the share of
the sentence's content words that appear in the chunk. The best chunk gives the
sentence's page. Coverage = supported sentences / checked sentences.

    coverage >= 0.8  Grounded      >= 0.4  Partially grounded      else  Not grounded

clear_cut tells the checker whether Gemini is needed (mode "uncertain").
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Sequence

from .config import GROUNDED, NOT_CHECKED, NOT_GROUNDED, PARTIAL, GroundingConfig

STOP = set("""a an the and or but of to in on at by for with from as is are was were be been being it its this
that these those there here which who whom what when where why how not no can could should would may might will
shall do does did has have had into than then so such also very more most other some any each their they them
your you our we his her him she he one two""".split())
REFUSALS = ("not contained in the document", "couldn't find anything", "could not find anything",
            "no relevant content", "not in your documents", "not enough content")


def content_words(text: str) -> set[str]:
    return {w for w in re.findall(r"[a-z0-9][a-z0-9\-]*", (text or "").lower()) if len(w) > 2 and w not in STOP}


def sentences(answer: str) -> list[str]:
    text = re.sub(r"\[[^\]]*\]", " ", answer or "")  # drop [Page 3] / [Data Structures.pdf, p.2] citations
    text = re.sub(r"^\s*[-*•]\s*", "", text, flags=re.M)  # bullet markers
    return [" ".join(s.split()) for s in re.split(r"(?<=[.!?])\s+|\n+", text) if s.strip()]


def is_refusal(answer: str) -> bool:
    low = (answer or "").lower()
    return any(p in low for p in REFUSALS)


@dataclass
class SentenceMatch:
    sentence: str
    overlap: float  # 0-1 share of the sentence's words found in its best chunk
    chunk: dict = field(default_factory=dict)


@dataclass
class LexicalReport:
    status: str
    coverage: float
    matches: list = field(default_factory=list)  # SentenceMatch for every checked sentence
    clear_cut: bool = False
    reason: str = ""


def cited_pages(chunks: Sequence[dict]) -> list[dict]:
    out = []
    for c in chunks:
        page = {"document_name": c.get("document_name", ""), "page_number": c.get("page_number")}
        if page not in out:
            out.append(page)
    return out


def lexical_check(answer: str, chunks: Sequence[dict], config: GroundingConfig = GroundingConfig()) -> LexicalReport:
    if is_refusal(answer):
        return LexicalReport(NOT_CHECKED, 1.0, clear_cut=True,
                             reason="The answer says the information is not in your documents: nothing to verify.")
    chunk_words = [(c, content_words(c.get("text", ""))) for c in chunks]
    matches = []
    for s in sentences(answer):
        words = content_words(s)
        if len(words) < 3:
            continue  # too short to judge ("Yes.", "In short:")
        best, best_overlap = {}, 0.0
        for c, cw in chunk_words:
            overlap = len(words & cw) / len(words)
            if overlap > best_overlap:
                best, best_overlap = c, overlap
        matches.append(SentenceMatch(s, round(best_overlap, 3), best))

    report = LexicalReport(NOT_CHECKED, 1.0, matches)
    if not matches:
        report.clear_cut, report.reason = True, "The answer has no checkable statement."
        return report
    supported = [m for m in matches if m.overlap >= config.sentence_supported]
    report.coverage = round(len(supported) / len(matches), 3)
    if report.coverage >= config.grounded_coverage:
        report.status = GROUNDED
    elif report.coverage >= config.partial_coverage:
        report.status = PARTIAL
    else:
        report.status = NOT_GROUNDED
    strongest = max(m.overlap for m in matches)
    weakest = min(m.overlap for m in matches)
    # clear-cut: every sentence strongly matches, or nothing even weakly matches
    report.clear_cut = (report.coverage == 1.0 and weakest >= 0.8) or strongest < 0.2
    report.reason = f"{len(supported)} of {len(matches)} sentences match the source text."
    return report
