"""Connects the UI to the agents from the earlier stories.

  RealBackend  - your library (data/library) + retriever, Q&A, quiz agent, grounding check
  DemoBackend  - canned content for a demo without an API key or library (clearly labelled)

Every method returns plain dicts:
  ask        -> {"answer", "citations": [{"document_name", "page_number"}], "grounding": {...} | None}
  summarize  -> {"summary", "citations"}
  make_quiz  -> {"status", "message", "questions": [{number, question, options, answer, answer_text,
                                                       explanation, source: {document_name, page_number}}]}
"""

from __future__ import annotations

from typing import Optional

NOT_FOUND = "This information is not contained in the document."
SUMMARY_SYSTEM = """You summarise a student's course document. Use ONLY the given passages.
Write 5-8 short bullet points covering the main ideas, in simple English.
End each bullet with the page it came from, like [Page 3]. If the passages are empty, say so."""


class BackendError(Exception):
    pass


class RealBackend:
    def __init__(self, library, retriever, generate, quiz, checker=None):
        self.library, self.retriever, self.generate, self.quiz, self.checker = library, retriever, generate, quiz, checker
        self.demo = False

    @classmethod
    def from_env(cls, library_dir=None) -> "RealBackend":
        try:
            from gemini_embeddings import load_settings
            from multi_ingest import DEFAULT_LIBRARY_DIR, Library
            from qa_cli.answer import gemini_generator
            from quiz_agent import QuizAgent, gemini_quiz_generator
            from retriever_agent import RetrieverAgent, gemini_query_embedder
        except ImportError as exc:
            raise BackendError(f"Missing package from an earlier story: {exc.name}") from None
        settings = load_settings()  # raises ConfigError when GEMINI_API_KEY is missing
        library = Library.open(library_dir or DEFAULT_LIBRARY_DIR)
        try:  # SCRUM-53: all calls through the one resilient wrapper (retries + cache), when present
            from resilience import shared_client

            sdk = shared_client()
            embed = sdk.query_embedder()
        except ImportError:
            sdk, embed = None, gemini_query_embedder(settings)
        generate = gemini_generator(settings, sdk_client=sdk)
        quiz = QuizAgent(library, gemini_quiz_generator(settings, sdk_client=sdk),
                         retriever=RetrieverAgent(library, embed, top_k=8))
        checker = None
        try:  # Hallucination check story, when present
            from grounding_check import VerifiedQuiz, checker_from_settings

            checker = checker_from_settings(settings)
            quiz = VerifiedQuiz(quiz, checker, library)
        except ImportError:
            pass
        return cls(library, RetrieverAgent(library, embed), generate, quiz, checker)

    def documents(self) -> list[str]:
        return sorted({info["document_name"] for info in self.library.documents.values()})

    def ask(self, question: str, document: Optional[str] = None) -> dict:
        from qa_cli.answer import generate_grounded_answer

        found = self.retriever.retrieve(question, doc_filter=document or None)
        if not found.found:
            return {"answer": NOT_FOUND, "citations": [], "grounding": None}
        result = generate_grounded_answer(question, found.chunks, generate=self.generate)
        citations = []
        for page in result.get("pages") or []:
            chunk = next((c for c in found.chunks if c.get("page_number") == page), None)
            if chunk:
                citations.append({"document_name": chunk["document_name"], "page_number": page})
        grounding = None
        if self.checker is not None and result.get("found"):
            grounding = self.checker.check(result["answer"], found.chunks)
            citations = grounding.get("cited_pages") or citations
        return {"answer": result["answer"], "citations": citations, "grounding": grounding}

    def summarize(self, document: str, max_chunks: int = 12) -> dict:
        chunks = [c for c in self.library.chunks if c.get("document_name") == document]
        chunks.sort(key=lambda c: (c.get("page_number", 0), c.get("chunk_id", "")))
        if not chunks:
            return {"summary": "This document has no text to summarise.", "citations": []}
        step = max(1, len(chunks) // max_chunks)  # spread over the whole document
        picked = chunks[::step][:max_chunks]
        passages = "\n\n".join(f"[Page {c['page_number']}]\n{c['text']}" for c in picked)
        summary = self.generate(SUMMARY_SYSTEM, f"Document: {document}\n\nPassages:\n{passages}")
        return {"summary": summary, "citations": [{"document_name": document, "page_number": c["page_number"]}
                                                  for c in picked]}

    def make_quiz(self, document: str, num_questions: int = 5) -> dict:
        result = self.quiz.generate_quiz(document=document, num_questions=num_questions)
        data = result.to_dict()
        return {"status": data["status"], "message": data.get("message", ""), "questions": data["questions"]}


class DemoBackend:
    """Fixed content so the UI can be shown without an API key (labelled 'Demo mode' in the app)."""

    demo = True
    DOC = "Computer Networks (demo).pdf"
    PAGES = {1: "TCP opens a connection with a three-way handshake: SYN, SYN-ACK, ACK. TCP is reliable.",
             2: "UDP is connectionless; it does not guarantee delivery or order. It is used for DNS and video calls.",
             3: "IP addresses identify hosts; routers forward packets using the destination IP address."}

    def documents(self) -> list[str]:
        return [self.DOC]

    def ask(self, question: str, document: Optional[str] = None) -> dict:
        words = set((question or "").lower().split())
        for page, text in self.PAGES.items():
            if words & set(text.lower().replace(";", " ").replace(":", " ").replace(".", " ").split()) - {"is", "the", "a"}:
                return {"answer": f"{text} [Page {page}]",
                        "citations": [{"document_name": self.DOC, "page_number": page}],
                        "grounding": {"status": "Grounded", "score": 1.0,
                                      "cited_pages": [{"document_name": self.DOC, "page_number": page}]}}
        return {"answer": NOT_FOUND, "citations": [], "grounding": None}

    def summarize(self, document: str) -> dict:
        return {"summary": "\n".join(f"- {t} [Page {p}]" for p, t in self.PAGES.items()),
                "citations": [{"document_name": self.DOC, "page_number": p} for p in self.PAGES]}

    def make_quiz(self, document: str, num_questions: int = 5) -> dict:
        bank = [
            ("Which packets make up the TCP handshake?", {"A": "SYN, SYN-ACK, ACK", "B": "GET, POST", "C": "ARP, RARP",
                                                          "D": "HELLO, BYE"}, "A", 1),
            ("Which protocol is connectionless?", {"A": "TCP", "B": "UDP", "C": "HTTP", "D": "FTP"}, "B", 2),
            ("What do routers use to forward packets?", {"A": "Port number", "B": "MAC address only",
                                                         "C": "Destination IP address", "D": "File name"}, "C", 3),
        ]
        questions = [{"number": n, "question": q, "options": o, "answer": a, "answer_text": o[a],
                      "explanation": f"Page {p} says so.", "source": {"document_name": self.DOC, "page_number": p}}
                     for n, (q, o, a, p) in enumerate(bank[:num_questions], start=1)]
        status = "ok" if len(questions) == num_questions else "smaller"
        message = "" if status == "ok" else f"The demo document only has enough content for {len(questions)} questions."
        return {"status": status, "message": message, "questions": questions}
