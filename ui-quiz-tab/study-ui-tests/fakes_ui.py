"""Fake backend: canned answers, records calls, can fail on purpose. No Gemini calls."""

DOC = "Computer Networks.pdf"
QUESTIONS = [
    {"number": 1, "question": "Which packets form the TCP handshake?",
     "options": {"A": "SYN, SYN-ACK, ACK", "B": "GET, POST", "C": "ARP", "D": "PING"}, "answer": "A",
     "answer_text": "SYN, SYN-ACK, ACK", "explanation": "Page 1 lists the three packets.",
     "source": {"document_name": DOC, "page_number": 1, "chunk_id": "cn_p1_c0"}},
    {"number": 2, "question": "Which protocol is connectionless?",
     "options": {"A": "TCP", "B": "UDP", "C": "HTTP", "D": "FTP"}, "answer": "B", "answer_text": "UDP",
     "explanation": "Page 2: UDP has no connection.",
     "source": {"document_name": DOC, "page_number": 2, "chunk_id": "cn_p2_c0"}},
]


class FakeBackend:
    demo = False

    def __init__(self, grounding="Grounded", fail=()):
        self.grounding, self.fail, self.calls = grounding, set(fail), []

    def _check(self, name):
        self.calls.append(name)
        if name in self.fail:
            raise RuntimeError(f"{name} broke")

    def documents(self):
        self._check("documents")
        return [DOC, "Data Structures.pdf"]

    def ask(self, question, document=None):
        self._check("ask")
        return {"answer": f"TCP uses a three-way handshake [Page 1]. (asked: {question})",
                "citations": [{"document_name": DOC, "page_number": 1}],
                "grounding": {"status": self.grounding, "score": 1.0}}

    def summarize(self, document):
        self._check("summarize")
        return {"summary": "- TCP is reliable [Page 1]", "citations": [{"document_name": document, "page_number": 1}]}

    def make_quiz(self, document, num_questions=5):
        self._check("make_quiz")
        return {"status": "ok", "message": "", "questions": QUESTIONS[:num_questions]}
