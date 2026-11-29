"""Local demonstration adapter, not the production RetrieverAgent/vector index."""
import re
from summarizer_agent.agent import SummarizerAgent
from summarizer_agent.gemini import make_generator
from chat_service import ChatService

STOP = set('what is are a an the of in on to and for how does do did explain tell me about from with'.split())

def terms(text):
    return set(re.findall(r'[a-z0-9]+', text.lower())) - STOP

def demo_retrieve(backend, question, doc_id=None):
    query = terms(question)
    matches = []
    for key, doc in backend.documents.items():
        if doc_id is not None and key != doc_id:
            continue
        for text, page in zip(doc.chunks, doc.chunk_pages):
            score = len(query & terms(text))
            if score:
                matches.append((score, dict(document_id=key, document_name=doc.name, page_number=page, text=text)))
    return [c for _, c in sorted(matches, key=lambda x: x[0], reverse=True)[:5]]

def create_service(backend, generate=None):
    # Lazy initialization: app can open without a key; failures become friendly errors.
    def live(prompt):
        return make_generator()(prompt)
    generate = generate or live
    summarizer = SummarizerAgent(generate)
    return ChatService(lambda q, d: demo_retrieve(backend, q, d), generate,
                       lambda d: summarizer.summarize_document(d, backend.documents[d].chunks))
