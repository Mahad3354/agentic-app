import streamlit as st
from dotenv import load_dotenv
import os
from document_registry import DemoIndex, validate_uploads
from chat_adapters import create_service
from time import perf_counter


def main():
    load_dotenv()
    # Read configuration without displaying or logging credentials.
    api_key = os.getenv('GOOGLE_API_KEY') or os.getenv('GEMINI_API_KEY')
    st.set_page_config(page_title='Student Document Hub', page_icon='📚')
    st.title('Student Document Hub')
    st.caption('Upload up to 3 PDFs, each with a maximum of 20 pages.')
    if 'document_backend' not in st.session_state:
        # Replace with the Story 2.1 adapter when its interface is available.
        st.session_state.document_backend = DemoIndex()
    backend = st.session_state.document_backend
    st.info('Demo index and keyword retrieval; Gemini generation uses your configured API key.')
    files = st.file_uploader('Upload PDF documents', accept_multiple_files=True)
    documents = []
    valid = True
    if files:
        try:
            documents = validate_uploads(files)
        except ValueError as exc:
            st.warning(str(exc))
            valid = False
    if st.button('Ingest', disabled=not files or not valid):
        progress = st.progress(0)
        successes = 0
        for i, document in enumerate(documents):
            try:
                backend.ingest(document)
                successes += 1
            except Exception:
                st.error('A document could not be ingested. Please try again.')
            progress.progress((i+1)/len(documents))
        if successes:
            st.success(f'Ingested {successes} document(s).')
    with st.sidebar:
        st.header('Ingested documents')
        registry = backend.list_documents()
        if not registry:
            st.caption('No documents yet.')
        for doc_id, info in registry.items():
            st.write(info['name'])
            st.caption(f"Pages: {info['pages']} | Chunks: {info['chunks']}")
            if st.button('Remove', key=f'remove_{doc_id}'):
                try:
                    backend.remove(doc_id)
                except Exception:
                    st.error('Could not remove the document. Please try again.')
                else:
                    st.rerun()

    st.divider()
    st.header('Chat with your documents')
    # Page-level banner: stays visible after a rate-limit error until the next successful reply.
    banner = st.empty()
    if st.session_state.get('rate_limited'):
        banner.warning('⚠️ The Gemini API rate limit was reached. Wait a minute, then try again. '
                       'Your chat history and documents are kept.')
    registry = backend.list_documents()
    selected = st.selectbox('Document scope', [None, *registry],
                            format_func=lambda d: 'All documents' if d is None else registry[d]['name'])
    if 'chat_history' not in st.session_state:
        st.session_state.chat_history = []
    service = create_service(backend)
    def render(role, text, sources=(), status='ok'):
        with st.chat_message(role):
            if status in ('error', 'rate_limit'):
                st.warning(text)
            else:
                st.markdown(text)
            if sources:
                st.caption('Sources')
                for name, page in sources:
                    st.text(f'{name} — page {page}')
    def respond(label, operation):
        history = st.session_state.chat_history
        history.append(('user', label, (), 'ok'))
        render(*history[-1])
        start = perf_counter()
        with st.spinner('Working on your documents...'):
            reply = operation()
        history.append(('assistant', reply.text, reply.sources, reply.status))
        st.session_state.rate_limited = reply.status == 'rate_limit'
        if st.session_state.rate_limited:
            banner.warning('⚠️ The Gemini API rate limit was reached. Wait a minute, then try again. '
                           'Your chat history and documents are kept.')
        else:
            banner.empty()
        render(*history[-1])
        st.caption(f'Response time: {perf_counter()-start:.2f}s')
    for entry in st.session_state.chat_history:
        render(*entry)
    if st.button('Summarize', disabled=selected is None):
        respond('Summarize ' + registry[selected]['name'], lambda: service.summary(selected))
    question = st.chat_input('Ask a question about your documents', disabled=not registry)
    if question:
        respond(question, lambda: service.ask(question, selected))

if __name__ == '__main__':
    main()
