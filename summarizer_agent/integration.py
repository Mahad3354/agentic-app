from retriever_agent.agent import RetrieverAgent
from summarizer_agent.agent import SummarizerAgent
from summarizer_agent.gemini import make_generator


def create_summarizer():

    retriever = RetrieverAgent.from_library()

    def retrieve_chunks(topic):

        result = retriever.retrieve(topic)

        if not result.found:
            return []

        chunks = []

        for chunk in result.chunks:
            chunks.append({
                "text": chunk["text"],
                "page": chunk["page_number"],
                "document_name": chunk["document_name"]
            })

        return chunks

    agent = SummarizerAgent(
        generate=make_generator(),
        retrieve=retrieve_chunks
    )

    return agent