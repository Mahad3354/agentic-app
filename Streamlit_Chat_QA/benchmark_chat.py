"""Run three live Q&A cases and one selected-document summary using two PDFs."""
import argparse
from pathlib import Path
from time import perf_counter
from dotenv import load_dotenv
from document_registry import DemoIndex, validate_uploads
from chat_adapters import create_service

class Upload:
    def __init__(self, path):
        self.path = Path(path)
        self.name = self.path.name
    def getvalue(self):
        return self.path.read_bytes()

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('pdf1'); parser.add_argument('pdf2')
    parser.add_argument('question1'); parser.add_argument('question2'); parser.add_argument('question3')
    args = parser.parse_args()
    load_dotenv()
    backend = DemoIndex()
    docs = validate_uploads([Upload(args.pdf1), Upload(args.pdf2)])
    if docs[0].id == docs[1].id:
        parser.error('Choose two distinct PDFs.')
    for doc in docs: backend.ingest(doc)
    service = create_service(backend)
    passed = True
    for question, scope in [(args.question1,docs[0].id),(args.question2,docs[1].id),(args.question3,None)]:
        start=perf_counter(); reply=service.ask(question,scope); elapsed=perf_counter()-start
        ok=reply.status=='ok' and bool(reply.sources) and elapsed<=15
        passed &= ok
        print(f'{"PASS" if ok else "FAIL"} | {elapsed:.2f}s | {question}\n{reply.text}\nSources: {reply.sources}\n')
    start=perf_counter(); reply=service.summary(docs[0].id)
    print(f'Summary ({perf_counter()-start:.2f}s): {reply.text}')
    passed &= reply.status=='ok'
    print('PASS' if passed else 'FAIL')
    print('Demo keyword retrieval only; production RetrieverAgent not benchmarked.')
    return 0 if passed else 1
if __name__=='__main__':
    raise SystemExit(main())
