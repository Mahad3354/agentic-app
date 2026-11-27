import argparse
import tempfile
import time
from .agent import SummarizerAgent, RATE_MESSAGE
from .gemini import make_generator

def main():
    p = argparse.ArgumentParser()
    p.add_argument('pdf')
    args = p.parse_args()
    from pypdf import PdfReader
    pages = PdfReader(args.pdf).pages
    if len(pages) != 20:
        p.error('Provide a PDF with exactly 20 pages.')
    start = time.perf_counter()
    chunks = [page.extract_text() or '' for page in pages]
    if not any(t.strip() for t in chunks):
        p.error('PDF contains no extractable text.')
    generator = make_generator()
    calls = 0
    def counted(prompt):
        nonlocal calls
        calls += 1
        return generator(prompt)
    with tempfile.TemporaryDirectory() as cache:
        agent = SummarizerAgent(counted, cache_dir=cache)
        summary = agent.summarize_document(args.pdf, chunks)
    elapsed = time.perf_counter() - start
    words = len(summary.split())
    passed = elapsed <= 20 and 0 < calls <= 5 and 150 <= words <= 250 and summary != RATE_MESSAGE
    print(summary)
    print(f'Pages: 20 | Time: {elapsed:.2f}s | API calls: {calls} | Words: {words}')
    print('PASS' if passed else 'FAIL')
    return 0 if passed else 1

if __name__ == '__main__':
    raise SystemExit(main())
