"""Validation and a local demo index. Replace the backend with the project's real adapter."""
from dataclasses import dataclass
from io import BytesIO
from hashlib import sha256
from pypdf import PdfReader

@dataclass(frozen=True)
class Document:
    id: str
    name: str
    pages: int
    chunks: tuple[str, ...]
    chunk_pages: tuple[int, ...] = ()


def validate_uploads(files):
    if len(files) > 3:
        raise ValueError('Upload a maximum of 3 PDF files at a time.')
    documents = []
    for file in files:
        data = file.getvalue()
        if not file.name.lower().endswith('.pdf') or not data.startswith(b'%PDF-'):
            raise ValueError(f'{file.name}: only PDF files are allowed.')
        try:
            reader = PdfReader(BytesIO(data))
            if reader.is_encrypted:
                raise ValueError('Encrypted PDF is not supported.')
            count = len(reader.pages)
            if count > 20:
                raise ValueError('PDF exceeds the 20-page limit.')
            if not count:
                raise ValueError('PDF has no pages.')
            records = [(text[i:i+1000], number) for number, page in enumerate(reader.pages, 1)
                       for text in [(page.extract_text() or '').strip()]
                       for i in range(0, len(text), 1000)]
            chunks = tuple(text for text, _ in records)
            if not chunks:
                raise ValueError('No extractable text. Use a text-based PDF.')
        except ValueError as exc:
            raise ValueError(f'{file.name}: {exc}') from None
        except Exception:
            raise ValueError(f'{file.name}: unreadable PDF.') from None
        documents.append(Document(sha256(data).hexdigest(), file.name, count, chunks, tuple(page for _, page in records)))
    return documents

class DemoIndex:
    """Session-local stub, not the production vector index."""
    def __init__(self):
        self.manifest = {}
        self.index = {}
        self.documents = {}

    def ingest(self, document):
        self.documents[document.id] = document
        self.index[document.id] = document.chunks
        self.manifest[document.id] = {'name': document.name, 'pages': document.pages,
                                      'chunks': len(document.chunks)}

    def remove(self, document_id):
        self.documents.pop(document_id, None)
        self.index.pop(document_id, None)
        self.manifest.pop(document_id, None)

    def list_documents(self):
        return dict(self.manifest)
