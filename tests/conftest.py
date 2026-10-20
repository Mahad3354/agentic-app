import pymupdf
import pytest

BODY = (
    "The quick brown fox jumps over the lazy dog while the students revise "
    "their course notes about data structures, algorithms and software "
    "engineering practices. "
) * 6


def make_text_pdf(path, pages):
    doc = pymupdf.open()
    for n in range(1, pages + 1):
        page = doc.new_page()
        text = f"MARKER-{n:02d}-END\n\n{BODY}"
        page.insert_textbox(pymupdf.Rect(72, 72, 520, 770), text, fontsize=11)
    doc.save(str(path))
    doc.close()


@pytest.fixture
def text_pdf_20(tmp_path):
    p = tmp_path / "text_20.pdf"
    make_text_pdf(p, 20)
    return p


@pytest.fixture
def text_pdf_3(tmp_path):
    p = tmp_path / "text_3.pdf"
    make_text_pdf(p, 3)
    return p


@pytest.fixture
def scanned_pdf(tmp_path, text_pdf_3):
    src = pymupdf.open(str(text_pdf_3))
    doc = pymupdf.open()
    for page in src:
        pix = page.get_pixmap(dpi=60)
        new_page = doc.new_page()
        new_page.insert_image(new_page.rect, pixmap=pix)
    p = tmp_path / "scanned.pdf"
    doc.save(str(p))
    doc.close()
    src.close()
    return p


@pytest.fixture
def empty_file(tmp_path):
    p = tmp_path / "empty.pdf"
    p.write_bytes(b"")
    return p


@pytest.fixture
def non_pdf_file(tmp_path):
    p = tmp_path / "notes.pdf"
    p.write_text("this is just plain text, not a PDF\n" * 20)
    return p


@pytest.fixture
def corrupted_pdf(tmp_path):
    p = tmp_path / "corrupted.pdf"
    p.write_bytes(b"%PDF-1.4\n" + b"\x00\xff\x13garbage not a real pdf body" * 50)
    return p

@pytest.fixture
def password_pdf(tmp_path, text_pdf_3):
    doc = pymupdf.open(str(text_pdf_3))
    p = tmp_path / "locked.pdf"
    doc.save(
        str(p),
        encryption=pymupdf.PDF_ENCRYPT_AES_256,
        user_pw="secret",
        owner_pw="owner-secret",
    )
    doc.close()
    return p