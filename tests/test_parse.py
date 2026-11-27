import json

import pymupdf
import pytest

from indic_rag.corpus.manifest import DocEntry, Manifest
from indic_rag.ingest import ocr, parse
from indic_rag.ingest.parse import choose_method, load_pages, parse_corpus, parse_page, parse_pdf

CORRUPT = "िदनांक 25 फरवरी 2016 के माːर िनदेश पर केवाईसी संबंधी अƛर पूछे जाने वाले प्रʲ"


def _doc(doc_id="rbi-test", language="en"):
    return DocEntry(id=doc_id, regulator="RBI", title="T", language=language, doc_type="faq",
                    source_page="https://example.org", url="https://example.org/a.pdf",
                    sha256="abc123")


def _make_pdf(path, n_pages=5):
    pdf = pymupdf.open()
    for i in range(1, n_pages + 1):
        page = pdf.new_page()
        page.insert_text((72, 60), "Reserve Bank of India - Test Directions")
        page.insert_text((72, 120), f"{i}. Banks shall verify the identity of customer {i} using")
        page.insert_text((72, 135), "officially valid documents before opening an account.")
        page.insert_text((72, 780), f"Page {i} of {n_pages}")
    pdf.save(path)
    pdf.close()


class FakePage:
    """Duck-typed stand-in for a pymupdf page with a broken Devanagari text layer."""

    def __init__(self, text=CORRUPT, images=()):
        self._text, self._images = text, list(images)

    def get_text(self, kind, **kw):
        if kind == "blocks":
            return [(0, 0, 500, 12, self._text, 0, 0)]
        return [(10 + 40 * i, 100, 45 + 40 * i, 112, w, 0, 0, i)
                for i, w in enumerate(self._text.split())]

    def get_images(self):
        return self._images


def test_choose_method():
    assert choose_method("Plain English paragraph " * 5, has_images=False) == "text"
    assert choose_method(CORRUPT, has_images=False) == "hybrid_ocr"
    assert choose_method("दिनांक 25 फरवरी 2016 के मास्टर निदेश पर केवाईसी", False) == "text"
    assert choose_method("", has_images=True) == "ocr"
    assert choose_method("", has_images=False) == "text"  # genuinely blank page


def test_parse_pdf_extracts_pages_strips_footers_and_reflows(tmp_path):
    path = tmp_path / "a.pdf"
    _make_pdf(path)
    pages = parse_pdf(path, _doc())
    assert [p.page for p in pages] == [1, 2, 3, 4, 5]  # 1-based
    assert all(p.method == "text" and p.language == "en" for p in pages)
    assert pages[2].text == ("3. Banks shall verify the identity of customer 3 using "
                             "officially valid documents before opening an account.")


def test_hybrid_page_uses_ocr_and_caches_nothing_when_no_cache_dir(monkeypatch):
    fixed = "दिनांक 25 फरवरी 206 के मास्टर निदेश पर केवाईसी संबंधी अक्सर पूछे जाने वाले प्रश्न"
    monkeypatch.setattr(ocr, "ocr_page_words", lambda page, **kw: [
        ocr.Word(10 + 40 * i, 100, 45 + 40 * i, 112, w) for i, w in enumerate(fixed.split())])
    rec = parse_page(FakePage(), _doc(language="hi"), 1)
    assert rec.method == "hybrid_ocr" and rec.language == "hi" and not rec.warnings
    assert rec.text.startswith("दिनांक 25 फरवरी 2016 के मास्टर")  # 2016 from the layer


def test_missing_tesseract_degrades_instead_of_crashing(monkeypatch):
    def boom(page, **kw):
        raise ocr.OcrUnavailableError("no tesseract")

    monkeypatch.setattr(ocr, "ocr_page_words", boom)
    rec = parse_page(FakePage(), _doc(language="hi"), 7)
    assert rec.method == "hybrid_ocr_failed"
    assert rec.warnings and "ocr_failed" in rec.warnings[0]
    assert "2016" in rec.text  # raw layer text is kept


def test_parse_corpus_caches_by_sha_and_reports(tmp_path, monkeypatch):
    raw, out = tmp_path / "raw", tmp_path / "parsed"
    raw.mkdir()
    _make_pdf(raw / "rbi-test.pdf")
    manifest = Manifest(documents=[_doc(), _doc("rbi-missing")])

    report = parse_corpus(manifest, raw, out)
    assert report["totals"] == {"documents": 1, "failed": 1, "pages": 5,
                                "chars": report["totals"]["chars"], "ocr_pages": 0,
                                "ocr_failed_pages": 0, "empty_pages": 0}
    assert len(load_pages(out / "rbi-test.jsonl")) == 5
    json.loads((out / "rbi-test.jsonl").read_text().splitlines()[0])

    calls = []
    real = parse.parse_pdf
    monkeypatch.setattr(parse, "parse_pdf", lambda *a, **k: calls.append(1) or real(*a, **k))
    parse_corpus(manifest, raw, out)
    assert calls == []  # cache hit
    manifest.by_id("rbi-test").sha256 = "changed"
    parse_corpus(manifest, raw, out)
    assert calls == [1]  # new sha -> re-parse


@pytest.mark.slow
def test_real_tesseract_roundtrip():
    if not ocr.tesseract_available("eng"):
        pytest.skip("tesseract not installed")
    pdf = pymupdf.open()
    page = pdf.new_page()
    page.insert_text((72, 100), "Know Your Customer", fontsize=20)
    words = ocr.ocr_page_words(page, langs="eng")
    assert [w.text for w in words] == ["Know", "Your", "Customer"]
