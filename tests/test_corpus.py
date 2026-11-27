import json
from pathlib import Path

import httpx
import pytest

from indic_rag.corpus.download import (
    NotAPdfError,
    download_corpus,
    fetch_pdf,
    sha256_bytes,
)
from indic_rag.corpus.manifest import DocEntry, Manifest, load_manifest, save_manifest

PDF = b"%PDF-1.7 fake body"


def _doc(doc_id="rbi-test", **kw):
    base = dict(id=doc_id, regulator="RBI", title="T", language="en", doc_type="faq",
                source_page="https://example.org/page", url=f"https://example.org/{doc_id}.pdf")
    return DocEntry(**(base | kw))


def _client(handler):
    return httpx.Client(transport=httpx.MockTransport(handler))


def test_manifest_roundtrip_keeps_devanagari(tmp_path):
    path = tmp_path / "manifest.json"
    save_manifest(Manifest(documents=[_doc(title="भारतीय मुद्रा", language="hi")]), path)
    assert "भारतीय" in path.read_text(encoding="utf-8")  # not \\u-escaped
    assert load_manifest(path).by_id("rbi-test").language == "hi"


def test_manifest_rejects_duplicate_ids_and_bad_slugs(tmp_path):
    path = tmp_path / "manifest.json"
    save_manifest(Manifest(documents=[_doc(), _doc()]), path)
    with pytest.raises(ValueError, match="duplicate"):
        load_manifest(path)
    with pytest.raises(ValueError):
        _doc("Bad Id!")


def test_fetch_retries_on_429_then_succeeds():
    calls = []

    def handler(request):
        calls.append(1)
        return httpx.Response(429) if len(calls) < 3 else httpx.Response(200, content=PDF)

    assert fetch_pdf(_client(handler), "https://example.org/a.pdf", max_wait=0.01) == PDF
    assert len(calls) == 3


def test_fetch_does_not_retry_on_404():
    calls = []

    def handler(request):
        calls.append(1)
        return httpx.Response(404)

    with pytest.raises(httpx.HTTPStatusError):
        fetch_pdf(_client(handler), "https://example.org/a.pdf", max_wait=0.01)
    assert len(calls) == 1


def test_html_error_page_with_200_is_rejected():
    client = _client(lambda r: httpx.Response(200, content=b"<html>Access denied</html>"))
    with pytest.raises(NotAPdfError):
        fetch_pdf(client, "https://example.org/a.pdf")


def test_download_corpus_skips_detects_change_and_survives_failures(tmp_path):
    bodies = {"/a.pdf": PDF, "/b.pdf": None}

    def handler(request):
        body = bodies[request.url.path]
        return httpx.Response(200, content=body) if body else httpx.Response(404)

    manifest = Manifest(documents=[_doc("a"), _doc("b")])
    client = _client(handler)
    kw = dict(delay_s=0, client=client, max_wait=0.01)

    first = download_corpus(manifest, tmp_path, **kw)
    assert [r.status for r in first] == ["downloaded", "failed"]  # one bad doc != crash
    assert manifest.by_id("a").sha256 == sha256_bytes(PDF)
    assert not list(tmp_path.glob("*.part"))

    second = download_corpus(manifest, tmp_path, **kw)
    assert second[0].status == "skipped"

    bodies["/a.pdf"] = PDF + b" v2"  # regulator replaced the file in place
    third = download_corpus(manifest, tmp_path, force=True, **kw)
    assert third[0].status == "changed"
    assert manifest.by_id("a").sha256 == sha256_bytes(PDF + b" v2")


def test_committed_manifest_is_valid_and_has_hindi():
    path = Path(__file__).resolve().parents[1] / "data" / "manifest.json"
    manifest = load_manifest(path)
    docs = manifest.documents
    assert len(docs) >= 30
    assert sum(d.language == "hi" for d in docs) >= 5
    assert {d.regulator for d in docs} == {"RBI", "SEBI"}
    assert all(d.sha256 and d.bytes for d in docs)
    assert all(d.url.startswith("https://") for d in docs)
    json.loads(path.read_text(encoding="utf-8"))
