"""PDF -> one cleaned text record per page (the unit of citation).

Extraction strategy per page:
- "text"        normal PDFs: PyMuPDF text blocks in reading order.
- "hybrid_ocr"  page contains Devanagari whose text layer is corrupted:
                ASCII tokens from the text layer + Devanagari from Tesseract.
- "ocr"         scanned page (no text layer): Tesseract only.
- "*_failed"    OCR was needed but unavailable/failed: raw text kept and flagged,
                so a missing system package degrades quality instead of crashing.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path

from indic_rag.corpus.manifest import DocEntry, Manifest
from indic_rag.ingest import ocr
from indic_rag.ingest.clean import (
    DEVANAGARI,
    corruption_score,
    detect_language,
    find_repeated_margin_lines,
    join_lines,
    normalize_text,
    reflow_lines,
    strip_margin_lines,
)
from indic_rag.logging_utils import get_logger

log = get_logger(__name__)

PARSER_VERSION = 3  # bump to invalidate cached parses when logic changes
MIN_DEVANAGARI_CHARS = 10
CORRUPTION_THRESHOLD = 0.05
SCANNED_MAX_CHARS = 40


@dataclass
class PageRecord:
    doc_id: str
    page: int  # 1-based index into the PDF (what a reader types into a PDF viewer)
    text: str
    language: str
    method: str
    n_chars: int = 0
    warnings: list[str] = field(default_factory=list)


def _layer_text(page) -> str:
    """Text layer as paragraphs: one block per line of output."""
    blocks = page.get_text("blocks", sort=True)
    paras = []
    for block in blocks:
        if block[6] != 0:  # image block
            continue
        para = join_lines(block[4].split("\n"))
        if para:
            paras.append(para)
    return "\n".join(paras)


def _layer_words(page) -> list[ocr.Word]:
    return [ocr.Word(w[0], w[1], w[2], w[3], w[4]) for w in page.get_text("words")]


def choose_method(raw_text: str, has_images: bool) -> str:
    if len(raw_text.strip()) < SCANNED_MAX_CHARS and has_images:
        return "ocr"
    n_deva = len(DEVANAGARI.findall(raw_text))
    if n_deva >= MIN_DEVANAGARI_CHARS and corruption_score(raw_text) > CORRUPTION_THRESHOLD:
        return "hybrid_ocr"
    return "text"


def parse_page(page, doc: DocEntry, page_no: int, *, allow_ocr: bool = True,
               ocr_cache_dir: Path | None = None) -> PageRecord:
    raw = _layer_text(page)
    method = choose_method(raw, has_images=bool(page.get_images()))
    warnings: list[str] = []
    text = raw
    if method != "text":
        langs = "hin+eng" if (doc.language == "hi" or DEVANAGARI.search(raw)) else "eng"
        try:
            if not allow_ocr:
                raise ocr.OcrUnavailableError("OCR disabled")
            cache_file = None
            if ocr_cache_dir is not None:
                name = f"{doc.id}-{(doc.sha256 or 'nosha')[:12]}-p{page_no}-{langs}.tsv"
                cache_file = ocr_cache_dir / name
            ocr_words = ocr.ocr_page_words(page, langs=langs, cache_file=cache_file)
            words = (ocr.merge_words(_layer_words(page), ocr_words)
                     if method == "hybrid_ocr" else [w for w in ocr_words if w.conf >= 20])
            text = ocr.words_to_text(words)
        except (ocr.OcrUnavailableError, RuntimeError, OSError) as exc:
            log.warning("%s p%d: OCR needed but failed (%s); keeping raw text",
                        doc.id, page_no, exc)
            warnings.append(f"ocr_failed: {exc}")
            method += "_failed"
    text = normalize_text(text)
    if not text:
        warnings.append("empty_page")
    return PageRecord(doc_id=doc.id, page=page_no, text=text, language=detect_language(text),
                      method=method, n_chars=len(text), warnings=warnings)


def parse_pdf(path: Path, doc: DocEntry, *, allow_ocr: bool = True,
              ocr_cache_dir: Path | None = None) -> list[PageRecord]:
    import pymupdf

    with pymupdf.open(path) as pdf:
        records = [parse_page(page, doc, i + 1, allow_ocr=allow_ocr, ocr_cache_dir=ocr_cache_dir)
                   for i, page in enumerate(pdf)]
    # Order matters: headers/footers are detected on raw first/last lines, and only
    # then are lines reflowed into paragraphs.
    repeated = find_repeated_margin_lines([r.text for r in records])
    for rec in records:
        rec.text = reflow_lines(strip_margin_lines(rec.text, repeated))
        rec.n_chars = len(rec.text)
        if not rec.text and "empty_page" not in rec.warnings:
            rec.warnings.append("empty_page")
    return records


def _meta_path(out_dir: Path, doc_id: str) -> Path:
    return out_dir / f"{doc_id}.meta.json"


def parse_corpus(manifest: Manifest, raw_dir: Path, out_dir: Path, *, force: bool = False,
                 allow_ocr: bool = True, ocr_cache_dir: Path | None = None) -> dict:
    """Parse every document to `<out_dir>/<doc_id>.jsonl`; returns a quality report.

    Cached per document, keyed by (pdf sha256, parser version): OCR is the slow
    step (~3 s/page), so re-runs only touch documents that actually changed.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    report = {"documents": [], "totals": {}}
    for doc in manifest.documents:
        pdf_path = raw_dir / doc.filename
        out_path = out_dir / f"{doc.id}.jsonl"
        key = {"sha256": doc.sha256, "parser_version": PARSER_VERSION}
        meta_path = _meta_path(out_dir, doc.id)
        if not pdf_path.exists():
            log.error("missing PDF for %s (run `indic-rag download`)", doc.id)
            report["documents"].append({"doc_id": doc.id, "error": "missing_pdf"})
            continue
        if (not force and out_path.exists() and meta_path.exists()
                and json.loads(meta_path.read_text()).get("key") == key):
            records = load_pages(out_path)
        else:
            try:
                records = parse_pdf(pdf_path, doc, allow_ocr=allow_ocr,
                                    ocr_cache_dir=ocr_cache_dir)
            except Exception as exc:  # a corrupt PDF must not kill the batch
                log.exception("failed to parse %s", doc.id)
                report["documents"].append({"doc_id": doc.id, "error": repr(exc)})
                continue
            tmp = out_path.with_suffix(".tmp")
            with tmp.open("w", encoding="utf-8") as fh:
                for rec in records:
                    fh.write(json.dumps(asdict(rec), ensure_ascii=False) + "\n")
            tmp.replace(out_path)
            meta_path.write_text(json.dumps({"key": key}))
        methods: dict[str, int] = {}
        for rec in records:
            methods[rec.method] = methods.get(rec.method, 0) + 1
        summary = {
            "doc_id": doc.id,
            "language": doc.language,
            "pages": len(records),
            "chars": sum(r.n_chars for r in records),
            "methods": methods,
            "empty_pages": [r.page for r in records if not r.text],
            "hindi_pages": sum(r.language == "hi" for r in records),
            "corruption": round(corruption_score(" ".join(r.text for r in records)), 4),
        }
        report["documents"].append(summary)
        log.info("parsed %-40s pages=%d methods=%s", doc.id, len(records), methods)
    ok = [d for d in report["documents"] if "error" not in d]
    report["totals"] = {
        "documents": len(ok),
        "failed": len(report["documents"]) - len(ok),
        "pages": sum(d["pages"] for d in ok),
        "chars": sum(d["chars"] for d in ok),
        "ocr_pages": sum(n for d in ok for m, n in d["methods"].items() if m != "text"),
        "ocr_failed_pages": sum(n for d in ok for m, n in d["methods"].items()
                                if m.endswith("_failed")),
        "empty_pages": sum(len(d["empty_pages"]) for d in ok),
    }
    return report


def load_pages(path: Path) -> list[PageRecord]:
    with path.open(encoding="utf-8") as fh:
        return [PageRecord(**json.loads(line)) for line in fh if line.strip()]
