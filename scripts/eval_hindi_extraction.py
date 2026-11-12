"""Measure Hindi text-extraction quality against an independent ground truth.

RBI publishes some Hindi FAQs both as PDF (in our corpus) and as HTML (correct
Unicode, typed by humans). We compare three ways of reading the PDF against the
HTML text:

  text_layer  what PyMuPDF (or any extractor) returns from the PDF text layer
  ocr_only    Tesseract hin+eng on the rendered page
  hybrid      ASCII tokens from the text layer + Devanagari tokens from OCR (ours)

Metrics (token level, order-aware via sequence alignment):
  word_acc    share of ground-truth words reproduced exactly, in order
  number_acc  same, restricted to tokens containing a digit

Run:  python scripts/eval_hindi_extraction.py   (needs network + tesseract + parsed corpus)
"""

from __future__ import annotations

import html
import json
import re
import sys
from difflib import SequenceMatcher
from pathlib import Path

import httpx
import pymupdf

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from indic_rag.config import get_settings  # noqa: E402
from indic_rag.corpus.download import USER_AGENT  # noqa: E402
from indic_rag.corpus.manifest import load_manifest  # noqa: E402
from indic_rag.ingest import ocr  # noqa: E402
from indic_rag.ingest.clean import normalize_text  # noqa: E402
from indic_rag.ingest.parse import load_pages  # noqa: E402

GROUND_TRUTH = {  # doc id -> HTML page with the same FAQ
    "rbi-faq-kyc-hi": "https://www.rbi.org.in/commonman/Hindi/Scripts/FAQs.aspx?Id=3782",
    "rbi-faq-cheque-hi": "https://www.rbi.org.in/commonman/Hindi/Scripts/FAQs.aspx?Id=3878",
    "rbi-faq-udgam-hi": "https://www.rbi.org.in/commonman/Hindi/Scripts/FAQs.aspx?Id=3579",
}


def tokens(text: str) -> list[str]:
    text = normalize_text(text)
    # compare words, not punctuation or spacing conventions
    return [t for t in re.split(r"[^\wऀ-ॿ]+", text) if t]


def html_text(url: str) -> str:
    page = httpx.get(url, headers={"User-Agent": USER_AGENT}, timeout=60).text
    start = page.find("tablecontent")
    body = page[start:] if start > 0 else page
    end = re.search(r"id=['\"]?footer|class=['\"]?footer", body)
    body = body[: end.start()] if end else body
    body = re.sub(r"(?s)<(script|style).*?</\1>", " ", body)
    text = html.unescape(re.sub(r"<[^>]+>", " ", body))
    # trim page chrome: keep from the first to the last Devanagari character
    deva = [m.start() for m in re.finditer(r"[\u0900-\u097F]", text)]
    return text[deva[0]: deva[-1] + 1] if deva else text


def score(gt: list[str], hyp: list[str]) -> dict:
    sm = SequenceMatcher(a=gt, b=hyp, autojunk=False)
    matched = [False] * len(gt)
    for block in sm.get_matching_blocks():
        for i in range(block.a, block.a + block.size):
            matched[i] = True
    nums = [m for tok, m in zip(gt, matched, strict=True) if re.search(r"\d", tok)]
    return {
        "word_acc": round(sum(matched) / len(gt), 4),
        "number_acc": round(sum(nums) / max(1, len(nums)), 4),
        "gt_words": len(gt),
        "gt_numbers": len(nums),
    }


def main() -> None:
    settings = get_settings()
    manifest = load_manifest(settings.manifest_path)
    results = {}
    for doc_id, url in GROUND_TRUTH.items():
        doc = manifest.by_id(doc_id)
        gt = tokens(html_text(url))
        with pymupdf.open(settings.raw_dir / doc.filename) as pdf:
            layer = " ".join(page.get_text() for page in pdf)
            ocr_only = " ".join(
                ocr.words_to_text(ocr.ocr_page_words(
                    page, langs="hin+eng",
                    cache_file=settings.cache_dir / "ocr"
                    / f"{doc.id}-{doc.sha256[:12]}-p{i + 1}-hin+eng.tsv"))
                for i, page in enumerate(pdf))
        hybrid = " ".join(p.text for p in load_pages(settings.parsed_dir / f"{doc_id}.jsonl"))
        results[doc_id] = {
            "text_layer": score(gt, tokens(layer)),
            "ocr_only": score(gt, tokens(ocr_only)),
            "hybrid": score(gt, tokens(hybrid)),
        }
        print(doc_id, json.dumps(results[doc_id], indent=1))
    out = Path("eval/hindi_extraction.json")
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(results, indent=2) + "\n")
    print("wrote", out)


if __name__ == "__main__":
    main()
