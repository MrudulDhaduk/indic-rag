"""Build a cross-lingual retrieval benchmark from RBI's bilingual FAQ twins.

Six FAQs exist in English and Hindi with identical question order. For each entry we
create two cases:

  xl_en_to_hi   English question  ->  gold = the Hindi twin's pages
  xl_hi_to_en   Hindi question    ->  gold = the English twin's pages

No manual labelling and no LLM: the pairing is structural (entry order; entry counts
are asserted equal). Caveats, reported with the results:
  * the query's own source document is hidden from retrieval (`exclude_docs`):
    otherwise its identical-text chunk would always rank first, and the benchmark
    would measure nothing. Lexical match with the gold chunk is impossible by
    construction, which isolates the cross-lingual ability;
  * the same topic is often also answered in an English master direction, which this
    benchmark does not count as relevant, so absolute scores are conservative;
  * Hindi questions are OCR output and keep their (rare) OCR errors, as in production.

Usage:  python scripts/make_xl_pairs.py   ->  eval/retrieval_xl_pairs.jsonl
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from indic_rag.chunking import Chunk, load_chunks  # noqa: E402
from indic_rag.config import get_settings  # noqa: E402

TWINS = ["atm", "digital-rupee", "indian-currency", "kyc", "ombudsman", "udgam"]
MARKER = re.compile(r"^(?:Q\.?\s*\d+\s*[.:]?|प्र[ऀ-ॿ‍ ]{0,6}?न\s*\d+\s*[.:]?"
                    r"|प्र\.\s*\d+\s*\.?|\d{1,3}\.)\s*")


def entries(chunks: list[Chunk], doc_id: str) -> list[list[Chunk]]:
    out: list[list[Chunk]] = []
    for c in chunks:
        if c.doc_id != doc_id or not c.question:
            continue
        if out and out[-1][0].question == c.question:
            out[-1].append(c)
        else:
            out.append([c])
    return out


def span(entry: list[Chunk]) -> list[int]:
    return sorted({p for c in entry for p in range(c.page_start, c.page_end + 1)})


def main() -> None:
    settings = get_settings()
    chunks = load_chunks(settings.chunks_dir)
    cases = []
    for topic in TWINS:
        en, hi = entries(chunks, f"rbi-faq-{topic}-en"), entries(chunks, f"rbi-faq-{topic}-hi")
        assert len(en) == len(hi), f"{topic}: {len(en)} English vs {len(hi)} Hindi entries"
        for i, (e, h) in enumerate(zip(en, hi, strict=True), 1):
            for src, dst, cat, lang in ((e, h, "xl_en_to_hi", "en"), (h, e, "xl_hi_to_en", "hi")):
                q = MARKER.sub("", src[0].question or "").strip()
                if len(q) < 12:
                    continue
                cases.append({"id": f"{cat}-{topic}-{i:02d}", "question": q, "language": lang,
                              "category": cat,
                              "gold": [{"doc_id": dst[0].doc_id, "pages": span(dst)}],
                              "exclude_docs": [src[0].doc_id]})
    out = Path("eval/retrieval_xl_pairs.jsonl")
    out.write_text("".join(json.dumps(c, ensure_ascii=False) + "\n" for c in cases),
                  encoding="utf-8")
    print(f"{len(cases)} cases -> {out}")


if __name__ == "__main__":
    main()
