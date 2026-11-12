"""Hybrid OCR for PDFs whose Devanagari text layer is broken.

Problem (measured in scripts/eval_hindi_extraction.py): RBI's Hindi PDFs embed
Nirmala UI subsets without usable ToUnicode maps. Every extractor (PyMuPDF,
pdfium, pdfminer) returns visual-order matras and garbage for conjuncts.
But Tesseract, while excellent on the Devanagari glyphs, misreads digits
("2016" -> "206") -- fatal for regulatory text.

Solution: take each kind of token from the source that is reliable for it.
- ASCII tokens (numbers, Latin, punctuation): from the PDF text layer.
- everything else (Devanagari): from OCR.
Tokens are merged by position on the page.
"""

from __future__ import annotations

import re
import shutil
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path

from indic_rag.ingest.clean import DEVANAGARI, corruption_score, is_trusted_ascii
from indic_rag.logging_utils import get_logger

log = get_logger(__name__)


class OcrUnavailableError(RuntimeError):
    pass


@dataclass(frozen=True)
class Word:
    x0: float
    y0: float
    x1: float
    y1: float
    text: str
    conf: float = 100.0

    @property
    def yc(self) -> float:
        return (self.y0 + self.y1) / 2

    @property
    def height(self) -> float:
        return self.y1 - self.y0


def tesseract_available(langs: str = "hin+eng") -> bool:
    if not shutil.which("tesseract"):
        return False
    out = subprocess.run(["tesseract", "--list-langs"], capture_output=True, text=True)
    have = set(out.stdout.split())
    return all(lang in have for lang in langs.split("+"))


def parse_tsv(tsv: str, scale: float) -> list[Word]:
    """Tesseract TSV -> words in PDF points (scale = 72 / dpi)."""
    words = []
    for row in tsv.splitlines()[1:]:
        cols = row.split("\t")
        if len(cols) < 12 or cols[0] != "5":  # level 5 == word
            continue
        text = cols[11].strip()
        try:
            left, top, width, height = (float(c) for c in cols[6:10])
            conf = float(cols[10])
        except ValueError:
            continue
        if not text or conf < 0:
            continue
        words.append(Word(left * scale, top * scale, (left + width) * scale,
                          (top + height) * scale, text, conf))
    return words


def ocr_page_words(page, *, dpi: int = 300, langs: str = "hin+eng", timeout: int = 180,
                   cache_file: Path | None = None) -> list[Word]:
    """Render a PyMuPDF page and OCR it. Returns words in PDF points.

    The raw Tesseract TSV is cached on disk: OCR costs ~3 s/page, while the
    cleaning logic downstream changes often.
    """
    if cache_file is not None and cache_file.exists():
        return parse_tsv(cache_file.read_text(encoding="utf-8"), scale=72 / dpi)
    if not tesseract_available(langs):
        raise OcrUnavailableError(
            f"tesseract with languages '{langs}' is required "
            "(apt-get install tesseract-ocr tesseract-ocr-hin)"
        )
    with tempfile.TemporaryDirectory() as tmp:
        png = Path(tmp) / "page.png"
        page.get_pixmap(dpi=dpi).save(png)
        proc = subprocess.run(
            ["tesseract", str(png), "-", "-l", langs, "--psm", "6", "tsv"],
            capture_output=True, text=True, timeout=timeout,
        )
    if proc.returncode != 0:
        raise RuntimeError(f"tesseract failed: {proc.stderr[:300]}")
    if cache_file is not None:
        cache_file.parent.mkdir(parents=True, exist_ok=True)
        cache_file.write_text(proc.stdout, encoding="utf-8")
    return parse_tsv(proc.stdout, scale=72 / dpi)


def _overlap(a: Word, b: Word) -> float:
    """Horizontal overlap (points) of two words on the same line, else 0."""
    if min(a.y1, b.y1) - max(a.y0, b.y0) <= 0.3 * min(a.height, b.height):
        return 0.0
    return max(0.0, min(a.x1, b.x1) - max(a.x0, b.x0))


def _covered_share(word: Word, others: list[Word]) -> float:
    """Horizontal share of `word` covered by `others` on the same line."""
    width = max(word.x1 - word.x0, 1e-6)
    return min(1.0, sum(_overlap(word, o) for o in others) / width)


_DIGIT_RUN = re.compile(r"\d(?:[\d,.:/]*\d)?")


def patch_digits(ocr_text: str, layer_text: str) -> str:
    """Overwrite the digit runs of an OCR word with those of the text-layer word
    at the same position ("सीटीएस-206" + "...-2010" -> "सीटीएस-2010").
    Only when both have the same number of runs, so runs can be paired safely."""
    src = _DIGIT_RUN.findall(layer_text)
    if not src or len(src) != len(_DIGIT_RUN.findall(ocr_text)):
        return ocr_text
    it = iter(src)
    return _DIGIT_RUN.sub(lambda _: next(it), ocr_text)


def merge_words(layer: list[Word], ocr: list[Word], min_conf: float = 20.0) -> list[Word]:
    """Combine the PDF text layer and OCR, taking each token from the source that
    is reliable for it.

    1. ASCII-only layer words (numbers, Latin) are trusted as they are.
    2. Devanagari comes from confident OCR words that do not sit on a trusted word.
       Pure-ASCII OCR words are dropped: the layer already has every real one, so
       the rest is noise (logos, rules, misread digits).
    3. Mixed words ("सीटीएस-2010") are untrusted in the layer and often low-confidence
       in OCR. For layer words that step 2 left uncovered we fall back to
       low-confidence OCR, then to the layer word itself if it shows no corruption,
       then to just its digits. Digits inside OCR words are always overwritten
       from the layer.
    """
    trusted = [w for w in layer if is_trusted_ascii(w.text)]
    untrusted = [w for w in layer if not is_trusted_ascii(w.text)]
    candidates = [w for w in ocr if DEVANAGARI.search(w.text)
                  and _covered_share(w, trusted) < 0.5]
    kept = [w for w in candidates if w.conf >= min_conf]
    low = [w for w in candidates if w.conf < min_conf]

    rescued: list[Word] = []
    for lw in untrusted:
        share = _covered_share(lw, kept)
        if share >= 0.5:
            continue
        fallback = [w for w in low if _overlap(w, lw) > 0.5 * (w.x1 - w.x0)]
        if fallback:
            # one low-confidence OCR word can overlap several layer words (the
            # layer splits glyph clusters differently); emit it only once
            rescued.extend(w for w in fallback if not any(w is r for r in rescued))
        elif corruption_score(lw.text) == 0 and DEVANAGARI.search(lw.text):
            # a clean layer word that merely sits a little off its OCR twin is a
            # duplicate, not a rescue ("रह" + "रहा" -> "रह रह रहा")
            if share < 0.15:
                rescued.append(lw)
        else:
            digits = " ".join(_DIGIT_RUN.findall(lw.text))
            if digits:
                rescued.append(Word(lw.x0, lw.y0, lw.x1, lw.y1, digits))

    out = list(trusted)
    for w in kept + rescued:
        if w in untrusted:  # layer word rescued as-is
            out.append(w)
            continue
        best = max(untrusted, key=lambda lw: _overlap(w, lw), default=None)
        if best is not None and _overlap(w, best) > 0.5 * (w.x1 - w.x0):
            w = Word(w.x0, w.y0, w.x1, w.y1, patch_digits(w.text, best.text), w.conf)
        out.append(w)
    return out


def words_to_text(words: list[Word]) -> str:
    """Group words into lines by vertical position, then lines into paragraphs."""
    if not words:
        return ""
    words = sorted(words, key=lambda w: (w.yc, w.x0))
    lines: list[list[Word]] = []
    for w in words:
        if lines:
            ref = lines[-1]
            ref_yc = sum(x.yc for x in ref) / len(ref)
            ref_h = max(x.height for x in ref)
            if abs(w.yc - ref_yc) <= 0.5 * max(ref_h, w.height):
                ref.append(w)
                continue
        lines.append([w])

    out: list[str] = []
    prev_yc: float | None = None
    pitches = [b[0].yc - a[0].yc for a, b in zip(lines, lines[1:], strict=False)]
    typical = sorted(pitches)[len(pitches) // 2] if pitches else 0
    for line in lines:
        line.sort(key=lambda w: w.x0)
        if prev_yc is not None and typical and (line[0].yc - prev_yc) > 1.6 * typical:
            out.append("")  # paragraph break on a large vertical gap
        out.append(" ".join(w.text for w in line))
        prev_yc = line[0].yc
    return "\n".join(out)
