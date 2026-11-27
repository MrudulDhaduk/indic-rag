"""Text normalisation shared by parsing, chunking, BM25 and evaluation.

Pure functions, no I/O: these are the easiest things in the repo to unit-test
and the cheapest place to win retrieval quality.
"""

from __future__ import annotations

import re
import unicodedata
from collections import Counter

DEVANAGARI = re.compile(r"[ऀ-ॿ]")
# Code points that never legitimately appear in these documents but do appear
# when a PDF font maps conjunct glyphs to arbitrary slots (IPA / Latin Extended).
_GARBAGE = re.compile(r"[ƀ-ɏɐ-˿Ā-ſ�]")
# A dependent vowel sign at the start of a word is impossible in valid Devanagari;
# it is the signature of visual-order text (short-i matra drawn before its consonant).
_LEADING_MATRA = re.compile(r"(?<![ऀ-ॿ])[ा-ौ]")

_TRANSLATE = {
    0x00A0: " ",  # nbsp
    0x00AD: None,  # soft hyphen
    0x200B: None,  # zero-width space
    0xFEFF: None,  # BOM
    0x2018: "'", 0x2019: "'", 0x201C: '"', 0x201D: '"',
    0x2013: "-", 0x2014: "-", 0x2212: "-",
    0x2022: "-", 0x25CF: "-", 0xF0B7: "-",  # bullets (incl. Symbol-font private use)
}


def normalize_text(text: str) -> str:
    """NFC + punctuation folding + whitespace collapse. Keeps newlines.

    NFC (not NFKC): NFKC would turn '₹' variants and superscript footnote
    markers into plain digits glued to the preceding number ("10 lakh¹" ->
    "10 lakh1"), which corrupts amounts. ZWJ/ZWNJ are kept: they are
    meaningful in Devanagari conjunct rendering.
    """
    text = unicodedata.normalize("NFC", text).translate(_TRANSLATE)
    text = re.sub(r"[ \t\f\v]+", " ", text)
    text = re.sub(r" ?\n ?", "\n", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def devanagari_ratio(text: str) -> float:
    letters = [c for c in text if c.isalpha()]
    if not letters:
        return 0.0
    return sum(1 for c in letters if DEVANAGARI.match(c)) / len(letters)


def detect_language(text: str, threshold: float = 0.3) -> str:
    """Script-based language id: 'hi' if enough letters are Devanagari, else 'en'.

    The corpus only contains English and Hindi, so script is a reliable and
    dependency-free signal (a statistical language-id model would be overkill
    and is unreliable on short, number-heavy regulatory text).
    """
    return "hi" if devanagari_ratio(text) >= threshold else "en"


def corruption_score(text: str) -> float:
    """Share of Devanagari-script words showing broken-font symptoms (0..1)."""
    words = [w for w in text.split() if DEVANAGARI.search(w) or _GARBAGE.search(w)]
    if not words:
        return 0.0
    bad = sum(1 for w in words if _GARBAGE.search(w) or _LEADING_MATRA.match(w))
    return bad / len(words)


def is_trusted_ascii(word: str) -> bool:
    """True for words the PDF text layer gets right even when Devanagari is broken:
    digits, Latin letters, punctuation, the rupee sign."""
    return bool(word) and all(ord(c) < 128 or c in "₹§–—‘’“”•…°%" for c in word)


def join_lines(lines: list[str]) -> str:
    """Join hard-wrapped lines of one paragraph, undoing end-of-line hyphenation."""
    out = ""
    for line in (ln.strip() for ln in lines):
        if not line:
            continue
        if out.endswith("-") and len(out) > 1 and out[-2].isalpha() and line[:1].islower():
            out = out[:-1] + line  # "regu-" + "lated" -> "regulated"
        else:
            out = f"{out} {line}" if out else line
    return out


# Lines that start a new paragraph / list item / FAQ entry.
_MARKER = re.compile(
    r"^(\(?\d{1,3}(\.\d{1,2}){0,3}[.)]?\s"  # 1.  12)  4.2.1  (3)
    r"|\(?[A-Za-z]{1,2}[.)]\s"  # (a)  b)  A.
    r"|\(?[ivxlcIVXLC]{1,6}[.)]\s"  # (iv)  ii.
    r"|\([\u0900-\u097F]{1,3}\)"  # (क) (ए)
    r"|(Chapter|CHAPTER|Annex|ANNEX|Appendix|Explanation|Note|Provided|Q\.?\s?\d|Ans)"
    r"|(प्रश्न|उत्तर|अध्याय|अनुबंध|टिप्पणी|नोट)"
    r"|[-*#]\s)"
)
_ENDS_SENTENCE = re.compile(r"[.:;?!।)\]\"']$|\.{3,}\s*\d+$")


def reflow_lines(text: str) -> str:
    """Turn hard-wrapped PDF lines into one line per paragraph.

    A line is appended to the previous one unless (a) it follows a blank line,
    (b) it looks like the start of a new item (marker regex), or (c) the previous
    source line was short and ended a sentence (last line of a paragraph, or a
    heading). Imperfect by design: mistakes cost little because chunking works on
    sentences, while not reflowing at all would cut sentences at chunk boundaries.
    """
    lines = text.split("\n")
    lengths = sorted(len(ln.strip()) for ln in lines if ln.strip())
    typical = lengths[int(len(lengths) * 0.8)] if lengths else 0  # ~ a full-width line
    paras: list[str] = []
    last_len = 0  # length of the last source line merged into paras[-1]
    after_blank = True
    for raw in lines:
        line = raw.strip()
        if not line:
            after_blank = True
            continue
        prev = paras[-1] if paras else ""
        prev_ended = last_len < 0.6 * typical and bool(_ENDS_SENTENCE.search(prev))
        if after_blank or _MARKER.match(line) or prev_ended:
            paras.append(line)
        else:
            paras[-1] = join_lines([prev, line])
        last_len, after_blank = len(line), False
    return "\n".join(paras)


def _line_key(line: str) -> str:
    return re.sub(r"\d+", "#", line.strip().lower())


def find_repeated_margin_lines(
    pages: list[str], min_pages: int = 4, min_share: float = 0.6
) -> set[str]:
    """Detect running headers/footers: the first/last line of a page whose
    digit-masked form repeats on most pages (e.g. 'Page 3 of 40')."""
    if len(pages) < min_pages:
        return set()
    counts: Counter[str] = Counter()
    for page in pages:
        lines = [ln for ln in page.split("\n") if ln.strip()]
        if not lines:
            continue
        for key in {_line_key(lines[0]), _line_key(lines[-1])}:
            if len(key) <= 80:  # real paragraphs are never headers
                counts[key] += 1
    return {key for key, n in counts.items() if n / len(pages) >= min_share}


def strip_margin_lines(page: str, repeated: set[str]) -> str:
    lines = page.split("\n")
    while lines and (not lines[0].strip() or _line_key(lines[0]) in repeated):
        lines.pop(0)
    while lines and (not lines[-1].strip() or _line_key(lines[-1]) in repeated):
        lines.pop()
    return "\n".join(lines)
