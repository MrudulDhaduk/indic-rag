"""Tokenizer for BM25: English + Hindi (Devanagari) + mixed-script regulatory text.

Design points (see docs/DECISIONS.md D11):

* Unicode-aware, no whitespace splitting: "सीटीएस-2010" -> ["सीटीएस", "2010"],
  "Rs.50,000" -> ["rs", "50", "000"], "e₹" -> ["e"].
* Devanagari is normalised so spelling variants collide: nukta dropped
  (क़ -> क), chandrabindu -> anusvara (हैँ -> हैं), ZWJ/ZWNJ removed, Devanagari
  digits -> ASCII, danda ignored.
* Light, language-specific stemming: a conservative English plural stripper for
  Latin tokens, and an inflection stripper for Hindi (oblique/plural endings,
  gender endings) applied to Devanagari tokens only. An English stemmer on Hindi
  tokens would be a no-op at best and a corrupter at worst.
* Small stop lists for both languages; BM25's idf already down-weights them, but
  dropping them shortens postings and stops long Hindi queries drowning in "के की".
* The same function tokenizes documents and queries.
"""

from __future__ import annotations

import re
import unicodedata

_DEVA_DIGITS = str.maketrans("०१२३४५६७८९", "0123456789")
_STRIP = dict.fromkeys(map(ord, "़‌‍​­"))  # nukta, ZWNJ, ZWJ, ZWSP, soft hyphen
_TOKEN = re.compile(r"[\u0900-\u0963\u0970-\u097f]+|[a-z0-9]+")
_VIRAMA = "्"

EN_STOP = frozenset("""
a an and are as at be been being by for from has have had in into is it its of on or
that the their there these this those to was were which will with shall may such any
all under per not no also than then thereof herein
""".split())  # noqa: SIM905

HI_STOP = frozenset("""
का की के को में से पर ने है हैं था थे थी हो होता होती होते हुआ हुई हुए और या तथा एवं
यह वह ये वे इस उस इन उन जो जब तक कि भी तो ही कर करने करना किया किए गया गई गए
लिए द्वारा साथ बाद अथवा क्या कोई कुछ सभी अपने अपनी अपना उसके इसके
""".split())  # noqa: SIM905

# longest first; stripped only if >= 3 code points remain
_HI_SUFFIXES = tuple(sorted(
    ["ियों", "ियाँ", "ियां", "ाओं", "ाएँ", "ाएं", "ों", "ें", "ीं", "ाते", "ाता", "ाती",
     "ाने", "ाना", "ता", "ती", "ते", "ना", "ने", "ा", "ी", "े"],
    key=len, reverse=True))


def normalize(text: str) -> str:
    text = unicodedata.normalize("NFC", text)
    text = unicodedata.normalize("NFD", text)  # split nukta-bearing letters (क़ -> क + ़)
    text = text.translate(_STRIP)
    text = unicodedata.normalize("NFC", text)
    text = text.replace("ँ", "ं")  # chandrabindu -> anusvara
    return text.translate(_DEVA_DIGITS).lower()


def stem_hindi(token: str) -> str:
    for suffix in _HI_SUFFIXES:
        if token.endswith(suffix) and len(token) - len(suffix) >= 3:
            stem = token[: -len(suffix)]
            return stem[:-1] if stem.endswith(_VIRAMA) else stem
    return token


def stem_english(token: str) -> str:
    if len(token) <= 3 or token.isdigit():
        return token
    if token.endswith("ies") and len(token) > 4:
        return token[:-3] + "y"
    if token.endswith("sses"):
        return token[:-2]
    if token.endswith("s") and not token.endswith(("ss", "us", "is")):
        return token[:-1]
    return token


def tokenize(text: str, *, stem: bool = True, stopwords: bool = True) -> list[str]:
    out: list[str] = []
    for tok in _TOKEN.findall(normalize(text)):
        if "ऀ" <= tok[0] <= "ॿ":
            if stopwords and tok in HI_STOP:
                continue
            tok = stem_hindi(tok) if stem else tok
        else:
            if stopwords and tok in EN_STOP:
                continue
            tok = stem_english(tok) if stem else tok
        if tok:
            out.append(tok)
    return out
