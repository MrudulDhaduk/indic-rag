"""Post-hoc validation of a generated answer against the sources it cites.

Hard checks (they can change the outcome):
  * invalid references  -- "[7]" when only 5 sources were shown: always a model error;
    the marker is removed from the displayed answer and reported.
  * no valid citation   -- an uncited answer cannot be verified by the reader -> refuse.
  * unsupported numbers -- a multi-digit number (amount, date, section, percentage) in
    the answer that occurs neither in any cited source nor in the question. In a
    regulatory assistant a wrong amount or date is the worst failure. Reported always;
    turned into a refusal in strict mode.

Advisory checks (reported for evaluation/tracing, never enforced):
  * weakly supported sentences -- share of a sentence's content words present in the
    chunks it cites. Only meaningful when sentence and source share a script; across
    languages (Hindi answer from an English source) only numbers are comparable.
  * uncited sentences -- substantive sentences with no [n].

Deliberate blind spots (documented, see docs/DECISIONS.md D16): single-digit numbers
are skipped ("3 months" vs "three months" would be a false alarm), and lexical overlap
cannot detect a paraphrase that inverts meaning -- that is the LLM judge's job (M13).
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import asdict, dataclass, field

from indic_rag.chunking import Chunk
from indic_rag.ingest.clean import devanagari_ratio
from indic_rag.retrieval.tokenize import normalize, tokenize

_CITATION = re.compile(r"\[(\d+(?:\s*[,;]\s*\d+)*)\]")
_SENTENCE = re.compile(r"(?<=[.?!।])\s+|\n+")
_LIST_MARKER = re.compile(r"(?m)^\s*(?:\d{1,2}[.)]|[-*•])\s+")
_NUMBER = re.compile(r"\d[\d,]*(?:\.\d+)?")
MIN_CONTENT_TOKENS = 4  # shorter sentences are not held to support/citation checks
SUPPORT_THRESHOLD = 0.35


@dataclass
class Validation:
    cited: list[int] = field(default_factory=list)  # valid source numbers, first-use order
    invalid_refs: list[int] = field(default_factory=list)
    unsupported_numbers: list[str] = field(default_factory=list)
    weak_sentences: list[tuple[str, float]] = field(default_factory=list)
    uncited_sentences: list[str] = field(default_factory=list)
    sentences_checked: int = 0  # substantive sentences (>= MIN_CONTENT_TOKENS)

    @property
    def has_valid_citation(self) -> bool:
        return bool(self.cited)

    @property
    def ok(self) -> bool:
        """All hard checks pass."""
        return self.has_valid_citation and not self.invalid_refs and not self.unsupported_numbers

    def to_dict(self) -> dict:
        return {**asdict(self), "ok": self.ok}


def extract_refs(text: str) -> list[int]:
    refs: list[int] = []
    for m in _CITATION.finditer(text):
        refs.extend(int(x) for x in re.split(r"[,;]", m.group(1)))
    return refs


def strip_refs(text: str) -> str:
    text = re.sub(r"[ \t]+", " ", _CITATION.sub("", text))
    return re.sub(r" ([.।,;:?!])", r"\1", text).strip()


def remove_invalid_refs(text: str, n_sources: int) -> str:
    """Drop [k] markers whose k is not in 1..n_sources (keeps valid ones in a group)."""
    def fix(m: re.Match) -> str:
        keep = [x.strip() for x in re.split(r"[,;]", m.group(1)) if 1 <= int(x) <= n_sources]
        return f"[{', '.join(keep)}]" if keep else ""

    cleaned = _CITATION.sub(fix, text)
    return re.sub(r"[ \t]+([.।,])", r"\1", cleaned).strip()


def numbers_in(text: str, *, min_digits: int = 2) -> set[str]:
    """Numbers with at least `min_digits` digits, normalised (Devanagari digits -> ASCII,
    grouping commas removed: "1,00,000" == "100000"), list markers ignored."""
    out = set()
    for m in _NUMBER.findall(normalize(_LIST_MARKER.sub(" ", text))):
        value = m.replace(",", "").rstrip(".")
        if sum(ch.isdigit() for ch in value) >= min_digits:
            out.add(value)
    return out


def _same_script(a: str, b: str) -> bool:
    return (devanagari_ratio(a) >= 0.3) == (devanagari_ratio(b) >= 0.3)


def validate_answer(answer: str, sources: Sequence[Chunk], question: str = "") -> Validation:
    """Validate the *raw* model answer (before invalid markers are removed)."""
    v = Validation()
    n = len(sources)
    for ref in extract_refs(answer):
        target = v.cited if 1 <= ref <= n else v.invalid_refs
        if ref not in target:
            target.append(ref)

    allowed = numbers_in(" ".join(sources[r - 1].text for r in v.cited)) | numbers_in(question)
    v.unsupported_numbers = sorted(numbers_in(strip_refs(answer)) - allowed)

    for sentence in (s.strip() for s in _SENTENCE.split(answer)):
        body = strip_refs(_LIST_MARKER.sub("", sentence))
        tokens = tokenize(body)
        if len(tokens) < MIN_CONTENT_TOKENS:
            continue
        v.sentences_checked += 1
        refs = [r for r in extract_refs(sentence) if 1 <= r <= n]
        if not refs:
            v.uncited_sentences.append(body)
            continue
        comparable = [sources[r - 1] for r in refs if _same_script(body, sources[r - 1].text)]
        if not comparable:
            continue  # cross-lingual citation: lexical overlap is meaningless
        pool = set(tokenize(" ".join(c.text for c in comparable)))
        support = sum(t in pool for t in tokens) / len(tokens)
        if support < SUPPORT_THRESHOLD:
            v.weak_sentences.append((body, round(support, 2)))
    return v
